"""Run the training-only preference-conditioned A* pilot.

The frozen patch dataset is read and never written. Outputs go to
outputs/pilot, outputs/reports/planning, and outputs/figures/planning.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planning.astar import PlanResult, plan_path
from planning.cost_function import costs_agree
from planning.patch_loader import (
    filter_index,
    load_catalog_patch,
    load_index,
    load_manifest,
    pixel_center_coordinates,
)
from planning.path_metrics import metrics_from_path, path_token, preference_record
from planning.path_validation import validate_path
from planning.sample_start_goal import DistanceBin, EndpointPair, sample_start_goal

logger = logging.getLogger("planning.pilot")

BETA_COLORS = {
    0.0: "#1b9e77",
    1.0: "#d95f02",
    2.5: "#7570b3",
    5.0: "#e7298a",
    10.0: "#66a61e",
    20.0: "#e6ab02",
    30.0: "#a6761d",
}
METRIC_FIELDS = [
    "patch_id",
    "difficulty_class",
    "pair_id",
    "distance_category",
    "euclidean_m",
    "start_row",
    "start_col",
    "goal_row",
    "goal_col",
    "beta",
    "success",
    "valid",
    "status",
    "path_length_m",
    "accumulated_risk",
    "distance_weighted_mean_risk",
    "max_risk",
    "mean_slope_deg",
    "max_slope_deg",
    "mean_roughness_m",
    "max_roughness_m",
    "ascent_m",
    "descent_m",
    "objective_cost",
    "n_nodes",
    "runtime_s",
    "expanded",
    "validation_reasons",
]
CONSISTENCY_FIELDS = [
    "patch_id",
    "difficulty_class",
    "pair_id",
    "distance_category",
    "euclidean_m",
    "start_row",
    "start_col",
    "goal_row",
    "goal_col",
    "n_success",
    "n_requested",
    "n_unique_paths",
    "n_unique_metric_outcomes",
    "risk_monotone",
    "length_monotone",
    "risk_violation",
    "length_violation",
    "adjacent_repeat_fraction",
    "relative_risk_reduction",
    "relative_length_increase",
    "material_difference",
    "saturation_beta",
    "complete",
    "monotonicity_investigation",
]


def load_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not contain a mapping")
    return raw


def contrast_class(value: float, low_below: float, high_above: float) -> str:
    if float(value) < low_below:
        return "low_contrast"
    if float(value) <= high_above:
        return "moderate_contrast"
    return "high_contrast"


def distance_bins_from_config(config: dict[str, Any]) -> list[DistanceBin]:
    bins = []
    for item in config["distance_bins"]:
        bins.append(
            DistanceBin(
                name=str(item["name"]),
                min_m=float(item["min_m"]),
                max_m=float(item["max_m"]),
                count=int(item["count"]),
                max_inclusive=bool(item.get("max_inclusive", False)),
            )
        )
    return bins


def assert_frozen_dataset(config: dict[str, Any], manifest: dict[str, Any]) -> None:
    if manifest.get("dataset_version") != config["expected_dataset_version"]:
        raise RuntimeError("dataset version does not match the planner config")
    if manifest.get("dataset_fingerprint") != config["expected_dataset_fingerprint"]:
        raise RuntimeError("dataset fingerprint does not match the planner config")
    counts = manifest.get("counts") or {}
    expected = config["expected_counts"]
    for key in ("accepted", "train", "val", "test"):
        if int(counts[key]) != int(expected[key]):
            raise RuntimeError(f"dataset {key} count {counts[key]} does not match the frozen pilot config")
    thresholds = manifest["risk_contrast_thresholds"]
    if not math.isclose(float(thresholds["low_below"]), float(config["risk_contrast_low_below"]), rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("config risk-contrast lower tertile does not match the manifest")
    if not math.isclose(float(thresholds["high_above"]), float(config["risk_contrast_high_above"]), rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("config risk-contrast upper tertile does not match the manifest")


def select_training_patches(records: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    train = filter_index(records, split="train")
    low = float(config["risk_contrast_low_below"])
    high = float(config["risk_contrast_high_above"])
    for record in train:
        expected = contrast_class(float(record["risk_contrast"]), low, high)
        if record.get("difficulty_class") != expected:
            raise RuntimeError(f"{record['patch_id']} difficulty label does not match the frozen tertiles")
    rng = np.random.default_rng(int(config["seed"]))
    selected = []
    for name, count in config["category_counts"].items():
        pool = sorted((record for record in train if record["difficulty_class"] == name), key=lambda item: item["patch_id"])
        if len(pool) < int(count):
            raise RuntimeError(f"not enough {name} training patches to select {count}")
        picks = rng.choice(len(pool), size=int(count), replace=False)
        selected.extend(pool[int(index)] for index in picks)
    splits = {record["split"] for record in selected}
    if splits != {"train"}:
        raise RuntimeError("pilot patch selection left the training split")
    return selected


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_ready(value.tolist())
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_ready(payload), indent=2) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return value


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in fields})


def software_versions() -> dict[str, str]:
    import matplotlib
    import scipy

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
    }


def plan_pair(
    traversable: np.ndarray,
    risk: np.ndarray,
    elevation: np.ndarray,
    slope: np.ndarray,
    roughness: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    transform: list[float],
    pair: EndpointPair,
    betas: list[float],
) -> list[dict[str, Any]]:
    rows = []
    for beta in betas:
        result = plan_path(
            traversable,
            risk,
            pair.start,
            pair.goal,
            spacing_x,
            spacing_y,
            beta,
            heuristic="octile",
        )
        validation = validate_path(
            result.path,
            traversable,
            risk,
            pair.start,
            pair.goal,
            spacing_x,
            spacing_y,
            beta,
            result.objective_cost,
            success=result.success,
        )
        metrics = metrics_from_path(
            result.path,
            risk=risk,
            elevation=elevation,
            slope=slope,
            roughness=roughness,
            spacing_x_m=spacing_x,
            spacing_y_m=spacing_y,
            beta=beta,
            runtime_s=result.runtime_s,
            expanded=result.expanded,
            success=result.success,
            valid=bool(result.success and validation.ok),
            status=result.status if validation.ok or not result.success else "invalid_path",
        )
        if result.success and result.path.shape[0] > 0:
            easting, northing = pixel_center_coordinates(result.path[:, 0], result.path[:, 1], transform)
            projected = np.column_stack([easting, northing])
        else:
            projected = np.zeros((0, 2), dtype=np.float64)
        rows.append(
            {
                "result": result,
                "validation": validation,
                "metrics": metrics,
                "projected": projected,
                "path_token": path_token(result.path) if result.success else b"",
            }
        )
    return rows


def write_trajectory(
    path: Path,
    *,
    patch_id: str,
    pair: EndpointPair,
    difficulty: str,
    fingerprint: str,
    seed: int,
    transform: list[float],
    spacing_x: float,
    spacing_y: float,
    planned: list[dict[str, Any]],
) -> None:
    offsets = [0]
    rc_parts = []
    xy_parts = []
    successes = []
    for item in planned:
        result: PlanResult = item["result"]
        successes.append(bool(result.success))
        if result.success and result.path.shape[0] > 0:
            rc_parts.append(result.path.astype(np.int32, copy=False))
            xy_parts.append(np.asarray(item["projected"], dtype=np.float64))
            offsets.append(offsets[-1] + int(result.path.shape[0]))
        else:
            offsets.append(offsets[-1])
    path_rc = np.concatenate(rc_parts, axis=0) if rc_parts else np.zeros((0, 2), dtype=np.int32)
    projected = np.concatenate(xy_parts, axis=0) if xy_parts else np.zeros((0, 2), dtype=np.float64)
    metadata = {
        "patch_id": patch_id,
        "pair_id": pair.pair_id,
        "difficulty_class": difficulty,
        "distance_category": pair.category,
        "euclidean_m": pair.euclidean_m,
        "start_row": pair.start[0],
        "start_col": pair.start[1],
        "goal_row": pair.goal[0],
        "goal_col": pair.goal[1],
        "dataset_fingerprint": fingerprint,
        "seed": seed,
        "transform": transform,
        "spacing_x_m": spacing_x,
        "spacing_y_m": spacing_y,
        "betas": [float(item["metrics"]["beta"]) for item in planned],
        "statuses": [item["metrics"]["status"] for item in planned],
        "validation_reasons": [item["validation"].reasons for item in planned],
        "metrics": [item["metrics"] for item in planned],
        "note": "Waypoint order is a grid sequence, not a timestamp. Terrain arrays are not stored.",
    }
    encoded = json.dumps(_json_ready(metadata), separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        betas=np.array([float(item["metrics"]["beta"]) for item in planned], dtype=np.float64),
        offsets=np.array(offsets, dtype=np.int32),
        path_rc=path_rc,
        projected_xy=projected,
        success=np.array(successes, dtype=np.uint8),
        metadata_json=np.frombuffer(encoded, dtype=np.uint8).copy(),
    )


def investigate_monotonicity(
    traversable: np.ndarray,
    risk: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    pair: EndpointPair,
    planned: list[dict[str, Any]],
    summary: dict[str, Any],
    significant: float,
) -> str:
    if summary["risk_monotone"] and summary["length_monotone"]:
        return "ok"
    if summary["risk_violation"] <= significant and summary["length_violation"] <= significant:
        return "numeric_tolerance"
    for item in planned:
        result: PlanResult = item["result"]
        if not result.success:
            return "incomplete"
        reference = plan_path(
            traversable,
            risk,
            pair.start,
            pair.goal,
            spacing_x,
            spacing_y,
            result.beta,
            heuristic="dijkstra",
        )
        if not reference.success or not costs_agree(reference.objective_cost, result.objective_cost, atol=1e-6, rtol=1e-8):
            return "search_error"
        if not item["validation"].ok:
            return "metric_inconsistency"
    return "unexplained_violation"


def metric_row(patch_id: str, difficulty: str, pair: EndpointPair, item: dict[str, Any]) -> dict[str, Any]:
    metrics = item["metrics"]
    return {
        "patch_id": patch_id,
        "difficulty_class": difficulty,
        "pair_id": pair.pair_id,
        "distance_category": pair.category,
        "euclidean_m": pair.euclidean_m,
        "start_row": pair.start[0],
        "start_col": pair.start[1],
        "goal_row": pair.goal[0],
        "goal_col": pair.goal[1],
        **metrics,
        "validation_reasons": item["validation"].reasons,
        "path_token": item["path_token"],
    }


def run_queries(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    limit_patches: Optional[int] = None,
    limit_pairs: Optional[int] = None,
    write_outputs: bool = False,
) -> dict[str, Any]:
    dataset_dir = Path(config["dataset_dir"]).resolve()
    for key in ("pilot_dir", "reports_dir", "figures_dir"):
        destination = Path(config["outputs"][key]).resolve()
        if destination == dataset_dir or dataset_dir in destination.parents:
            raise RuntimeError(f"{key} would write inside the frozen patch dataset")
    manifest = load_manifest(dataset_dir)
    assert_frozen_dataset(config, manifest)
    schema = manifest["array_schema"]
    selected = select_training_patches(load_index(dataset_dir), config)
    if limit_patches is not None:
        selected = selected[:limit_patches]
    bins = distance_bins_from_config(config)
    betas = [float(value) for value in config["beta_values"]]
    metric_rows: list[dict[str, Any]] = []
    consistency_rows: list[dict[str, Any]] = []
    sampling_reports = []
    started = time.perf_counter()
    queries = 0
    for record in selected:
        patch = load_catalog_patch(dataset_dir, record, schema)
        if patch.split != "train":
            raise RuntimeError(f"{patch.patch_id} is not a training patch")
        sampled = sample_start_goal(
            patch.traversable,
            patch.spacing_x_m,
            patch.spacing_y_m,
            bins,
            margin_pixels=int(config["margin_pixels"]),
            master_seed=int(config["seed"]),
            patch_id=patch.patch_id,
            max_attempts=int(config["max_sampling_attempts"]),
        )
        pairs = sampled.pairs if limit_pairs is None else sampled.pairs[:limit_pairs]
        sampling_reports.append(
            {
                "patch_id": patch.patch_id,
                "difficulty_class": patch.difficulty_class,
                "attempts": sampled.attempts,
                "obtained": sampled.obtained,
                "requested": sampled.requested,
                "failures": sampled.failures,
                "n_pairs_planned": len(pairs),
            }
        )
        for pair in pairs:
            planned = plan_pair(
                patch.traversable,
                patch.risk,
                patch.elevation,
                patch.slope,
                patch.roughness,
                patch.spacing_x_m,
                patch.spacing_y_m,
                patch.transform,
                pair,
                betas,
            )
            queries += len(planned)
            rows = [metric_row(patch.patch_id, patch.difficulty_class, pair, item) for item in planned]
            summary = preference_record(
                rows,
                length_atol=float(config["monotonicity_atol"]),
                risk_atol=float(config["monotonicity_atol"]),
                material_relative_change=float(config["material_relative_change"]),
                material_length_floor_m=float(config["material_length_floor_m"]),
                material_risk_floor=float(config["material_risk_floor"]),
            )
            summary["monotonicity_investigation"] = investigate_monotonicity(
                patch.traversable,
                patch.risk,
                patch.spacing_x_m,
                patch.spacing_y_m,
                pair,
                planned,
                summary,
                float(config["significant_violation"]),
            )
            summary.update(
                {
                    "patch_id": patch.patch_id,
                    "difficulty_class": patch.difficulty_class,
                    "pair_id": pair.pair_id,
                    "distance_category": pair.category,
                    "euclidean_m": pair.euclidean_m,
                    "start_row": pair.start[0],
                    "start_col": pair.start[1],
                    "goal_row": pair.goal[0],
                    "goal_col": pair.goal[1],
                    "risk_by_beta": {float(row["beta"]): row["accumulated_risk"] for row in rows},
                    "length_by_beta": {float(row["beta"]): row["path_length_m"] for row in rows},
                }
            )
            metric_rows.extend(rows)
            consistency_rows.append(summary)
            if write_outputs:
                destination = Path(config["outputs"]["pilot_dir"]) / "trajectories" / f"{patch.patch_id}_{pair.pair_id}.npz"
                write_trajectory(
                    destination,
                    patch_id=patch.patch_id,
                    pair=pair,
                    difficulty=patch.difficulty_class,
                    fingerprint=manifest["dataset_fingerprint"],
                    seed=int(config["seed"]),
                    transform=patch.transform,
                    spacing_x=patch.spacing_x_m,
                    spacing_y=patch.spacing_y_m,
                    planned=planned,
                )
            if queries % 100 == 0:
                logger.info("Completed %d planning queries", queries)
        logger.info("Finished patch %s (%s)", patch.patch_id, patch.difficulty_class)
    elapsed = time.perf_counter() - started
    return {
        "manifest": manifest,
        "selected_patches": [
            {
                "patch_id": record["patch_id"],
                "difficulty_class": record["difficulty_class"],
                "risk_contrast": record["risk_contrast"],
                "archive": record["archive"],
            }
            for record in selected
        ],
        "sampling": sampling_reports,
        "metric_rows": metric_rows,
        "consistency_rows": consistency_rows,
        "elapsed_s": elapsed,
        "queries": queries,
        "betas": betas,
    }


def _finite(values: list[float]) -> np.ndarray:
    array = np.array(values, dtype=np.float64)
    return array[np.isfinite(array)]


def _percentile_summary(values: list[float]) -> dict[str, float]:
    array = _finite(values)
    if array.size == 0:
        return {"n": 0, "median": math.nan, "p25": math.nan, "p75": math.nan, "mean": math.nan}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "mean": float(np.mean(array)),
    }


def capture_beta(row: dict[str, Any], fraction: float = 0.9) -> float:
    risks = row.get("risk_by_beta") or {}
    if not risks:
        return math.nan
    betas = sorted(float(beta) for beta in risks)
    base = float(risks[min(betas)])
    last = float(risks[max(betas)])
    if not math.isfinite(base) or not math.isfinite(last):
        return math.nan
    total = base - last
    if total <= 0.0:
        return float(min(betas))
    target = base - fraction * total
    for beta in betas:
        if float(risks[beta]) <= target + 1e-6:
            return float(beta)
    return float(max(betas))


def build_summary(config: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    rows = payload["metric_rows"]
    pairs = payload["consistency_rows"]
    betas = payload["betas"]
    success = [row for row in rows if row["success"] and row["valid"]]
    failed = [row for row in rows if not (row["success"] and row["valid"])]
    by_beta = {}
    for beta in betas:
        subset = [row for row in rows if float(row["beta"]) == float(beta)]
        ok = [row for row in subset if row["success"] and row["valid"]]
        by_beta[str(beta)] = {
            "queries": len(subset),
            "success": len(ok),
            "failed": len(subset) - len(ok),
            "runtime_s": _percentile_summary([float(row["runtime_s"]) for row in subset]),
            "expanded": _percentile_summary([float(row["expanded"]) for row in ok]),
            "path_length_m": _percentile_summary([float(row["path_length_m"]) for row in ok]),
            "accumulated_risk": _percentile_summary([float(row["accumulated_risk"]) for row in ok]),
        }
    complete = [row for row in pairs if row["complete"]]
    material = [row for row in complete if row["material_difference"]]
    multi_path = [row for row in complete if int(row["n_unique_paths"]) > 1]
    multi_metric = [row for row in complete if int(row["n_unique_metric_outcomes"]) > 1]
    monotone_ok = [row for row in complete if row["risk_monotone"] and row["length_monotone"]]
    investigations = {}
    for row in pairs:
        investigations[row["monotonicity_investigation"]] = investigations.get(row["monotonicity_investigation"], 0) + 1
    capture = [capture_beta(row) for row in material]
    late_gain = 0
    for row in material:
        risks = {float(beta): float(value) for beta, value in row["risk_by_beta"].items() if value is not None and math.isfinite(float(value))}
        if 20.0 not in risks or 30.0 not in risks or 0.0 not in risks:
            continue
        total = risks[0.0] - risks[30.0]
        if total > 1e-6 and (risks[20.0] - risks[30.0]) > 0.05 * total:
            late_gain += 1
    grouped = {}
    for difficulty in ("low_contrast", "moderate_contrast", "high_contrast"):
        for category in ("short", "medium", "long"):
            subset = [
                row for row in complete
                if row["difficulty_class"] == difficulty and row["distance_category"] == category
            ]
            grouped[f"{difficulty}:{category}"] = {
                "pairs": len(subset),
                "material_fraction": (sum(bool(row["material_difference"]) for row in subset) / len(subset)) if subset else math.nan,
                "relative_risk_reduction": _percentile_summary(
                    [float(row["relative_risk_reduction"]) for row in subset if math.isfinite(float(row["relative_risk_reduction"]))]
                ),
                "relative_length_increase": _percentile_summary(
                    [float(row["relative_length_increase"]) for row in subset if math.isfinite(float(row["relative_length_increase"]))]
                ),
            }
    sampling_failures = [
        {"patch_id": item["patch_id"], "failures": item["failures"]}
        for item in payload["sampling"]
        if item["failures"]
    ]
    finite_risk = [float(row["relative_risk_reduction"]) for row in complete if math.isfinite(float(row["relative_risk_reduction"]))]
    finite_length = [float(row["relative_length_increase"]) for row in complete if math.isfinite(float(row["relative_length_increase"]))]
    capture_summary = _percentile_summary(capture)
    if material and late_gain / len(material) > 0.10:
        recommendation = (
            "A substantial share of preference-sensitive pairs still reduces accumulated risk "
            "between beta 20 and beta 30. Keep beta 0 as the shortest-path baseline, include the "
            "tested grid through 30, and try at least one larger beta before freezing an expert dataset."
        )
    elif material:
        upper = capture_summary["p75"] if math.isfinite(capture_summary["p75"]) else max(betas)
        recommendation = (
            f"Most of the observed risk reduction on sensitive pairs is reached by about beta {upper:.3g}. "
            "A future expert dataset can use beta 0 plus values spread through that range, including the "
            "pilot values that fall inside it. Beta 30 is sufficient for this terrain sample; it is not a "
            "claim that a larger weight would never move a path."
        )
    else:
        recommendation = (
            "This pilot did not find materially different length and risk outcomes. "
            "Do not freeze a wide beta grid for an expert dataset until a broader sample shows a response."
        )
    return {
        "queries": payload["queries"],
        "elapsed_s": payload["elapsed_s"],
        "success": len(success),
        "failed": len(failed),
        "pairs": len(pairs),
        "complete_pairs": len(complete),
        "unique_path_fraction": (len(multi_path) / len(complete)) if complete else math.nan,
        "unique_metric_fraction": (len(multi_metric) / len(complete)) if complete else math.nan,
        "material_fraction": (len(material) / len(complete)) if complete else math.nan,
        "monotonicity_success_fraction": (len(monotone_ok) / len(complete)) if complete else math.nan,
        "monotonicity_investigation": investigations,
        "adjacent_repeat_fraction": _percentile_summary(
            [float(row["adjacent_repeat_fraction"]) for row in complete]
        ),
        "relative_risk_reduction": _percentile_summary(
            [float(row["relative_risk_reduction"]) for row in complete if math.isfinite(float(row["relative_risk_reduction"]))]
        ),
        "relative_length_increase": _percentile_summary(
            [float(row["relative_length_increase"]) for row in complete if math.isfinite(float(row["relative_length_increase"]))]
        ),
        "capture_beta_for_90_percent_of_risk_reduction": capture_summary,
        "pairs_still_improving_between_beta_20_and_30": late_gain,
        "by_beta": by_beta,
        "by_terrain_and_distance": grouped,
        "sampling_failures": sampling_failures,
        "recommendation": recommendation,
        "insensitive_example_count": sum(row["complete"] and int(row["n_unique_paths"]) == 1 for row in pairs),
        "minimum_relative_risk_reduction": min(finite_risk) if finite_risk else math.nan,
        "pairs_with_length_increase_below_2_percent": sum(value < 0.02 for value in finite_length),
        "pairs_with_a_single_raw_path": sum(int(row["n_unique_paths"]) == 1 for row in complete),
    }


def choose_examples(pairs: list[dict[str, Any]]) -> dict[str, Optional[dict[str, Any]]]:
    """Deterministic example rules. Sensitive and insensitive pairs are selected by metrics."""
    examples: dict[str, Optional[dict[str, Any]]] = {}
    for difficulty in ("low_contrast", "moderate_contrast", "high_contrast"):
        pool = [row for row in pairs if row["difficulty_class"] == difficulty and row["complete"]]
        medium = [row for row in pool if row["distance_category"] == "medium"]
        examples[difficulty] = (medium or pool or [None])[0]
    sensitive = [row for row in pairs if row["complete"] and row["material_difference"] and math.isfinite(float(row["relative_risk_reduction"]))]
    sensitive.sort(key=lambda row: (-float(row["relative_risk_reduction"]), row["patch_id"], row["pair_id"]))
    examples["preference_sensitive"] = sensitive[0] if sensitive else None
    insensitive = [row for row in pairs if row["complete"] and int(row["n_unique_paths"]) == 1]
    rank = {"high_contrast": 0, "moderate_contrast": 1, "low_contrast": 2}
    insensitive.sort(key=lambda row: (rank.get(row["difficulty_class"], 9), row["patch_id"], row["pair_id"]))
    examples["preference_insensitive"] = insensitive[0] if insensitive else None
    responsive = [
        row for row in pairs
        if row["complete"] and math.isfinite(float(row["relative_risk_reduction"])) and math.isfinite(float(row["relative_length_increase"]))
    ]
    responsive.sort(key=lambda row: (float(row["relative_risk_reduction"]), abs(float(row["relative_length_increase"])), row["patch_id"], row["pair_id"]))
    examples["least_responsive"] = responsive[0] if responsive else None
    return examples


def _extent(metadata: dict[str, Any]) -> list[float]:
    bounds = metadata["georeference"]["bounds"]
    return [bounds["left"], bounds["right"], bounds["bottom"], bounds["top"]]


def _slice_paths(archive: np.lib.npyio.NpzFile) -> list[tuple[float, np.ndarray, np.ndarray]]:
    betas = archive["betas"]
    offsets = archive["offsets"]
    rc = archive["path_rc"]
    xy = archive["projected_xy"]
    success = archive["success"]
    paths = []
    for index, beta in enumerate(betas):
        if not bool(success[index]):
            continue
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        paths.append((float(beta), rc[start:stop], xy[start:stop]))
    return paths


def _draw_paths(ax: Any, paths: list[tuple[float, np.ndarray, np.ndarray]], betas: list[float]) -> None:
    prominent = {0.0, 5.0, 30.0}
    for beta, _rc, xy in sorted(paths, key=lambda item: -item[0]):
        if xy.shape[0] == 0:
            continue
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=BETA_COLORS.get(beta, "#333333"),
            linewidth=2.6 if beta in prominent else 1.2,
            alpha=0.95 if beta in prominent else 0.75,
            label=f"beta {beta:g}",
            zorder=3 + betas.index(beta) if beta in betas else 3,
        )


def save_scenario_figures(
    config: dict[str, Any],
    example: dict[str, Any],
    role: str,
    schema: dict[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    dataset_dir = Path(config["dataset_dir"])
    records = filter_index(load_index(dataset_dir), patch_id=example["patch_id"], split="train")
    patch = load_catalog_patch(dataset_dir, records[0], schema)
    archive_path = Path(config["outputs"]["pilot_dir"]) / "trajectories" / f"{example['patch_id']}_{example['pair_id']}.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        paths = _slice_paths(archive)
        metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
    extent = _extent(patch.metadata)
    start_xy = pixel_center_coordinates(
        np.array([example["start_row"]]),
        np.array([example["start_col"]]),
        patch.transform,
    )
    goal_xy = pixel_center_coordinates(
        np.array([metadata["goal_row"]]),
        np.array([metadata["goal_col"]]),
        patch.transform,
    )
    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    layers = (
        ("ortho", patch.arrays["ortho"], "gray", None, None, "ORTHO DN", "Aligned ORTHO"),
        ("risk", patch.arrays["risk"], "inferno", 0.0, 1.0, "Risk (dimensionless)", "Terrain risk"),
        ("slope", patch.arrays["slope"], "magma", 0.0, 25.0, "Slope (degree)", "Slope"),
        ("obstacle_mask", patch.arrays["obstacle_mask"], ListedColormap(["#d9d9d9", "#d73027"]), 0.0, 1.0, "Obstacle mask", "Obstacle mask"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 11), constrained_layout=True)
    xs = np.concatenate([xy[:, 0] for _beta, _rc, xy in paths if xy.shape[0]])
    ys = np.concatenate([xy[:, 1] for _beta, _rc, xy in paths if xy.shape[0]])
    pad = 40.0
    x_limits = (max(extent[0], float(xs.min()) - pad), min(extent[1], float(xs.max()) + pad))
    y_limits = (max(extent[2], float(ys.min()) - pad), min(extent[3], float(ys.max()) + pad))
    for ax, (_key, image, cmap, vmin, vmax, label, title) in zip(axes.ravel(), layers):
        shown = np.ma.masked_invalid(np.asarray(image, dtype=np.float64))
        handle = ax.imshow(shown, origin="upper", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        _draw_paths(ax, paths, [float(value) for value in config["beta_values"]])
        ax.scatter(start_xy[0], start_xy[1], s=46, c="white", edgecolors="black", marker="o", zorder=6, label="Start")
        ax.scatter(goal_xy[0], goal_xy[1], s=46, c="black", marker="X", zorder=6, label="Goal")
        ax.set_xlim(*x_limits)
        y_bottom, y_top = ax.get_ylim()
        if y_bottom > y_top:
            ax.set_ylim(y_limits[1], y_limits[0])
        else:
            ax.set_ylim(*y_limits)
        ax.set_aspect("equal")
        ax.ticklabel_format(axis="both", useOffset=False, style="plain")
        ax.set_title(title)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        if _key == "obstacle_mask":
            ax.legend(handles=[Patch(facecolor="#d9d9d9", edgecolor="black", label="Free"), Patch(facecolor="#d73027", label="Blocked")], loc="upper right", fontsize=8)
        else:
            fig.colorbar(handle, ax=ax, fraction=0.046, pad=0.04, label=label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Keep one legend entry per beta plus start and goal.
    dedup = {}
    for handle, label in zip(handles, labels):
        dedup[label] = handle
    fig.legend(dedup.values(), dedup.keys(), loc="outside lower center", ncol=5, fontsize=8)
    fig.suptitle(
        f"{role.replace('_', ' ')}: {example['patch_id']} {example['pair_id']} "
        f"({example['difficulty_class']}, {example['distance_category']}, {float(example['euclidean_m']):.1f} m)"
    )
    fig.savefig(figure_dir / f"{role}_maps.png", dpi=160)
    plt.close(fig)

    betas = []
    lengths = []
    risks = []
    for item in metadata["metrics"]:
        if not item.get("success"):
            continue
        betas.append(float(item["beta"]))
        lengths.append(float(item["path_length_m"]))
        risks.append(float(item["accumulated_risk"]))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    colors = [BETA_COLORS.get(beta, "#333333") for beta in betas]
    axes[0].plot(betas, lengths, color="#333333", linewidth=1.0)
    axes[0].scatter(betas, lengths, c=colors, s=42, zorder=3)
    for beta in (0.0, 5.0, 30.0):
        if beta in betas:
            index = betas.index(beta)
            axes[0].scatter([beta], [lengths[index]], s=90, facecolors="none", edgecolors="black", linewidths=1.2, zorder=4)
    axes[0].set_xlabel("beta")
    axes[0].set_ylabel("Path length (projected m)")
    axes[0].set_title("Path length")
    axes[1].plot(betas, risks, color="#333333", linewidth=1.0)
    axes[1].scatter(betas, risks, c=colors, s=42, zorder=3)
    for beta in (0.0, 5.0, 30.0):
        if beta in betas:
            index = betas.index(beta)
            axes[1].scatter([beta], [risks[index]], s=90, facecolors="none", edgecolors="black", linewidths=1.2, zorder=4)
    axes[1].set_xlabel("beta")
    axes[1].set_ylabel("Accumulated risk (m · risk)")
    axes[1].set_title("Accumulated terrain risk")
    fig.suptitle(f"{role.replace('_', ' ')} response to beta")
    fig.savefig(figure_dir / f"{role}_curves.png", dpi=160)
    plt.close(fig)


def save_aggregate_figures(config: dict[str, Any], pairs: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    betas = [float(value) for value in config["beta_values"]]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), constrained_layout=True)
    for ax, field, ylabel, title in (
        (axes[0, 0], "path_length_m", "Path length (projected m)", "Path length versus beta"),
        (axes[0, 1], "accumulated_risk", "Accumulated risk (m · risk)", "Accumulated risk versus beta"),
    ):
        medians = []
        low = []
        high = []
        for beta in betas:
            values = _finite([float(row[field]) for row in rows if float(row["beta"]) == beta and row["success"] and row["valid"]])
            if values.size == 0:
                medians.append(math.nan)
                low.append(math.nan)
                high.append(math.nan)
            else:
                medians.append(float(np.median(values)))
                low.append(float(np.percentile(values, 25)))
                high.append(float(np.percentile(values, 75)))
        ax.fill_between(betas, low, high, color="#9ecae1", label="Interquartile range")
        ax.plot(betas, medians, color="#08519c", marker="o", label="Median")
        for beta in (0.0, 5.0, 30.0):
            if beta in betas:
                index = betas.index(beta)
                ax.scatter([beta], [medians[index]], s=80, facecolors="none", edgecolors="black", zorder=4)
        ax.set_xlabel("beta")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    for ax, field, ylabel, title in (
        (axes[1, 0], "path_length_m", "Length change relative to beta = 0", "Relative path length"),
        (axes[1, 1], "accumulated_risk", "Risk change relative to beta = 0", "Relative accumulated risk"),
    ):
        medians, low, high = [], [], []
        baselines = {
            (row["patch_id"], row["pair_id"]): row
            for row in rows
            if row["success"] and row["valid"] and float(row["beta"]) == 0.0
        }
        for beta in betas:
            values = []
            for row in rows:
                if not (row["success"] and row["valid"]) or float(row["beta"]) != beta:
                    continue
                baseline = baselines.get((row["patch_id"], row["pair_id"]))
                if baseline is None or float(baseline[field]) == 0.0:
                    continue
                if field == "path_length_m":
                    values.append((float(row[field]) - float(baseline[field])) / float(baseline[field]))
                else:
                    values.append((float(baseline[field]) - float(row[field])) / float(baseline[field]))
            finite = _finite(values)
            if finite.size == 0:
                medians.append(math.nan)
                low.append(math.nan)
                high.append(math.nan)
            else:
                medians.append(float(np.median(finite)))
                low.append(float(np.percentile(finite, 25)))
                high.append(float(np.percentile(finite, 75)))
        ax.fill_between(betas, low, high, color="#a1d99b", label="Interquartile range")
        ax.plot(betas, medians, color="#006d2c", marker="o", label="Median")
        ax.axhline(0.0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("beta")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.savefig(figure_dir / "aggregate_preference_response.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    colors = {"low_contrast": "#1b9e77", "moderate_contrast": "#7570b3", "high_contrast": "#d95f02"}
    markers = {"short": "o", "medium": "s", "long": "^"}
    for difficulty, color in colors.items():
        for category, marker in markers.items():
            subset = [
                row for row in pairs
                if row["complete"] and row["difficulty_class"] == difficulty and row["distance_category"] == category
                and math.isfinite(float(row["relative_length_increase"])) and math.isfinite(float(row["relative_risk_reduction"]))
            ]
            if not subset:
                continue
            ax.scatter(
                [float(row["relative_length_increase"]) for row in subset],
                [float(row["relative_risk_reduction"]) for row in subset],
                c=color,
                marker=marker,
                s=28,
                alpha=0.85,
                label=f"{difficulty.replace('_', ' ')}, {category}",
            )
    ax.set_xlabel("Relative path-length increase versus beta = 0")
    ax.set_ylabel("Relative accumulated-risk reduction versus beta = 0")
    ax.set_title("Distance-risk trade-off at the largest beta")
    ax.axhline(0.0, color="#bbbbbb", linewidth=0.8)
    ax.axvline(0.0, color="#bbbbbb", linewidth=0.8)
    ax.legend(fontsize=7, loc="best")
    fig.savefig(figure_dir / "aggregate_tradeoff.png", dpi=160)
    plt.close(fig)


def write_report(path: Path, summary: dict[str, Any], examples: dict[str, Optional[dict[str, Any]]]) -> None:
    lines = [
        "Preference-conditioned A* pilot",
        "",
        f"Queries: {summary['queries']}",
        f"Successful: {summary['success']}",
        f"Failed: {summary['failed']}",
        f"Elapsed seconds: {summary['elapsed_s']:.3f}",
        f"Complete pairs: {summary['complete_pairs']}",
        f"Fraction with more than one raw path: {summary['unique_path_fraction']}",
        f"Fraction with more than one metric outcome: {summary['unique_metric_fraction']}",
        f"Fraction with a material length or risk change: {summary['material_fraction']}",
        f"Monotonicity success fraction: {summary['monotonicity_success_fraction']}",
        f"Investigation counts: {summary['monotonicity_investigation']}",
        "",
        summary["recommendation"],
        "",
        "Examples:",
    ]
    for role, example in examples.items():
        if example is None:
            lines.append(f"- {role}: none")
        else:
            lines.append(
                f"- {role}: {example['patch_id']} {example['pair_id']} "
                f"{example['difficulty_class']} {example['distance_category']} "
                f"risk reduction {example.get('relative_risk_reduction')} "
                f"length increase {example.get('relative_length_increase')}"
            )
    if examples.get("preference_insensitive") is None:
        lines.append("No sampled pair kept one raw path at every beta.")
    if summary["sampling_failures"]:
        lines.append("")
        lines.append("Sampling failures:")
        for item in summary["sampling_failures"]:
            lines.append(f"- {item['patch_id']}: {item['failures']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_pilot(config: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    summary = build_summary(config, payload)
    reports = Path(config["outputs"]["reports_dir"])
    pilot_dir = Path(config["outputs"]["pilot_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    pilot_dir.mkdir(parents=True, exist_ok=True)
    manifest = payload["manifest"]
    examples = choose_examples(payload["consistency_rows"])
    pilot_manifest = {
        "dataset_version": manifest["dataset_version"],
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "source_preprocessing_fingerprint": manifest["source_preprocessing_fingerprint"],
        "planner_config": config,
        "seed": config["seed"],
        "beta_values": payload["betas"],
        "selected_patches": payload["selected_patches"],
        "sampling": payload["sampling"],
        "software": software_versions(),
        "storage": {
            "trajectories": "outputs/pilot/trajectories/{patch_id}_{pair_id}.npz",
            "path_encoding": "path_rc and projected_xy are concatenated; offsets[i]:offsets[i+1] is beta i",
            "terrain_arrays_stored": False,
            "metadata": "UTF-8 JSON in uint8 metadata_json; load with np.load(..., allow_pickle=False)",
        },
        "objective": "J = L + beta * R, with R the distance-integrated mean endpoint risk",
        "terminology": "beta = 0 is shortest. Larger beta is risk-averse. Neither label means fastest or provably safest.",
        "examples": {
            role: None if example is None else {
                "patch_id": example["patch_id"],
                "pair_id": example["pair_id"],
                "rule": role,
            }
            for role, example in examples.items()
        },
    }
    write_json(pilot_dir / "pilot_manifest.json", pilot_manifest)
    write_json(reports / "pilot_summary.json", summary)
    write_json(reports / "pilot_manifest.json", pilot_manifest)
    write_csv(reports / "pilot_metrics.csv", METRIC_FIELDS, payload["metric_rows"])
    consistency_for_csv = []
    for row in payload["consistency_rows"]:
        exported = dict(row)
        exported.pop("risk_by_beta", None)
        exported.pop("length_by_beta", None)
        exported.pop("path_token", None)
        consistency_for_csv.append(exported)
    write_csv(reports / "preference_consistency.csv", CONSISTENCY_FIELDS, consistency_for_csv)
    write_report(reports / "pilot_report.txt", summary, examples)
    schema = manifest["array_schema"]
    for role, example in examples.items():
        if example is None:
            continue
        save_scenario_figures(config, example, role, schema)
    save_aggregate_figures(config, payload["consistency_rows"], payload["metric_rows"])
    return summary


def benchmark(config: dict[str, Any]) -> dict[str, Any]:
    """Time a few full-resolution training queries and scale to 20 x 20 x 7."""
    started = time.perf_counter()
    payload = run_queries(config, [], limit_patches=1, limit_pairs=3, write_outputs=False)
    elapsed = time.perf_counter() - started
    full_queries = 20 * 20 * len(config["beta_values"])
    per_query = elapsed / payload["queries"] if payload["queries"] else math.nan
    estimate = {
        "benchmark_queries": payload["queries"],
        "benchmark_elapsed_s": elapsed,
        "seconds_per_query": per_query,
        "estimated_full_pilot_s": per_query * full_queries,
        "estimated_full_pilot_queries": full_queries,
        "patch_id": payload["selected_patches"][0]["patch_id"] if payload["selected_patches"] else None,
        "sampling": payload["sampling"],
    }
    destination = Path(config["outputs"]["reports_dir"]) / "benchmark.json"
    write_json(destination, estimate)
    logger.info(
        "Benchmark %d queries in %.2f s. Estimated full pilot %.1f s.",
        payload["queries"],
        elapsed,
        estimate["estimated_full_pilot_s"],
    )
    return estimate


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser(description="Preference-conditioned A* pilot on frozen training patches")
    parser.add_argument("--config", type=Path, default=Path("configs/planner.yaml"))
    parser.add_argument("--mode", choices=("benchmark", "pilot"), default="benchmark")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.mode == "benchmark":
        benchmark(config)
    else:
        payload = run_queries(config, [], write_outputs=True)
        summary = save_pilot(config, payload)
        logger.info(
            "Pilot finished: %d/%d successful queries in %.1f s",
            summary["success"],
            summary["queries"],
            summary["elapsed_s"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
