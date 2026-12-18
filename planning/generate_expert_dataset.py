"""Build and check preference-conditioned expert trajectories.

Stage A compares arc-length representations of the existing pilot paths.
Stage B plans a 100-patch training subset into a staging directory.
Stage C can plan every patch, and it does not run unless
``--approve-full-dataset`` is passed after those two stages have been reviewed.

Uniform arc-length waypoints are a geometric representation. They are not
timestamps, and a resampled curve is not an exact discrete A* optimum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import numpy as np

from planning.dataset_validation import summarize_index, validate_archive
from planning.patch_loader import load_catalog_patch, load_index, load_manifest, pixel_center_coordinates
from planning.run_pilot import assert_frozen_dataset, distance_bins_from_config, load_config, plan_pair
from planning.sample_start_goal import sample_start_goal
from planning.trajectory_dataset import (
    FAILURE_COLLISION,
    FAILURE_DEGENERATE,
    FAILURE_ENDPOINT,
    FAILURE_OK,
    FAILURE_OUT_OF_BOUNDS,
    FAILURE_PLANNING,
    MISSING,
    ARCHIVE_FORMAT,
    archive_is_complete,
    assert_compatible_directory,
    config_fingerprint,
    index_records_from_archive,
    output_directory_is_safe,
    pack_patch_archive,
    preference_arrays,
    read_metadata,
    reconstruct_raw_path,
    select_training_patches,
    write_index,
    write_patch_archive,
)
from planning.trajectory_processing import (
    BETA_REFERENCE,
    assess_polyline,
    chord_deviation_m,
    denormalize_xy,
    normalize_rc,
    path_identity,
    percentile_summary,
    point_to_polyline_distance,
    relative_change,
    resample_polyline,
)


def scientific_payload(config: dict[str, Any], waypoint_count: int) -> dict[str, Any]:
    return {
        "dataset_fingerprint": config["expected_dataset_fingerprint"],
        "seed": int(config["seed"]),
        "beta_values": [float(value) for value in config["beta_values"]],
        "beta_reference": float(config["beta_reference"]),
        "distance_bins": config["distance_bins"],
        "margin_pixels": int(config["margin_pixels"]),
        "max_sampling_attempts": int(config["max_sampling_attempts"]),
        "stage_b_counts": config["stage_b_counts"],
        "waypoint_count": int(waypoint_count),
        "monotonicity_atol": float(config["monotonicity_atol"]),
    }


def resolve_waypoint_count(config: dict[str, Any]) -> int:
    value = config.get("waypoint_count")
    if value is not None:
        return int(value)
    path = Path(config["outputs"]["representation_dir"]) / "comparison.json"
    if not path.is_file():
        raise RuntimeError("waypoint_count is unset and the representation comparison has not been written")
    report = json.loads(path.read_text(encoding="utf-8"))
    return int(report["recommendation"]["waypoint_count"])


def encode_path(
    path: np.ndarray,
    traversable: np.ndarray,
    risk: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    height: int,
    width: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    n_waypoints: int,
    endpoint_tolerance_m: float,
) -> dict[str, Any]:
    """Resample one raw path and score the float32 curve a model would see."""
    raw = np.asarray(path, dtype=np.float64)
    resampled, _length, degenerate = resample_polyline(raw, spacing_x, spacing_y, n_waypoints)
    normalized = normalize_rc(resampled[:, 0], resampled[:, 1], height, width).astype(np.float32)
    start_xy = normalize_rc(np.array([start[0]]), np.array([start[1]]), height, width).astype(np.float32)[0]
    goal_xy = normalize_rc(np.array([goal[0]]), np.array([goal[1]]), height, width).astype(np.float32)[0]
    normalized[0] = start_xy
    normalized[-1] = goal_xy
    rows, cols = denormalize_xy(normalized, height, width)
    endpoint_error = max(
        math.hypot((float(rows[0]) - start[0]) * spacing_y, (float(cols[0]) - start[1]) * spacing_x),
        math.hypot((float(rows[-1]) - goal[0]) * spacing_y, (float(cols[-1]) - goal[1]) * spacing_x),
    )
    stored = np.column_stack([rows, cols])
    stored[0] = (float(start[0]), float(start[1]))
    stored[-1] = (float(goal[0]), float(goal[1]))
    assessed = assess_polyline(stored, traversable, spacing_x, spacing_y, risk)
    raw_assessed = assess_polyline(raw, traversable, spacing_x, spacing_y, risk)
    code = FAILURE_OK
    reasons = list(assessed["reasons"])
    if degenerate:
        code = FAILURE_DEGENERATE
    elif "out_of_bounds" in reasons:
        code = FAILURE_OUT_OF_BOUNDS
    elif "collision" in reasons or "non_finite_risk" in reasons:
        code = FAILURE_COLLISION
    elif endpoint_error > endpoint_tolerance_m:
        code = FAILURE_ENDPOINT
    elif not assessed["ok"]:
        code = FAILURE_COLLISION
    return {
        "waypoints": normalized,
        "assessed": assessed,
        "raw_assessed": raw_assessed,
        "chord": chord_deviation_m(raw, stored, spacing_x, spacing_y),
        "endpoint_error": endpoint_error,
        "code": code,
        "valid": code == FAILURE_OK,
        "waypoint_hash": hashlib.sha256(np.ascontiguousarray(normalized).tobytes()).digest(),
    }


def recommend_waypoint_count(summaries: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Prefer the smallest collision-free count that stays within the fidelity gates."""
    eligible = []
    for count, stats in summaries.items():
        chord = float(stats["chord_deviation_m"]["p95"])
        length_error = float(stats["absolute_relative_length"]["p95"])
        if (
            stats["representation_valid_rate"] == 1.0
            and stats["collision_free_rate"] == 1.0
            and chord <= 1.0
            and length_error <= 0.01
        ):
            eligible.append(int(count))
    if eligible:
        chosen = min(eligible)
        reason = (
            "Smallest compared waypoint count with every resampled curve valid, "
            "p95 chord deviation at most 1 m, and p95 absolute relative length error at most 1%."
        )
    else:
        perfect = [int(count) for count, stats in summaries.items() if stats["representation_valid_rate"] == 1.0]
        pool = perfect or [int(count) for count in summaries]
        chosen = min(pool, key=lambda count: (float(summaries[count]["chord_deviation_m"]["p95"]), count))
        reason = (
            "No compared count met the collision-free, 1 m chord, and 1% length gates together. "
            "Selected the feasible count with the smallest p95 chord deviation."
        )
    return {"waypoint_count": chosen, "reason": reason}


def _nan_row() -> dict[str, float]:
    return {
        "discrete_length_m": math.nan,
        "discrete_risk": math.nan,
        "discrete_cost": math.nan,
        "continuous_length_m": math.nan,
        "continuous_risk": math.nan,
        "resampled_length_m": math.nan,
        "resampled_risk": math.nan,
        "endpoint_error_m": math.nan,
        "chord_deviation_m": math.nan,
    }


def generate_patch(
    record: dict[str, Any],
    config: dict[str, Any],
    fingerprint: str,
    output_dir: Path,
    schema: dict[str, Any],
) -> dict[str, Any]:
    destination = Path(output_dir) / record["split"] / f"{record['patch_id']}.npz"
    if archive_is_complete(destination, fingerprint):
        return _summary_from_archive(destination, "skipped", 0.0)
    started = time.perf_counter()
    patch = load_catalog_patch(Path(config["dataset_dir"]), record, schema)
    betas = [float(value) for value in config["beta_values"]]
    n_waypoints = int(config["waypoint_count"])
    sampled = sample_start_goal(
        patch.traversable,
        patch.spacing_x_m,
        patch.spacing_y_m,
        distance_bins_from_config(config),
        margin_pixels=int(config["margin_pixels"]),
        master_seed=int(config["seed"]),
        patch_id=patch.patch_id,
        max_attempts=int(config["max_sampling_attempts"]),
    )
    n_pairs = len(sampled.pairs)
    n_beta = len(betas)
    height, width = patch.traversable.shape
    beta, linear, logarithmic = preference_arrays(betas, float(config["beta_reference"]))
    start_rc = np.zeros((n_pairs, 2), dtype=np.int32)
    goal_rc = np.zeros((n_pairs, 2), dtype=np.int32)
    start_normalized = np.zeros((n_pairs, 2), dtype=np.float32)
    goal_normalized = np.zeros((n_pairs, 2), dtype=np.float32)
    waypoints = np.full((n_pairs, n_beta, n_waypoints, 2), np.nan, dtype=np.float32)
    planning_success = np.zeros((n_pairs, n_beta), dtype=np.uint8)
    path_valid = np.zeros((n_pairs, n_beta), dtype=np.uint8)
    representation_valid = np.zeros((n_pairs, n_beta), dtype=np.uint8)
    failure_code = np.full((n_pairs, n_beta), FAILURE_PLANNING, dtype=np.int16)
    path_sha = np.zeros((n_pairs, n_beta, 32), dtype=np.uint8)
    waypoint_sha = np.zeros((n_pairs, n_beta, 32), dtype=np.uint8)
    metric_names = list(_nan_row())
    metrics = {name: np.full((n_pairs, n_beta), np.nan, dtype=np.float64) for name in metric_names}
    runtime = np.zeros((n_pairs, n_beta), dtype=np.float64)
    expanded = np.zeros((n_pairs, n_beta), dtype=np.int32)
    raw_parts: list[np.ndarray] = []
    offsets = [0]
    pair_meta = []
    for pair_index, pair in enumerate(sampled.pairs):
        start_rc[pair_index] = pair.start
        goal_rc[pair_index] = pair.goal
        start_normalized[pair_index] = normalize_rc(
            np.array([pair.start[0]]), np.array([pair.start[1]]), height, width
        ).astype(np.float32)[0]
        goal_normalized[pair_index] = normalize_rc(
            np.array([pair.goal[0]]), np.array([pair.goal[1]]), height, width
        ).astype(np.float32)[0]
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
        statuses = []
        reasons = []
        for beta_index, item in enumerate(planned):
            result = item["result"]
            validation = item["validation"]
            reported = item["metrics"]
            runtime[pair_index, beta_index] = float(result.runtime_s)
            expanded[pair_index, beta_index] = int(result.expanded)
            statuses.append(str(reported["status"]))
            reasons.append(list(validation.reasons))
            success = bool(result.success and result.path.shape[0] >= 2)
            planning_success[pair_index, beta_index] = int(success)
            path_valid[pair_index, beta_index] = int(success and validation.ok)
            if not success:
                offsets.append(offsets[-1])
                continue
            encoded = encode_path(
                result.path,
                patch.traversable,
                patch.risk,
                patch.spacing_x_m,
                patch.spacing_y_m,
                height,
                width,
                pair.start,
                pair.goal,
                n_waypoints,
                float(config["endpoint_tolerance_m"]),
            )
            waypoints[pair_index, beta_index] = encoded["waypoints"]
            raw_parts.append(np.asarray(result.path, dtype=np.int32))
            offsets.append(offsets[-1] + int(result.path.shape[0]))
            path_sha[pair_index, beta_index] = np.frombuffer(path_identity(result.path), dtype=np.uint8)
            waypoint_sha[pair_index, beta_index] = np.frombuffer(encoded["waypoint_hash"], dtype=np.uint8)
            representation_valid[pair_index, beta_index] = int(bool(validation.ok) and encoded["valid"])
            failure_code[pair_index, beta_index] = int(encoded["code"])
            raw_metrics = encoded["raw_assessed"]
            sampled_metrics = encoded["assessed"]
            metrics["discrete_length_m"][pair_index, beta_index] = float(reported["path_length_m"])
            metrics["discrete_risk"][pair_index, beta_index] = float(reported["accumulated_risk"])
            metrics["discrete_cost"][pair_index, beta_index] = float(result.objective_cost)
            metrics["continuous_length_m"][pair_index, beta_index] = float(raw_metrics["length_m"])
            metrics["continuous_risk"][pair_index, beta_index] = float(raw_metrics["accumulated_risk"])
            metrics["resampled_length_m"][pair_index, beta_index] = float(sampled_metrics["length_m"])
            metrics["resampled_risk"][pair_index, beta_index] = float(sampled_metrics["accumulated_risk"])
            metrics["endpoint_error_m"][pair_index, beta_index] = float(encoded["endpoint_error"])
            metrics["chord_deviation_m"][pair_index, beta_index] = float(encoded["chord"])
        pair_meta.append(
            {
                "pair_id": pair.pair_id,
                "category": pair.category,
                "euclidean_m": float(pair.euclidean_m),
                "start_row": int(pair.start[0]),
                "start_col": int(pair.start[1]),
                "goal_row": int(pair.goal[0]),
                "goal_col": int(pair.goal[1]),
                "component": int(pair.component),
                "statuses": statuses,
                "validation_reasons": reasons,
            }
        )
    raw_rc = np.concatenate(raw_parts, axis=0) if raw_parts else np.zeros((0, 2), dtype=np.int32)
    metadata = {
        "archive_format": ARCHIVE_FORMAT,
        "archive_status": "complete",
        "config_fingerprint": fingerprint,
        "dataset_fingerprint": config["expected_dataset_fingerprint"],
        "patch_id": patch.patch_id,
        "split": patch.split,
        "difficulty_class": record["difficulty_class"],
        "risk_contrast": float(record["risk_contrast"]),
        "height": int(height),
        "width": int(width),
        "transform": [float(value) for value in patch.transform],
        "spacing_x_m": float(patch.spacing_x_m),
        "spacing_y_m": float(patch.spacing_y_m),
        "waypoint_count": n_waypoints,
        "beta_reference": float(config["beta_reference"]),
        "beta_values": betas,
        "preference_definition": {
            "linear": "beta / beta_reference",
            "log": "log1p(beta) / log1p(beta_reference)",
            "inverse_linear": "p_linear * beta_reference",
            "inverse_log": "expm1(p_log * log1p(beta_reference))",
        },
        "missing_value": MISSING,
        "coordinate_convention": "x = 2*col/(W-1)-1; y = 1-2*row/(H-1); positive y is north",
        "resampling": "Piecewise-linear uniform arc length. Not physical time and not a discrete A* optimum.",
        "n_pairs": n_pairs,
        "n_beta": n_beta,
        "pairs": pair_meta,
        "sampling_failures": list(sampled.failures),
        "sampling_obtained": sampled.obtained,
        "sampling_requested": sampled.requested,
        "sampling_attempts": sampled.attempts,
    }
    arrays = pack_patch_archive(
        metadata=metadata,
        start_rc=start_rc,
        goal_rc=goal_rc,
        start_normalized=start_normalized,
        goal_normalized=goal_normalized,
        beta=beta,
        preference_linear=linear,
        preference_log=logarithmic,
        waypoints_normalized=waypoints,
        raw_rc=raw_rc,
        raw_offsets=np.asarray(offsets, dtype=np.int64),
        planning_success=planning_success,
        path_valid=path_valid,
        representation_valid=representation_valid,
        failure_code=failure_code,
        path_sha256=path_sha,
        discrete_length_m=metrics["discrete_length_m"],
        discrete_risk=metrics["discrete_risk"],
        discrete_cost=metrics["discrete_cost"],
        continuous_length_m=metrics["continuous_length_m"],
        continuous_risk=metrics["continuous_risk"],
        resampled_length_m=metrics["resampled_length_m"],
        resampled_risk=metrics["resampled_risk"],
        endpoint_error_m=metrics["endpoint_error_m"],
        chord_deviation_m=metrics["chord_deviation_m"],
        runtime_s=runtime,
        expanded=expanded,
        waypoint_sha256=waypoint_sha,
    )
    write_patch_archive(destination, **arrays)
    summary = _summary_from_archive(destination, "wrote", time.perf_counter() - started)
    summary["sampling_failures"] = list(sampled.failures)
    return summary


def generate_patch_job(job: tuple[Any, ...]) -> dict[str, Any]:
    record, config, fingerprint, output_dir, schema = job
    try:
        return generate_patch(record, config, fingerprint, Path(output_dir), schema)
    except Exception as exc:
        raise RuntimeError(f"{record.get('patch_id')} failed during expert generation") from exc


def _summary_from_archive(path: Path, status: str, seconds: float) -> dict[str, Any]:
    metadata = read_metadata(path)
    with np.load(path, allow_pickle=False) as archive:
        success = np.array(archive["planning_success"], copy=True)
        represented = np.array(archive["representation_valid"], copy=True)
    return {
        "patch_id": metadata["patch_id"],
        "status": status,
        "n_pairs": int(success.shape[0]),
        "planning_success": int(success.sum()),
        "representation_valid": int(represented.sum()),
        "queries": int(success.size),
        "seconds": float(seconds),
        "sampling_failures": list(metadata.get("sampling_failures", [])),
    }


def _relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _monotone(values: list[float], *, increasing: bool, atol: float) -> tuple[bool, float]:
    finite = [float(value) for value in values]
    if any(not math.isfinite(value) for value in finite):
        return False, math.nan
    violation = 0.0
    for earlier, later in zip(finite, finite[1:]):
        delta = earlier - later if increasing else later - earlier
        violation = max(violation, delta)
    return violation <= atol, violation


def preference_groups(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Raw and resampled preference checks. Resampling error is not an A* failure."""
    atol = float(config["monotonicity_atol"])
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["patch_id"], row["pair_id"])].append(row)
    raw_risk_ok = 0
    raw_length_ok = 0
    sampled_risk_ok = 0
    sampled_length_ok = 0
    resampled_length_gaps = []
    resampled_risk_gaps = []
    complete_plan = 0
    complete_representation = 0
    unique_raw = []
    unique_resampled = []
    adjacent_raw = []
    adjacent_resampled = []
    risk_reduction = []
    length_increase = []
    sensitive = 0
    insensitive = 0
    by_category: dict[str, list[float]] = defaultdict(list)
    by_class: dict[str, list[float]] = defaultdict(list)
    for members in groups.values():
        ordered = sorted(members, key=lambda item: int(item["beta_index"]))
        if len(ordered) != 7:
            continue
        planned = [item for item in ordered if int(item["planning_success"]) and int(item["path_valid"])]
        if len(planned) == 7:
            complete_plan += 1
            risk_ok, _risk_gap = _monotone(
                [float(item["discrete_risk"]) for item in planned], increasing=False, atol=atol
            )
            length_ok, _length_gap = _monotone(
                [float(item["discrete_length_m"]) for item in planned], increasing=True, atol=atol
            )
            raw_risk_ok += int(risk_ok)
            raw_length_ok += int(length_ok)
            tokens = [item["path_sha256"] for item in planned]
            unique_raw.append(len(set(tokens)))
            adjacent = [int(left == right) for left, right in zip(tokens, tokens[1:])]
            if adjacent:
                adjacent_raw.append(float(np.mean(adjacent)))
            base_risk = float(planned[0]["discrete_risk"])
            last_risk = float(planned[-1]["discrete_risk"])
            base_length = float(planned[0]["discrete_length_m"])
            last_length = float(planned[-1]["discrete_length_m"])
            reduction = (base_risk - last_risk) / base_risk if base_risk > atol else math.nan
            growth = (last_length - base_length) / base_length if base_length > 0.0 else math.nan
            risk_reduction.append(reduction)
            length_increase.append(growth)
            by_category[planned[0]["distance_category"]].append(reduction)
            by_class[planned[0]["difficulty_class"]].append(reduction)
            material = (
                (math.isfinite(growth) and growth >= float(config["material_relative_change"]) and (last_length - base_length) >= float(config["material_length_floor_m"]))
                or (math.isfinite(reduction) and reduction >= float(config["material_relative_change"]) and (base_risk - last_risk) >= float(config["material_risk_floor"]))
            )
            if len(set(tokens)) == 1:
                insensitive += 1
            if material:
                sensitive += 1
        represented = [item for item in ordered if int(item["representation_valid"])]
        if len(represented) == 7:
            complete_representation += 1
            risk_ok, risk_gap = _monotone([float(item["resampled_risk"]) for item in represented], increasing=False, atol=atol)
            length_ok, length_gap = _monotone(
                [float(item["resampled_length_m"]) for item in represented], increasing=True, atol=atol
            )
            sampled_risk_ok += int(risk_ok)
            sampled_length_ok += int(length_ok)
            resampled_risk_gaps.append(risk_gap)
            resampled_length_gaps.append(length_gap)
            tokens = [item["waypoint_sha256"] for item in represented]
            unique_resampled.append(len(set(tokens)))
            adjacent = [int(left == right) for left, right in zip(tokens, tokens[1:])]
            if adjacent:
                adjacent_resampled.append(float(np.mean(adjacent)))
    def _rate(count: int, total: int) -> Optional[float]:
        return None if total == 0 else count / total
    return {
        "groups": len(groups),
        "planning_complete_groups": complete_plan,
        "representation_complete_groups": complete_representation,
        "raw_risk_nonincreasing_rate": _rate(raw_risk_ok, complete_plan),
        "raw_length_nondecreasing_rate": _rate(raw_length_ok, complete_plan),
        "resampled_risk_nonincreasing_rate": _rate(sampled_risk_ok, complete_representation),
        "resampled_length_nondecreasing_rate": _rate(sampled_length_ok, complete_representation),
        "resampled_risk_violation": percentile_summary(resampled_risk_gaps),
        "resampled_length_violation_m": percentile_summary(resampled_length_gaps),
        "resampled_risk_within_material_floor": _rate(
            sum(gap <= float(config["material_risk_floor"]) for gap in resampled_risk_gaps),
            len(resampled_risk_gaps),
        ),
        "resampled_length_within_material_floor": _rate(
            sum(gap <= float(config["material_length_floor_m"]) for gap in resampled_length_gaps),
            len(resampled_length_gaps),
        ),
        "unique_raw_paths": percentile_summary([float(value) for value in unique_raw]),
        "unique_resampled_paths": percentile_summary([float(value) for value in unique_resampled]),
        "adjacent_raw_repetition_mean": None if not adjacent_raw else float(np.mean(adjacent_raw)),
        "adjacent_resampled_repetition_mean": None if not adjacent_resampled else float(np.mean(adjacent_resampled)),
        "relative_risk_reduction": percentile_summary(risk_reduction),
        "relative_length_increase": percentile_summary(length_increase),
        "preference_sensitive_groups": sensitive,
        "preference_insensitive_groups": insensitive,
        "median_risk_reduction_by_distance": {name: _median(values) for name, values in by_category.items()},
        "median_risk_reduction_by_class": {name: _median(values) for name, values in by_class.items()},
    }


def _median(values: list[float]) -> Optional[float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return None
    return float(np.median(finite))


def _pilot_records(pilot_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(pilot_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
            records.append(
                {
                    "path": path,
                    "metadata": metadata,
                    "path_rc": np.array(archive["path_rc"], copy=True),
                    "offsets": np.array(archive["offsets"], copy=True),
                    "success": np.array(archive["success"], copy=True),
                    "betas": np.array(archive["betas"], copy=True),
                }
            )
    return records


def stage_representation(config: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Compare 64, 128, and 256 waypoints on the stored pilot paths. Does not replan."""
    schema = manifest["array_schema"]
    index = {record["patch_id"]: record for record in load_index(Path(config["dataset_dir"]))}
    pilot = _pilot_records(Path(config["outputs"]["pilot_dir"]))
    counts = [int(value) for value in config["waypoint_counts_compared"]]
    patches: dict[str, Any] = {}
    sample_ids = []
    metric_names = [
        "endpoint_error_m",
        "chord_deviation_m",
        "relative_length",
        "absolute_relative_length",
        "relative_risk",
        "absolute_relative_risk",
        "scheme_length_m",
        "scheme_risk",
        "collision",
        "out_of_bounds",
        "representation_valid",
    ]
    store = {count: {name: [] for name in metric_names} for count in counts}
    pair_curves: dict[int, list[dict[str, float]]] = {count: [] for count in counts}
    atol = float(config["monotonicity_atol"])
    for entry in pilot:
        metadata = entry["metadata"]
        patch_id = metadata["patch_id"]
        if index[patch_id]["split"] != "train":
            raise RuntimeError(f"pilot patch {patch_id} is not in the training split")
        if patch_id not in patches:
            patches[patch_id] = load_catalog_patch(Path(config["dataset_dir"]), index[patch_id], schema)
        patch = patches[patch_id]
        height, width = patch.traversable.shape
        pair_curve = {count: [] for count in counts}
        for beta_index, beta in enumerate(entry["betas"]):
            sample_ids.append(
                {"patch_id": patch_id, "pair_id": metadata["pair_id"], "beta_index": int(beta_index), "beta": float(beta)}
            )
            if not bool(entry["success"][beta_index]):
                for count in counts:
                    for name in metric_names:
                        store[count][name].append(math.nan)
                    pair_curve[count].append({"beta": float(beta), "length": math.nan, "risk": math.nan, "valid": 0})
                continue
            raw = reconstruct_raw_path(entry["path_rc"], entry["offsets"], beta_index).astype(np.float64)
            reported = metadata["metrics"][beta_index]
            for count in counts:
                encoded = encode_path(
                    raw,
                    patch.traversable,
                    patch.risk,
                    patch.spacing_x_m,
                    patch.spacing_y_m,
                    height,
                    width,
                    (int(metadata["start_row"]), int(metadata["start_col"])),
                    (int(metadata["goal_row"]), int(metadata["goal_col"])),
                    count,
                    float(config["endpoint_tolerance_m"]),
                )
                raw_metrics = encoded["raw_assessed"]
                sampled = encoded["assessed"]
                length_change = relative_change(float(sampled["length_m"]), float(raw_metrics["length_m"]))
                risk_change = relative_change(float(sampled["accumulated_risk"]), float(raw_metrics["accumulated_risk"]))
                reasons = list(sampled["reasons"])
                store[count]["endpoint_error_m"].append(float(encoded["endpoint_error"]))
                store[count]["chord_deviation_m"].append(float(encoded["chord"]))
                store[count]["relative_length"].append(length_change)
                store[count]["absolute_relative_length"].append(abs(length_change) if math.isfinite(length_change) else math.nan)
                store[count]["relative_risk"].append(risk_change)
                store[count]["absolute_relative_risk"].append(abs(risk_change) if math.isfinite(risk_change) else math.nan)
                store[count]["scheme_length_m"].append(abs(float(raw_metrics["length_m"]) - float(reported["path_length_m"])))
                store[count]["scheme_risk"].append(abs(float(raw_metrics["accumulated_risk"]) - float(reported["accumulated_risk"])))
                store[count]["collision"].append(1.0 if "collision" in reasons else 0.0)
                store[count]["out_of_bounds"].append(1.0 if "out_of_bounds" in reasons else 0.0)
                store[count]["representation_valid"].append(1.0 if encoded["valid"] else 0.0)
                pair_curve[count].append(
                    {
                        "beta": float(beta),
                        "length": float(sampled["length_m"]),
                        "risk": float(sampled["accumulated_risk"]),
                        "valid": int(encoded["valid"]),
                        "discrete_length": float(reported["path_length_m"]),
                        "discrete_risk": float(reported["accumulated_risk"]),
                    }
                )
        for count in counts:
            pair_curves[count].append(pair_curve[count])
    summaries = {}
    for count in counts:
        valid = store[count]["representation_valid"]
        n = len(valid)
        collision_rate = float(np.mean(store[count]["collision"])) if n else math.nan
        summaries[count] = {
            "n": n,
            "collision_free_rate": 1.0 - collision_rate,
            "out_of_bounds_rate": float(np.mean(store[count]["out_of_bounds"])) if n else math.nan,
            "representation_valid_rate": float(np.mean(valid)) if n else math.nan,
            "endpoint_error_m": percentile_summary(store[count]["endpoint_error_m"]),
            "chord_deviation_m": percentile_summary(store[count]["chord_deviation_m"]),
            "relative_length": percentile_summary(store[count]["relative_length"]),
            "absolute_relative_length": percentile_summary(store[count]["absolute_relative_length"]),
            "relative_risk": percentile_summary(store[count]["relative_risk"]),
            "absolute_relative_risk": percentile_summary(store[count]["absolute_relative_risk"]),
            "scheme_length_m": percentile_summary(store[count]["scheme_length_m"]),
            "scheme_risk": percentile_summary(store[count]["scheme_risk"]),
        }
        raw_risk_ok = 0
        raw_length_ok = 0
        sampled_risk_ok = 0
        sampled_length_ok = 0
        length_gaps = []
        risk_gaps = []
        evaluated = 0
        for curve in pair_curves[count]:
            if len(curve) != 7 or any(not item["valid"] for item in curve):
                continue
            evaluated += 1
            raw_risk_ok += int(_monotone([item["discrete_risk"] for item in curve], increasing=False, atol=atol)[0])
            raw_length_ok += int(_monotone([item["discrete_length"] for item in curve], increasing=True, atol=atol)[0])
            risk_ok, risk_gap = _monotone([item["risk"] for item in curve], increasing=False, atol=atol)
            length_ok, length_gap = _monotone([item["length"] for item in curve], increasing=True, atol=atol)
            sampled_risk_ok += int(risk_ok)
            sampled_length_ok += int(length_ok)
            risk_gaps.append(risk_gap)
            length_gaps.append(length_gap)
        summaries[count]["pairs_evaluated"] = evaluated
        summaries[count]["resampled_length_violation_m"] = percentile_summary(length_gaps)
        summaries[count]["resampled_risk_violation"] = percentile_summary(risk_gaps)
        summaries[count]["resampled_length_within_material_floor"] = (
            None if not length_gaps else float(np.mean(np.asarray(length_gaps) <= float(config["material_length_floor_m"])))
        )
        summaries[count]["resampled_risk_within_material_floor"] = (
            None if not risk_gaps else float(np.mean(np.asarray(risk_gaps) <= float(config["material_risk_floor"])))
        )
        summaries[count]["raw_risk_nonincreasing_rate"] = None if evaluated == 0 else raw_risk_ok / evaluated
        summaries[count]["raw_length_nondecreasing_rate"] = None if evaluated == 0 else raw_length_ok / evaluated
        summaries[count]["resampled_risk_nonincreasing_rate"] = None if evaluated == 0 else sampled_risk_ok / evaluated
        summaries[count]["resampled_length_nondecreasing_rate"] = None if evaluated == 0 else sampled_length_ok / evaluated
    recommendation = recommend_waypoint_count(summaries)
    chosen = int(recommendation["waypoint_count"])
    chords = np.asarray(store[chosen]["chord_deviation_m"], dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(chords))
    order = finite[np.argsort(chords[finite])]
    examples = {
        "typical_index": int(order[len(order) // 2]),
        "worst_index": int(order[-1]),
        "collision_index": _first_flag(store[chosen]["collision"]),
    }
    destination = Path(config["outputs"]["representation_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset_fingerprint": manifest["dataset_fingerprint"],
        "pilot_paths": len(sample_ids),
        "waypoint_counts": counts,
        "summaries": {str(count): summaries[count] for count in counts},
        "recommendation": recommendation,
        "examples": examples,
        "sample_ids": sample_ids,
        "notes": [
            "Raw A* paths were loaded from the pilot archives and were not replanned.",
            "Relative length and risk compare the resampled polyline with the raw polyline under the same continuous integrator.",
            "scheme_length_m and scheme_risk compare that continuous integrator with the discrete A* edge accumulation.",
            "A resampled curve is not claimed to be a discrete A* optimum.",
            "Uniform arc length is not uniform physical time.",
            "Resampled monotonicity at 1e-6 is the A* numeric tolerance. "
            "Backward steps within 0.05 m or 0.05 metre-risk are the material floors from the planner config, "
            "and they are resampling error rather than search failures.",
        ],
    }
    (destination / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    arrays = {"sample_patch_index": np.arange(len(sample_ids), dtype=np.int32)}
    for count in counts:
        for name, values in store[count].items():
            arrays[f"n{count}_{name}"] = np.asarray(values, dtype=np.float64)
    np.savez_compressed(destination / "samples.npz", **arrays)
    text = _representation_text(report)
    report_dir = Path(config["outputs"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "representation_report.txt").write_text(text, encoding="utf-8")
    (destination / "report.txt").write_text(text, encoding="utf-8")
    save_representation_figures(config, manifest, report, store, sample_ids, pair_curves)
    return report


def _first_flag(values: list[float]) -> Optional[int]:
    for index, value in enumerate(values):
        if value == 1.0:
            return index
    return None


def _representation_text(report: dict[str, Any]) -> str:
    lines = [
        "Expert trajectory representation comparison",
        f"Pilot paths: {report['pilot_paths']}",
        f"Recommended waypoints: {report['recommendation']['waypoint_count']}",
        report["recommendation"]["reason"],
        "",
    ]
    for count in report["waypoint_counts"]:
        stats = report["summaries"][str(count)]
        lines.append(f"Waypoints {count}")
        lines.append(f"  collision-free rate: {stats['collision_free_rate']:.6f}")
        lines.append(f"  out-of-bounds rate: {stats['out_of_bounds_rate']:.6f}")
        lines.append(f"  representation-valid rate: {stats['representation_valid_rate']:.6f}")
        for name in ("endpoint_error_m", "chord_deviation_m", "absolute_relative_length", "absolute_relative_risk", "scheme_length_m", "scheme_risk"):
            summary = stats[name]
            lines.append(
                f"  {name}: median {summary['median']:.6g}, p95 {summary['p95']:.6g}, "
                f"p99 {summary['p99']:.6g}, max {summary['max']:.6g}"
            )
        lines.append(
            f"  raw monotone risk/length: {stats['raw_risk_nonincreasing_rate']} / {stats['raw_length_nondecreasing_rate']}"
        )
        lines.append(
            "  resampled monotone risk/length at 1e-6: "
            f"{stats['resampled_risk_nonincreasing_rate']} / {stats['resampled_length_nondecreasing_rate']}"
        )
        length_gap = stats["resampled_length_violation_m"]
        risk_gap = stats["resampled_risk_violation"]
        lines.append(
            "  resampled length backward step (m): "
            f"median {length_gap['median']:.6g}, p95 {length_gap['p95']:.6g}, max {length_gap['max']:.6g}; "
            f"within 0.05 m: {stats['resampled_length_within_material_floor']}"
        )
        lines.append(
            "  resampled risk backward step: "
            f"median {risk_gap['median']:.6g}, p95 {risk_gap['p95']:.6g}, max {risk_gap['max']:.6g}; "
            f"within 0.05: {stats['resampled_risk_within_material_floor']}"
        )
        lines.append("")
    lines.extend(report["notes"])
    return "\n".join(lines) + "\n"


def run_generation(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    output_dir: Path,
    *,
    allow_versioned: bool,
    workers: int,
) -> dict[str, Any]:
    output_directory_is_safe(output_dir, Path(config["dataset_dir"]), allow_versioned=allow_versioned)
    waypoint_count = int(config["waypoint_count"])
    fingerprint = config_fingerprint(scientific_payload(config, waypoint_count))
    assert_compatible_directory(output_dir, fingerprint)
    manifest = load_manifest(Path(config["dataset_dir"]))
    schema = manifest["array_schema"]
    jobs = [
        (record, config, fingerprint, str(output_dir), schema)
        for record in records
    ]
    started = time.perf_counter()
    results = []
    print(f"expert generation: {len(jobs)} patches, {workers} workers, {waypoint_count} waypoints", flush=True)
    if workers <= 1:
        for index, job in enumerate(jobs, start=1):
            results.append(generate_patch_job(job))
            _log_progress(index, len(jobs), started, results)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(generate_patch_job, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                _log_progress(index, len(jobs), started, results)
    results.sort(key=lambda item: item["patch_id"])
    rows = []
    errors = []
    for record in records:
        path = output_dir / record["split"] / f"{record['patch_id']}.npz"
        errors.extend(f"{path.name}: {error}" for error in validate_archive(
            path,
            expected_split=record["split"],
            dataset_fingerprint=config["expected_dataset_fingerprint"],
            config_fingerprint=fingerprint,
        ))
        for row in index_records_from_archive(path, record["split"]):
            row["archive"] = _relative(path)
            rows.append(row)
    if errors:
        raise RuntimeError("archive validation failed: " + ", ".join(errors[:20]))
    write_index(output_dir / "index.jsonl", rows)
    preference = preference_groups(rows, config)
    geometric = geometric_repetition(output_dir, records, float(config["geometric_similarity_m"]))
    elapsed = time.perf_counter() - started
    storage = sum(path.stat().st_size for path in output_dir.glob("*/*.npz"))
    summary = {
        "config_fingerprint": fingerprint,
        "waypoint_count": waypoint_count,
        "patches": len(records),
        "queries": sum(item["queries"] for item in results),
        "planning_success": sum(item["planning_success"] for item in results),
        "representation_valid": sum(item["representation_valid"] for item in results),
        "pairs": sum(item["n_pairs"] for item in results),
        "sampling_failures": [failure for item in results for failure in item.get("sampling_failures", [])],
        "wrote": sum(item["status"] == "wrote" for item in results),
        "skipped": sum(item["status"] == "skipped" for item in results),
        "elapsed_s": elapsed,
        "storage_bytes": storage,
        "index": summarize_index(rows),
        "preference": preference,
        "geometric_similarity": geometric,
        "workers": workers,
    }
    return summary


def _log_progress(done: int, total: int, started: float, results: list[dict[str, Any]]) -> None:
    elapsed = time.perf_counter() - started
    remaining = (total - done) * elapsed / done
    queries = sum(item["queries"] for item in results)
    print(
        f"  {done}/{total} patches, {queries} queries, elapsed {elapsed:.1f}s, remaining about {remaining:.1f}s",
        flush=True,
    )


def geometric_repetition(output_dir: Path, records: list[dict[str, Any]], threshold_m: float) -> dict[str, Any]:
    """Separate exact hash matches from curves that stay within the similarity threshold."""
    exact = 0
    similar = 0
    adjacent = 0
    for record in records:
        path = output_dir / record["split"] / f"{record['patch_id']}.npz"
        metadata = read_metadata(path)
        spacing_x = float(metadata["spacing_x_m"])
        spacing_y = float(metadata["spacing_y_m"])
        height = int(metadata["height"])
        width = int(metadata["width"])
        with np.load(path, allow_pickle=False) as archive:
            n_pairs, n_beta = archive["representation_valid"].shape
            for pair_index in range(n_pairs):
                curves = []
                for beta_index in range(n_beta):
                    if not int(archive["representation_valid"][pair_index, beta_index]):
                        curves.append(None)
                        continue
                    rows, cols = denormalize_xy(archive["waypoints_normalized"][pair_index, beta_index], height, width)
                    curves.append(np.column_stack([rows, cols]))
                for left, right in zip(curves, curves[1:]):
                    if left is None or right is None:
                        continue
                    adjacent += 1
                    if np.array_equal(left, right):
                        exact += 1
                        similar += 1
                        continue
                    delta_row = (left[:, 0] - right[:, 0]) * spacing_y
                    delta_col = (left[:, 1] - right[:, 1]) * spacing_x
                    if float(np.max(np.hypot(delta_row, delta_col))) < threshold_m:
                        similar += 1
    return {
        "threshold_m": threshold_m,
        "adjacent_pairs": adjacent,
        "exact_equal": exact,
        "within_threshold": similar,
        "exact_rate": None if adjacent == 0 else exact / adjacent,
        "similar_rate": None if adjacent == 0 else similar / adjacent,
    }


def stage_intermediate(config: dict[str, Any], manifest: dict[str, Any], workers: int) -> dict[str, Any]:
    config = dict(config)
    config["waypoint_count"] = resolve_waypoint_count(config)
    records = select_training_patches(
        load_index(Path(config["dataset_dir"])),
        config["stage_b_counts"],
        int(config["seed"]),
        float(config["risk_contrast_low_below"]),
        float(config["risk_contrast_high_above"]),
    )
    if any(record["split"] != "train" for record in records):
        raise RuntimeError("Stage B selected a patch outside the training split")
    output_dir = Path(config["outputs"]["stage_b_dir"])
    summary = run_generation(config, records, output_dir, allow_versioned=False, workers=workers)
    summary["selected_patch_ids"] = [record["patch_id"] for record in records]
    _separate_resume_timing(summary, output_dir / "dataset_manifest.json")
    summary["full_dataset_estimate"] = _full_estimate(summary, manifest)
    destination = Path(config["outputs"]["reports_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_manifest.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    (destination / "stage_b_summary.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    (destination / "stage_b_report.txt").write_text(_stage_b_text(summary), encoding="utf-8")
    save_dataset_figures(config, output_dir)
    return summary


def stage_full(config: dict[str, Any], manifest: dict[str, Any], workers: int, approved: bool) -> dict[str, Any]:
    if not approved:
        raise SystemExit(
            "Stage C is implemented and was not started. "
            "Review Stage A and Stage B, then pass --approve-full-dataset to write data/trajectories/v1."
        )
    config = dict(config)
    config["waypoint_count"] = resolve_waypoint_count(config)
    records = sorted(load_index(Path(config["dataset_dir"])), key=lambda item: (item["split"], item["patch_id"]))
    output_dir = Path(config["outputs"]["final_dir"])
    summary = run_generation(config, records, output_dir, allow_versioned=True, workers=workers)
    (output_dir / "dataset_manifest.json").write_text(json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
    return summary


def _separate_resume_timing(summary: dict[str, Any], manifest_path: Path) -> None:
    """Keep the planning benchmark when a later invocation only skips finished archives."""
    current = {
        "wrote": int(summary["wrote"]),
        "skipped": int(summary["skipped"]),
        "elapsed_s": float(summary["elapsed_s"]),
        "storage_bytes": int(summary["storage_bytes"]),
    }
    previous = {}
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8")).get("generation") or {}
    if current["wrote"] > 0 or not previous:
        summary["generation"] = current
        summary["resume_check"] = None
        return
    summary["generation"] = previous
    summary["resume_check"] = {"skipped": current["skipped"], "elapsed_s": current["elapsed_s"]}
    summary["elapsed_s"] = float(previous["elapsed_s"])
    summary["wrote"] = int(previous["wrote"])
    summary["skipped"] = int(previous.get("skipped", 0))


def _full_estimate(summary: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    patches = max(int(summary["patches"]), 1)
    accepted = int(manifest["counts"]["accepted"])
    elapsed = float(summary.get("generation", {}).get("elapsed_s", summary["elapsed_s"]))
    seconds_per_patch = elapsed / patches
    bytes_per_patch = float(summary["storage_bytes"]) / patches
    return {
        "patches": accepted,
        "queries_if_20_pairs": accepted * 20 * 7,
        "estimated_seconds_at_stage_b_rate": seconds_per_patch * accepted,
        "estimated_storage_bytes_at_stage_b_rate": bytes_per_patch * accepted,
        "basis": "Stage B wall time and compressed archive size, scaled by patch count. Test terrain may differ.",
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.floating, np.integer)):
        number = value.item()
        if isinstance(number, float) and not math.isfinite(number):
            return None
        return number
    return value


def _stage_b_text(summary: dict[str, Any]) -> str:
    preference = summary["preference"]
    estimate = summary["full_dataset_estimate"]
    lines = [
        "Stage B expert trajectory staging set",
        f"Patches: {summary['patches']}",
        f"Pairs: {summary['pairs']}",
        f"Queries: {summary['queries']}",
        f"Planning successes: {summary['planning_success']}",
        f"Representation-valid trajectories: {summary['representation_valid']}",
        f"Complete seven-preference planning groups: {preference['planning_complete_groups']}",
        f"Complete seven-preference representation groups: {preference['representation_complete_groups']}",
        f"Raw risk non-increasing / length non-decreasing: {preference['raw_risk_nonincreasing_rate']} / {preference['raw_length_nondecreasing_rate']}",
        f"Resampled risk/length monotone at 1e-6: {preference['resampled_risk_nonincreasing_rate']} / {preference['resampled_length_nondecreasing_rate']}",
        f"Resampled risk/length within material floors: {preference['resampled_risk_within_material_floor']} / {preference['resampled_length_within_material_floor']}",
        f"Preference-sensitive groups: {preference['preference_sensitive_groups']}",
        f"Preference-insensitive groups: {preference['preference_insensitive_groups']}",
        f"Median unique raw paths: {preference['unique_raw_paths']['median']}",
        f"Median relative risk reduction: {preference['relative_risk_reduction']['median']}",
        f"Median relative length increase: {preference['relative_length_increase']['median']}",
        f"Adjacent raw path repetition: {preference['adjacent_raw_repetition_mean']}",
        f"Adjacent resampled curves within 0.5 m: {summary['geometric_similarity']['similar_rate']}",
        f"Generation wall time: {summary['generation']['elapsed_s']:.1f} s",
        f"Resume check: {summary.get('resume_check')}",
        f"Storage: {summary['storage_bytes']} bytes",
        f"Estimated full-dataset time: {estimate['estimated_seconds_at_stage_b_rate']:.0f} s",
        f"Estimated full-dataset storage: {estimate['estimated_storage_bytes_at_stage_b_rate']:.0f} bytes",
        f"Sampling failures: {len(summary['sampling_failures'])}",
        f"Config fingerprint: {summary['config_fingerprint']}",
    ]
    return "\n".join(lines) + "\n"


def _prepare_matplotlib():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _risk_axes(ax, patch, raw: np.ndarray, curves: list[tuple[np.ndarray, str, str]]) -> None:
    risk = patch.risk
    height, width = risk.shape
    transform = patch.transform
    _a, _b, east, _d, north_step, north = (float(value) for value in transform)
    left = east
    right = east + float(transform[0]) * width
    top = north
    bottom = north + north_step * height
    image = ax.imshow(np.ma.masked_invalid(risk), origin="upper", extent=[left, right, bottom, top], cmap="magma", vmin=0, vmax=1)
    points = []
    for curve, color, label in curves:
        easting, northing = pixel_center_coordinates(curve[:, 0], curve[:, 1], transform)
        ax.plot(easting, northing, color=color, linewidth=1.4, label=label)
        points.append(np.column_stack([easting, northing]))
    if points:
        stacked = np.concatenate(points, axis=0)
        pad = 40.0
        xmin = max(left, float(np.min(stacked[:, 0])) - pad)
        xmax = min(right, float(np.max(stacked[:, 0])) + pad)
        ymin = max(min(bottom, top), float(np.min(stacked[:, 1])) - pad)
        ymax = min(max(bottom, top), float(np.max(stacked[:, 1])) + pad)
        ax.set_xlim(xmin, xmax)
        if ax.get_ylim()[0] > ax.get_ylim()[1]:
            ax.set_ylim(ymax, ymin)
        else:
            ax.set_ylim(ymin, ymax)
    ax.ticklabel_format(axis="both", useOffset=False, style="plain")
    ax.set_aspect("equal")
    ax.set_xlabel("easting (m)")
    ax.set_ylabel("northing (m)")
    return image


def save_representation_figures(
    config: dict[str, Any],
    manifest: dict[str, Any],
    report: dict[str, Any],
    store: dict[int, dict[str, list[float]]],
    sample_ids: list[dict[str, Any]],
    pair_curves: dict[int, list[list[dict[str, float]]]],
) -> None:
    plt = _prepare_matplotlib()
    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    counts = [int(value) for value in report["waypoint_counts"]]
    chosen = int(report["recommendation"]["waypoint_count"])
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, name, title in zip(
        axes,
        ("chord_deviation_m", "absolute_relative_length", "absolute_relative_risk"),
        ("Chord deviation (m)", "Absolute relative length", "Absolute relative risk"),
    ):
        for count in counts:
            values = np.asarray(store[count][name], dtype=np.float64)
            values = values[np.isfinite(values)]
            ax.hist(values, bins=40, histtype="step", linewidth=1.4, label=str(count))
        ax.set_title(title)
        ax.set_xlabel(title)
        ax.set_ylabel("paths")
    axes[0].legend(title="waypoints")
    figure.tight_layout()
    figure.savefig(figure_dir / "representation_error_histograms.png", dpi=140)
    plt.close(figure)

    schema = manifest["array_schema"]
    index = {record["patch_id"]: record for record in load_index(Path(config["dataset_dir"]))}
    examples = report["examples"]
    _draw_example(plt, config, schema, index, sample_ids, examples["typical_index"], counts, figure_dir / "typical_resampling.png", "Typical chord error")
    _draw_example(plt, config, schema, index, sample_ids, examples["worst_index"], counts, figure_dir / "worst_resampling.png", "Largest chord error")
    if examples["collision_index"] is not None:
        _draw_example(
            plt, config, schema, index, sample_ids, examples["collision_index"], counts,
            figure_dir / "collision_resampling.png", "Continuous collision",
        )
    _draw_spacing(plt, config, schema, index, sample_ids, examples["typical_index"], counts, figure_dir / "waypoint_spacing.png")
    _draw_deviation_profiles(
        plt, config, schema, index, sample_ids, examples["worst_index"], counts, figure_dir / "deviation_profile_worst.png"
    )
    _draw_preference_curves(plt, store, sample_ids, chosen, figure_dir / "resampling_error_vs_beta.png")
    _draw_preference_response(plt, pair_curves, chosen, figure_dir / "preference_response_resampling.png")


def _load_example(config, schema, index, sample_ids, sample_index, count):
    sample = sample_ids[sample_index]
    pilot_path = Path(config["outputs"]["pilot_dir"]) / f"{sample['patch_id']}_{sample['pair_id']}.npz"
    with np.load(pilot_path, allow_pickle=False) as archive:
        metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
        raw = reconstruct_raw_path(archive["path_rc"], archive["offsets"], int(sample["beta_index"])).astype(np.float64)
    patch = load_catalog_patch(Path(config["dataset_dir"]), index[sample["patch_id"]], schema)
    encoded = encode_path(
        raw, patch.traversable, patch.risk, patch.spacing_x_m, patch.spacing_y_m,
        patch.traversable.shape[0], patch.traversable.shape[1],
        (int(metadata["start_row"]), int(metadata["start_col"])),
        (int(metadata["goal_row"]), int(metadata["goal_col"])),
        count, float(config["endpoint_tolerance_m"]),
    )
    rows, cols = denormalize_xy(encoded["waypoints"], patch.traversable.shape[0], patch.traversable.shape[1])
    return patch, raw, np.column_stack([rows, cols]), sample, encoded


def _draw_example(plt, config, schema, index, sample_ids, sample_index, counts, path, title) -> None:
    if sample_index is None:
        return
    chosen = counts[-1]
    # Draw the recommended count when it is one of the compared values; otherwise the middle count.
    preferred = 128 if 128 in counts else counts[len(counts) // 2]
    patch, raw, curve, sample, encoded = _load_example(config, schema, index, sample_ids, sample_index, preferred)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    image = _risk_axes(axes[0], patch, raw, [(raw, "#f2cc8f", "raw A*"), (curve, "#e07a5f", f"{preferred} waypoints")])
    axes[0].set_title(f"{title}\n{sample['patch_id']} {sample['pair_id']} beta {sample['beta']}")
    axes[0].legend(loc="upper right", fontsize=8)
    figure.colorbar(image, ax=axes[0], fraction=0.046, label="risk")
    overlays = []
    for count, color in zip(counts, ("#3d405b", "#e07a5f", "#81b29a")):
        _patch, _raw, resampled, _sample, _encoded = _load_example(config, schema, index, sample_ids, sample_index, count)
        overlays.append((resampled, color, str(count)))
    image = _risk_axes(axes[1], patch, raw, [(raw, "#f2cc8f", "raw")] + overlays)
    axes[1].set_title("64 / 128 / 256")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.colorbar(image, ax=axes[1], fraction=0.046, label="risk")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    del chosen, encoded


def _draw_spacing(plt, config, schema, index, sample_ids, sample_index, counts, path) -> None:
    figure, axes = plt.subplots(1, len(counts), figsize=(4 * len(counts), 3.6), sharey=True)
    for ax, count in zip(axes, counts):
        patch, raw, curve, sample, _encoded = _load_example(config, schema, index, sample_ids, sample_index, count)
        raw_delta = np.diff(raw, axis=0)
        raw_spacing = np.hypot(raw_delta[:, 0] * patch.spacing_y_m, raw_delta[:, 1] * patch.spacing_x_m)
        sampled_delta = np.diff(curve, axis=0)
        sampled_spacing = np.hypot(sampled_delta[:, 0] * patch.spacing_y_m, sampled_delta[:, 1] * patch.spacing_x_m)
        ax.hist(raw_spacing, bins=20, color="#3d405b", alpha=0.85, label="raw grid steps")
        ax.axvline(float(np.median(sampled_spacing)), color="#e07a5f", linewidth=1.8, label="uniform arc-length step")
        ax.set_title(f"{count} waypoints")
        ax.set_xlabel("segment length (m)")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("segments")
    figure.suptitle(f"Grid steps and uniform arc-length spacing, {sample['patch_id']} {sample['pair_id']}")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
    _draw_deviation_profiles(plt, config, schema, index, sample_ids, sample_index, counts, path.with_name("deviation_profile_typical.png"))


def _profile(raw: np.ndarray, curve: np.ndarray, spacing_x: float, spacing_y: float) -> tuple[np.ndarray, np.ndarray]:
    cumulative = [0.0]
    for index in range(1, raw.shape[0]):
        step = math.hypot((raw[index, 0] - raw[index - 1, 0]) * spacing_y, (raw[index, 1] - raw[index - 1, 1]) * spacing_x)
        cumulative.append(cumulative[-1] + step)
    deviation = [
        point_to_polyline_distance(float(point[0]), float(point[1]), curve, spacing_x, spacing_y)
        for point in raw
    ]
    return np.asarray(cumulative), np.asarray(deviation)


def _draw_deviation_profiles(plt, config, schema, index, sample_ids, sample_index, counts, path) -> None:
    figure, ax = plt.subplots(figsize=(6.4, 3.6))
    colors = {64: "#3d405b", 128: "#e07a5f", 256: "#81b29a"}
    for count in counts:
        patch, raw, curve, sample, _encoded = _load_example(config, schema, index, sample_ids, sample_index, count)
        distance, deviation = _profile(raw, curve, patch.spacing_x_m, patch.spacing_y_m)
        ax.plot(distance, deviation, color=colors.get(count, "#333333"), linewidth=1.4, label=str(count))
    ax.set_xlabel("distance along raw path (m)")
    ax.set_ylabel("distance to resampled curve (m)")
    ax.set_title(f"Point-to-curve deviation, {sample['patch_id']} {sample['pair_id']}")
    ax.legend(title="waypoints")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _draw_preference_response(plt, pair_curves, chosen: int, path: Path) -> None:
    curves = pair_curves[chosen]
    betas = [float(item["beta"]) for item in curves[0]]
    raw_risk = []
    sampled_risk = []
    raw_length = []
    sampled_length = []
    for curve in curves:
        base_risk = float(curve[0]["discrete_risk"])
        base_length = float(curve[0]["discrete_length"])
        sampled_base_risk = float(curve[0]["risk"])
        sampled_base_length = float(curve[0]["length"])
        if min(base_risk, base_length, sampled_base_risk, sampled_base_length) <= 1e-6:
            continue
        raw_risk.append([(base_risk - float(item["discrete_risk"])) / base_risk for item in curve])
        sampled_risk.append([(sampled_base_risk - float(item["risk"])) / sampled_base_risk for item in curve])
        raw_length.append([(float(item["discrete_length"]) - base_length) / base_length for item in curve])
        sampled_length.append([(float(item["length"]) - sampled_base_length) / sampled_base_length for item in curve])
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    panels = (
        (axes[0], raw_risk, sampled_risk, "Relative risk reduction from beta 0"),
        (axes[1], raw_length, sampled_length, "Relative length increase from beta 0"),
    )
    for ax, raw_rows, sampled_rows, title in panels:
        raw = np.asarray(raw_rows, dtype=np.float64)
        sampled = np.asarray(sampled_rows, dtype=np.float64)
        ax.plot(betas, np.median(raw, axis=0), color="#9b2226", linewidth=2.2, label="raw A*")
        ax.plot(betas, np.median(sampled, axis=0), color="#005f73", linewidth=2.2, label=f"{chosen} waypoints")
        ax.fill_between(betas, np.percentile(raw, 25, axis=0), np.percentile(raw, 75, axis=0), color="#9b2226", alpha=0.15)
        ax.set_title(title)
        ax.set_xlabel("beta")
        ax.legend()
    axes[0].set_ylabel("relative change")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _draw_preference_curves(plt, store, sample_ids, chosen, path) -> None:
    # Use the stored per-sample continuous changes at the chosen count, grouped by pair.
    # The curve itself is redrawn from the sample order: 7 betas per pair.
    risks = np.asarray(store[chosen]["relative_risk"], dtype=np.float64).reshape(-1, 7)
    lengths = np.asarray(store[chosen]["relative_length"], dtype=np.float64).reshape(-1, 7)
    betas = [float(sample["beta"]) for sample in sample_ids[:7]]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for row in risks:
        axes[0].plot(betas, row, color="#b0b0b0", linewidth=0.4, alpha=0.35)
    for row in lengths:
        axes[1].plot(betas, row, color="#b0b0b0", linewidth=0.4, alpha=0.35)
    axes[0].plot(betas, np.nanmedian(risks, axis=0), color="#9b2226", linewidth=2.2, label="median")
    axes[1].plot(betas, np.nanmedian(lengths, axis=0), color="#005f73", linewidth=2.2, label="median")
    axes[0].set_title("Resampled risk change vs raw")
    axes[1].set_title("Resampled length change vs raw")
    for ax in axes:
        ax.axhline(0.0, color="black", linewidth=0.6)
        ax.set_xlabel("beta")
        ax.legend()
    axes[0].set_ylabel("relative change")
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def save_dataset_figures(config: dict[str, Any], output_dir: Path) -> None:
    plt = _prepare_matplotlib()
    rows = [json.loads(line) for line in (output_dir / "index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    classes = ["low_contrast", "moderate_contrast", "high_contrast"]
    distances = ["short", "medium", "long"]
    counts = np.zeros((len(classes), len(distances)), dtype=int)
    for row in rows:
        if int(row["beta_index"]) != 0:
            continue
        counts[classes.index(row["difficulty_class"]), distances.index(row["distance_category"])] += 1
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    image = axes[0].imshow(counts, cmap="YlGnBu")
    axes[0].set_xticks(range(len(distances)), distances)
    axes[0].set_yticks(range(len(classes)), [name.replace("_", " ") for name in classes])
    axes[0].set_title("Start-goal pairs")
    for row_index in range(counts.shape[0]):
        for col_index in range(counts.shape[1]):
            axes[0].text(col_index, row_index, str(counts[row_index, col_index]), ha="center", va="center")
    figure.colorbar(image, ax=axes[0], fraction=0.046)
    lengths = [float(row["discrete_length_m"]) for row in rows if row["discrete_length_m"] is not None and int(row["planning_success"])]
    axes[1].hist(lengths, bins=40, color="#005f73")
    axes[1].set_xlabel("raw path length (m)")
    axes[1].set_ylabel("trajectories")
    axes[1].set_title("Trajectory length")
    figure.tight_layout()
    figure.savefig(figure_dir / "dataset_composition.png", dpi=140)
    plt.close(figure)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["patch_id"], row["pair_id"])].append(row)
    raw_risk = []
    sampled_risk = []
    betas = None
    for members in groups.values():
        ordered = sorted(members, key=lambda item: int(item["beta_index"]))
        if len(ordered) != 7 or any(not int(item["planning_success"]) for item in ordered):
            continue
        base = float(ordered[0]["discrete_risk"])
        if base <= float(config["monotonicity_atol"]):
            continue
        raw_risk.append([(base - float(item["discrete_risk"])) / base for item in ordered])
        if all(int(item["representation_valid"]) and item["resampled_risk"] is not None for item in ordered):
            sampled_base = float(ordered[0]["resampled_risk"])
            if sampled_base > float(config["monotonicity_atol"]):
                sampled_risk.append([(sampled_base - float(item["resampled_risk"])) / sampled_base for item in ordered])
        betas = [float(item["beta"]) for item in ordered]
    if betas and raw_risk:
        figure, ax = plt.subplots(figsize=(6.2, 3.8))
        raw = np.asarray(raw_risk, dtype=np.float64)
        ax.plot(betas, np.median(raw, axis=0), color="#9b2226", linewidth=2.2, label="raw A*")
        if sampled_risk:
            sampled = np.asarray(sampled_risk, dtype=np.float64)
            ax.plot(betas, np.median(sampled, axis=0), color="#005f73", linewidth=2.2, label="resampled")
        ax.set_xlabel("beta")
        ax.set_ylabel("relative risk reduction from beta 0")
        ax.set_title("Preference response")
        ax.legend()
        figure.tight_layout()
        figure.savefig(figure_dir / "preference_response_stage_b.png", dpi=140)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate preference-conditioned expert trajectories.")
    parser.add_argument("--config", type=Path, default=Path("configs/expert_dataset.yaml"))
    parser.add_argument("--stage", choices=("representation", "intermediate", "full"), required=True)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--approve-full-dataset", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if float(config["beta_reference"]) != BETA_REFERENCE:
        raise RuntimeError("beta_reference must stay 30 for the frozen preference grid")
    manifest = load_manifest(Path(config["dataset_dir"]))
    assert_frozen_dataset(config, manifest)
    workers = int(config["workers"] if args.workers is None else args.workers)
    if args.stage == "representation":
        stage_representation(config, manifest)
        return
    if args.stage == "intermediate":
        stage_intermediate(config, manifest, workers)
        return
    stage_full(config, manifest, workers, args.approve_full_dataset)


if __name__ == "__main__":
    main()
