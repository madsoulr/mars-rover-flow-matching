"""Independent validation of Expert Trajectory Dataset v1.0.

This reloads every archive after generation. It does not replan, rewrite
trajectories, or drop failed samples. A* metrics stay the stored discrete
fields; this script recomputes them and reports disagreements.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from planning.dataset_validation import validate_archive
from planning.generate_expert_dataset import preference_groups, scientific_payload, _jsonable
from planning.trajectory_dataset import config_fingerprint, read_metadata, reconstruct_raw_path
from planning.patch_loader import load_catalog_patch, load_index, load_manifest
from planning.path_validation import validate_path
from planning.run_pilot import load_config
from planning.trajectory_processing import (
    assess_polyline,
    chord_deviation_m,
    denormalize_xy,
    percentile_summary,
    relative_change,
)

LIMITATIONS = [
    "Raw A* optimality applies to the discrete grid objective only.",
    "Resampled trajectories are geometric paths, not time-parameterized rover trajectories.",
    "Uniform arc-length resampling introduces geometric chord shortening.",
    "Resampled path length is not guaranteed to be monotonic with beta.",
    "Discrete A* metrics remain authoritative for discrete optimality and preference consistency.",
    "Risk is a heuristic geometric proxy rather than a probability of rover failure.",
    "The dataset provides within-site spatial generalization only.",
    "Test terrain is steeper and higher-contrast than training terrain.",
    "Overlapping patches within splits are spatially correlated.",
    "Four test patches contain the same suspected DTM pit artifact.",
    "Projected distance retains the documented Mars equirectangular distortion.",
    "Each fixed planning condition has one deterministic A* expert path; the dataset does not establish conditional multimodality.",
]

SCHEMA = {
    "start_rc": {"shape": "(n_pairs, 2)", "dtype": "int32"},
    "goal_rc": {"shape": "(n_pairs, 2)", "dtype": "int32"},
    "start_normalized": {"shape": "(n_pairs, 2)", "dtype": "float32"},
    "goal_normalized": {"shape": "(n_pairs, 2)", "dtype": "float32"},
    "beta": {"shape": "(7,)", "dtype": "float64"},
    "preference_linear": {"shape": "(7,)", "dtype": "float64", "definition": "beta / 30"},
    "preference_log": {"shape": "(7,)", "dtype": "float64", "definition": "log1p(beta) / log1p(30)"},
    "waypoints_normalized": {"shape": "(n_pairs, 7, 256, 2)", "dtype": "float32"},
    "raw_rc": {"shape": "(n_raw_nodes, 2)", "dtype": "int32"},
    "raw_offsets": {"shape": "(n_pairs * 7 + 1,)", "dtype": "int64"},
    "planning_success": {"shape": "(n_pairs, 7)", "dtype": "uint8"},
    "path_valid": {"shape": "(n_pairs, 7)", "dtype": "uint8"},
    "representation_valid": {"shape": "(n_pairs, 7)", "dtype": "uint8"},
    "failure_code": {"shape": "(n_pairs, 7)", "dtype": "int16"},
    "path_sha256": {"shape": "(n_pairs, 7, 32)", "dtype": "uint8"},
    "waypoint_sha256": {"shape": "(n_pairs, 7, 32)", "dtype": "uint8"},
    "discrete_length_m": {"shape": "(n_pairs, 7)", "dtype": "float64", "role": "authoritative A* length"},
    "discrete_risk": {"shape": "(n_pairs, 7)", "dtype": "float64", "role": "authoritative A* accumulated risk"},
    "discrete_cost": {"shape": "(n_pairs, 7)", "dtype": "float64", "role": "authoritative A* objective"},
    "continuous_length_m": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "continuous_risk": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "resampled_length_m": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "resampled_risk": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "endpoint_error_m": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "chord_deviation_m": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "runtime_s": {"shape": "(n_pairs, 7)", "dtype": "float64"},
    "expanded": {"shape": "(n_pairs, 7)", "dtype": "int32"},
    "metadata_json": {"shape": "(n_bytes,)", "dtype": "uint8"},
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metric_disagreement(left: float, right: float) -> float:
    if not math.isfinite(left) or not math.isfinite(right):
        return math.nan
    return abs(left - right)


def validate_patch_job(job: tuple[Any, ...]) -> dict[str, Any]:
    trajectory_path, record, schema, dataset_fingerprint, config_fingerprint, metric_atol = job
    path = Path(trajectory_path)
    errors = validate_archive(
        path,
        expected_split=record["split"],
        dataset_fingerprint=dataset_fingerprint,
        config_fingerprint=config_fingerprint,
    )
    metadata = read_metadata(path)
    patch = load_catalog_patch(Path(record["dataset_dir"]), record, schema)
    sample_errors = []
    recorded_failures = []
    rows = []
    endpoint_errors = []
    chords = []
    length_errors = []
    risk_errors = []
    valid_flags = []
    metric_gaps = []
    with np.load(path, allow_pickle=False) as archive:
        n_pairs, n_beta = archive["planning_success"].shape
        if n_beta != 7 or int(archive["waypoints_normalized"].shape[2]) != 256:
            errors.append("fixed_shape")
        if archive["waypoints_normalized"].dtype != np.float32:
            errors.append("waypoint_dtype")
        height, width = patch.traversable.shape
        for pair_index in range(n_pairs):
            start = (int(archive["start_rc"][pair_index, 0]), int(archive["start_rc"][pair_index, 1]))
            goal = (int(archive["goal_rc"][pair_index, 0]), int(archive["goal_rc"][pair_index, 1]))
            pair_id = metadata["pairs"][pair_index]["pair_id"]
            for beta_index in range(n_beta):
                beta = float(archive["beta"][beta_index])
                planned = int(archive["planning_success"][pair_index, beta_index])
                path_ok = int(archive["path_valid"][pair_index, beta_index])
                represented = int(archive["representation_valid"][pair_index, beta_index])
                sample = pair_index * n_beta + beta_index
                raw = reconstruct_raw_path(archive["raw_rc"], archive["raw_offsets"], sample)
                discrete_length = math.nan
                discrete_risk = math.nan
                resampled_length = math.nan
                resampled_risk = math.nan
                if planned:
                    if raw.shape[0] < 2 or tuple(raw[0]) != start or tuple(raw[-1]) != goal:
                        sample_errors.append(f"{pair_id} beta {beta}: raw endpoints")
                    checked = validate_path(
                        raw,
                        patch.traversable,
                        patch.risk,
                        start,
                        goal,
                        patch.spacing_x_m,
                        patch.spacing_y_m,
                        beta,
                        float(archive["discrete_cost"][pair_index, beta_index]),
                        success=True,
                    )
                    if path_ok and not checked.ok:
                        sample_errors.append(f"{pair_id} beta {beta}: raw path {checked.reasons}")
                    discrete_length = float(checked.path_length_m)
                    discrete_risk = float(checked.accumulated_risk)
                    length_gap = _metric_disagreement(discrete_length, float(archive["discrete_length_m"][pair_index, beta_index]))
                    risk_gap = _metric_disagreement(discrete_risk, float(archive["discrete_risk"][pair_index, beta_index]))
                    gap = max(length_gap, risk_gap) if math.isfinite(length_gap) and math.isfinite(risk_gap) else math.inf
                    metric_gaps.append(gap)
                    if gap > metric_atol:
                        sample_errors.append(f"{pair_id} beta {beta}: discrete metric mismatch")
                    waypoints = archive["waypoints_normalized"][pair_index, beta_index]
                    if not np.isfinite(waypoints).all():
                        sample_errors.append(f"{pair_id} beta {beta}: non-finite waypoints")
                    else:
                        rows_f, cols_f = denormalize_xy(waypoints, height, width)
                        endpoint = max(
                            math.hypot((float(rows_f[0]) - start[0]) * patch.spacing_y_m, (float(cols_f[0]) - start[1]) * patch.spacing_x_m),
                            math.hypot((float(rows_f[-1]) - goal[0]) * patch.spacing_y_m, (float(cols_f[-1]) - goal[1]) * patch.spacing_x_m),
                        )
                        curve = np.column_stack([rows_f, cols_f])
                        curve[0] = start
                        curve[-1] = goal
                        raw_continuous = assess_polyline(raw.astype(np.float64), patch.traversable, patch.spacing_x_m, patch.spacing_y_m, patch.risk)
                        sampled_continuous = assess_polyline(curve, patch.traversable, patch.spacing_x_m, patch.spacing_y_m, patch.risk)
                        if represented and not raw_continuous["ok"]:
                            sample_errors.append(f"{pair_id} beta {beta}: raw continuous {raw_continuous['reasons']}")
                        independent_valid = bool(sampled_continuous["ok"]) and endpoint <= 0.01
                        if independent_valid != bool(represented):
                            sample_errors.append(
                                f"{pair_id} beta {beta}: representation flag {represented} "
                                f"disagrees with reload {sampled_continuous['reasons'] or 'ok'}"
                            )
                        if not represented:
                            recorded_failures.append(
                                {
                                    "patch_id": record["patch_id"],
                                    "split": record["split"],
                                    "pair_id": pair_id,
                                    "beta": beta,
                                    "failure_code": int(archive["failure_code"][pair_index, beta_index]),
                                    "reasons": list(sampled_continuous["reasons"]),
                                }
                            )
                        resampled_length = float(sampled_continuous["length_m"])
                        resampled_risk = float(sampled_continuous["accumulated_risk"])
                        length_change = relative_change(resampled_length, float(raw_continuous["length_m"]))
                        risk_change = relative_change(resampled_risk, float(raw_continuous["accumulated_risk"]))
                        endpoint_errors.append(endpoint)
                        chords.append(chord_deviation_m(raw.astype(np.float64), curve, patch.spacing_x_m, patch.spacing_y_m))
                        length_errors.append(abs(length_change) if math.isfinite(length_change) else math.nan)
                        risk_errors.append(abs(risk_change) if math.isfinite(risk_change) else math.nan)
                        valid_flags.append(represented)
                else:
                    waypoints = archive["waypoints_normalized"][pair_index, beta_index]
                    if np.isfinite(waypoints).any() or raw.shape[0] != 0:
                        sample_errors.append(f"{pair_id} beta {beta}: failed slot is not empty")
                rows.append(
                    {
                        "split": record["split"],
                        "patch_id": record["patch_id"],
                        "pair_id": pair_id,
                        "pair_index": pair_index,
                        "beta_index": beta_index,
                        "beta": beta,
                        "planning_success": planned,
                        "path_valid": path_ok,
                        "representation_valid": represented,
                        "discrete_length_m": discrete_length if planned else float(archive["discrete_length_m"][pair_index, beta_index]),
                        "discrete_risk": discrete_risk if planned else float(archive["discrete_risk"][pair_index, beta_index]),
                        "resampled_length_m": resampled_length,
                        "resampled_risk": resampled_risk,
                        "distance_category": metadata["pairs"][pair_index]["category"],
                        "difficulty_class": metadata["difficulty_class"],
                        "path_sha256": archive["path_sha256"][pair_index, beta_index].tobytes().hex(),
                        "waypoint_sha256": archive["waypoint_sha256"][pair_index, beta_index].tobytes().hex(),
                    }
                )
    return {
        "patch_id": record["patch_id"],
        "split": record["split"],
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "schema_errors": errors,
        "sample_errors": sample_errors,
        "recorded_failures": recorded_failures,
        "n_pairs": int(metadata["n_pairs"]),
        "sampling_failures": list(metadata.get("sampling_failures", [])),
        "rows": rows,
        "endpoint_error_m": endpoint_errors,
        "chord_deviation_m": chords,
        "absolute_relative_length": length_errors,
        "absolute_relative_risk": risk_errors,
        "representation_valid_flags": valid_flags,
        "metric_gap": metric_gaps,
    }


def _acceptance(summary: dict[str, float]) -> dict[str, Any]:
    chord = float(summary["chord_deviation_m"]["p95"])
    length = float(summary["absolute_relative_length"]["p95"])
    return {
        "p95_chord_deviation_m": chord,
        "p95_absolute_relative_length": length,
        "chord_within_1m": chord <= 1.0,
        "length_within_1_percent": length <= 0.01,
        "meets_training_rule": chord <= 1.0 and length <= 0.01,
    }


def _fidelity(result_rows: list[dict[str, Any]]) -> dict[str, Any]:
    flags = np.concatenate([np.asarray(item["representation_valid_flags"], dtype=np.float64) for item in result_rows]) if result_rows else np.zeros(0)
    def collect(name: str) -> list[float]:
        values = []
        for item in result_rows:
            series = item[name]
            mask = item["representation_valid_flags"]
            values.extend(float(value) for value, flag in zip(series, mask) if flag and math.isfinite(value))
        return values
    return {
        "representation_checked": int(flags.size),
        "representation_valid": int(np.sum(flags)) if flags.size else 0,
        "endpoint_error_m": percentile_summary(collect("endpoint_error_m")),
        "chord_deviation_m": percentile_summary(collect("chord_deviation_m")),
        "absolute_relative_length": percentile_summary(collect("absolute_relative_length")),
        "absolute_relative_risk": percentile_summary(collect("absolute_relative_risk")),
        "max_discrete_metric_gap": percentile_summary(
            [gap for item in result_rows for gap in item["metric_gap"] if math.isfinite(gap)]
        ),
    }


def _figures(config: dict[str, Any], by_split: dict[str, list[dict[str, Any]]], analyses: dict[str, dict[str, Any]]) -> None:
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test"]
    colors = {"train": "#005f73", "val": "#ee9b00", "test": "#9b2226"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for split in splits:
        chords = []
        lengths = []
        for item in by_split[split]:
            for value, flag in zip(item["chord_deviation_m"], item["representation_valid_flags"]):
                if flag and math.isfinite(value):
                    chords.append(value)
            for value, flag in zip(item["absolute_relative_length"], item["representation_valid_flags"]):
                if flag and math.isfinite(value):
                    lengths.append(value)
        axes[0].hist(chords, bins=40, histtype="step", linewidth=1.4, color=colors[split], label=split)
        axes[1].hist(lengths, bins=40, histtype="step", linewidth=1.4, color=colors[split], label=split)
    axes[0].set_xlabel("chord deviation (m)")
    axes[1].set_xlabel("absolute relative length")
    axes[0].set_ylabel("trajectories")
    axes[0].legend()
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "dataset_v1_fidelity.png", dpi=140)
    plt.close(figure)

    figure, ax = plt.subplots(figsize=(6.4, 3.8))
    for split in splits:
        rows = [row for item in by_split[split] for row in item["rows"]]
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[(row["patch_id"], row["pair_id"])].append(row)
        curves = []
        betas = None
        for members in groups.values():
            ordered = sorted(members, key=lambda item: int(item["beta_index"]))
            if len(ordered) != 7 or any(not item["planning_success"] for item in ordered):
                continue
            base = float(ordered[0]["discrete_risk"])
            if base <= float(config["monotonicity_atol"]):
                continue
            curves.append([(base - float(item["discrete_risk"])) / base for item in ordered])
            betas = [float(item["beta"]) for item in ordered]
        if betas and curves:
            ax.plot(betas, np.median(np.asarray(curves), axis=0), color=colors[split], linewidth=2.0, label=split)
    ax.set_xlabel("beta")
    ax.set_ylabel("relative risk reduction from beta 0")
    ax.set_title("Raw A* preference response")
    ax.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "dataset_v1_preference_response.png", dpi=140)
    plt.close(figure)
    del analyses


def _report_text(manifest: dict[str, Any]) -> str:
    lines = [
        "Expert Trajectory Dataset v1.0",
        f"Status: {manifest['status']}",
        f"Dataset fingerprint: {manifest['dataset_fingerprint']}",
        f"Manifest checksum: {manifest['manifest_checksum']}",
        f"Source terrain fingerprint: {manifest['source_dataset_fingerprint']}",
        f"Configuration fingerprint: {manifest['config_fingerprint']}",
        f"Storage bytes: {manifest['storage_bytes']}",
        f"Validation disagreements: {manifest['failure_counts']['validation_disagreements']}",
        f"Recorded representation failures: {manifest['failure_counts']['recorded_representation_failures']}",
        "",
    ]
    for split, counts in manifest["counts"].items():
        fidelity = manifest["fidelity"][split]
        preference = manifest["preference_analysis"][split]
        acceptance = manifest["acceptance"][split]
        lines.append(split)
        lines.append(
            f"  patches {counts['patches']}, pairs {counts['pairs']}, queries {counts['queries']}, "
            f"planning {counts['planning_success']}, representation {counts['representation_valid']}, "
            f"complete groups {counts['complete_groups']}"
        )
        lines.append(
            f"  chord p95 {fidelity['chord_deviation_m']['p95']:.6g} m, "
            f"length p95 {fidelity['absolute_relative_length']['p95']:.6g}, "
            f"training rule {acceptance['meets_training_rule']}"
        )
        lines.append(
            f"  raw monotone risk/length {preference['raw_risk_nonincreasing_rate']} / {preference['raw_length_nondecreasing_rate']}"
        )
        lines.append(
            f"  resampled monotone risk/length {preference['resampled_risk_nonincreasing_rate']} / {preference['resampled_length_nondecreasing_rate']}"
        )
        lines.append(
            f"  median risk reduction {preference['relative_risk_reduction']['median']}, "
            f"median length increase {preference['relative_length_increase']['median']}"
        )
        lines.append("")
    return "\n".join(lines)


def finalize(config: dict[str, Any], workers: int) -> dict[str, Any]:
    dataset_dir = Path(config["dataset_dir"])
    output_dir = Path(config["outputs"]["final_dir"])
    approved = config_fingerprint(scientific_payload(config, int(config["waypoint_count"])))
    if approved != "d37c1b101fa7605ee43fa87f1822349c44dc1e57a0e636a6e8815d3837b90f55":
        raise RuntimeError("expert configuration fingerprint does not match the approved full-dataset configuration")
    terrain_manifest = load_manifest(dataset_dir)
    if terrain_manifest["dataset_fingerprint"] != "fa56004aae2425c4e9f93cad4901c0838aad16fc83c6e1d8753aa387c016edc3":
        raise RuntimeError("terrain dataset fingerprint does not match the frozen patch dataset")
    terrain_index = load_index(dataset_dir)
    fingerprint = approved
    if config_fingerprint_from_run(output_dir) != approved:
        raise RuntimeError("a trajectory archive does not carry the approved configuration fingerprint")
    schema = terrain_manifest["array_schema"]
    jobs = []
    expected = {}
    for record in terrain_index:
        record = dict(record)
        record["dataset_dir"] = str(dataset_dir)
        path = output_dir / record["split"] / f"{record['patch_id']}.npz"
        expected[record["patch_id"]] = record["split"]
        jobs.append((str(path), record, schema, terrain_manifest["dataset_fingerprint"], fingerprint, float(config["significant_violation"])))
    print(f"validating {len(jobs)} trajectory archives", flush=True)
    results = []
    started_jobs = 0
    if workers <= 1:
        for job in jobs:
            results.append(validate_patch_job(job))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(validate_patch_job, job) for job in jobs]
            for index, future in enumerate(as_completed(futures), start=1):
                results.append(future.result())
                if index % 100 == 0 or index == len(jobs):
                    print(f"  validated {index}/{len(jobs)}", flush=True)
                started_jobs = index
    del started_jobs
    results.sort(key=lambda item: (item["split"], item["patch_id"]))
    present = {}
    for split_dir in ("train", "val", "test"):
        for path in (output_dir / split_dir).glob("*.npz"):
            present.setdefault(path.stem, []).append(split_dir)
    identity_errors = []
    if len(present) != len(expected):
        identity_errors.append(f"archive count {len(present)} does not match terrain index {len(expected)}")
    for patch_id, splits in present.items():
        if splits != [expected.get(patch_id)]:
            identity_errors.append(f"{patch_id} split {splits} does not match {expected.get(patch_id)}")
    checksum_rows = [
        {"split": item["split"], "patch_id": item["patch_id"], "sha256": item["sha256"], "bytes": item["bytes"]}
        for item in results
    ]
    checksum_path = output_dir / "checksums.jsonl"
    checksum_lines = [json.dumps(row, sort_keys=True) for row in checksum_rows]
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    dataset_fingerprint = hashlib.sha256("\n".join(checksum_lines).encode("utf-8")).hexdigest()
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    failures = []
    recorded = []
    for item in results:
        recorded.extend(item["recorded_failures"])
        by_split[item["split"]].append(item)
        for error in item["schema_errors"]:
            failures.append(f"{item['patch_id']}: {error}")
        for error in item["sample_errors"]:
            failures.append(f"{item['patch_id']}: {error}")
    failures.extend(identity_errors)
    sample_keys = set()
    counts = {}
    fidelity = {}
    preference = {}
    acceptance = {}
    for split in ("train", "val", "test"):
        members = by_split[split]
        rows = [row for item in members for row in item["rows"]]
        for row in rows:
            key = (row["split"], row["patch_id"], row["pair_id"], row["beta_index"])
            if key in sample_keys:
                failures.append(f"duplicate sample {key}")
            sample_keys.add(key)
        analysis = preference_groups(rows, config)
        counts[split] = {
            "patches": len(members),
            "pairs": sum(item["n_pairs"] for item in members),
            "queries": len(rows),
            "planning_success": sum(int(row["planning_success"]) for row in rows),
            "representation_valid": sum(int(row["representation_valid"]) for row in rows),
            "complete_groups": analysis["representation_complete_groups"],
            "planning_complete_groups": analysis["planning_complete_groups"],
            "sampling_failures": sum(len(item["sampling_failures"]) for item in members),
        }
        fidelity[split] = _fidelity(members)
        preference[split] = analysis
        acceptance[split] = _acceptance(fidelity[split])
    generation = {}
    generation_path = output_dir / "dataset_manifest.json"
    if generation_path.is_file():
        generation = json.loads(generation_path.read_text(encoding="utf-8"))
    pit_ids = [record["patch_id"] for record in terrain_index if record.get("contains_extreme_pit")]
    import scipy
    import matplotlib

    manifest = {
        "dataset_name": "Expert Trajectory Dataset",
        "dataset_version": "1.0",
        "status": "validated" if not failures else "validated_with_failures",
        "source_dataset_version": terrain_manifest["dataset_version"],
        "source_dataset_fingerprint": terrain_manifest["dataset_fingerprint"],
        "config_fingerprint": fingerprint,
        "dataset_fingerprint": dataset_fingerprint,
        "seed": int(config["seed"]),
        "beta_values": [float(value) for value in config["beta_values"]],
        "beta_reference": float(config["beta_reference"]),
        "preference_encodings": {
            "linear": "beta / 30",
            "log": "log1p(beta) / log1p(30)",
            "inverse_linear": "p_linear * 30",
            "inverse_log": "expm1(p_log * log1p(30))",
        },
        "coordinate_convention": "x = 2*col/(W-1)-1; y = 1-2*row/(H-1); positive y is north",
        "waypoint_count": 256,
        "resampling": "Piecewise-linear uniform arc length. Not physical time and not a discrete A* optimum.",
        "schema": SCHEMA,
        "missing_value": "NaN means this preference slot has no stored trajectory.",
        "counts": counts,
        "fidelity": fidelity,
        "acceptance": acceptance,
        "preference_analysis": preference,
        "failure_counts": {
            "validation_disagreements": len(failures),
            "identity": len(identity_errors),
            "recorded_representation_failures": len(recorded),
        },
        "recorded_representation_failures": recorded,
        "storage_bytes": sum(item["bytes"] for item in results),
        "runtime": {
            "elapsed_s": generation.get("elapsed_s"),
            "workers": generation.get("workers"),
            "wrote": generation.get("wrote"),
            "skipped": generation.get("skipped"),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "suspected_dtm_pit_patches": pit_ids,
        "limitations": LIMITATIONS,
        "checksum_index": "checksums.jsonl",
        "sample_index": "index.jsonl",
    }
    encoded = json.dumps(_jsonable(manifest), sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest["manifest_checksum"] = hashlib.sha256(encoded).hexdigest()
    (output_dir / "manifest.json").write_text(json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8")
    report_dir = Path(config["outputs"]["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "dataset_v1_validation.json").write_text(json.dumps(_jsonable(manifest), indent=2) + "\n", encoding="utf-8")
    text = _report_text(manifest)
    (report_dir / "dataset_v1_report.txt").write_text(text, encoding="utf-8")
    if failures:
        (report_dir / "dataset_v1_failures.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
    _figures(config, by_split, preference)
    _draw_recorded_failures(config, recorded, terrain_manifest["array_schema"])
    return manifest


def _draw_recorded_failures(config: dict[str, Any], recorded: list[dict[str, Any]], schema: dict[str, Any]) -> None:
    if not recorded:
        return
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from planning.patch_loader import load_catalog_patch, pixel_center_coordinates

    output_dir = Path(config["outputs"]["final_dir"])
    figure_dir = Path(config["outputs"]["figures_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)
    patch_id = recorded[0]["patch_id"]
    split = recorded[0]["split"]
    examples = [item for item in recorded if item["patch_id"] == patch_id][:3]
    path = output_dir / split / f"{patch_id}.npz"
    metadata = read_metadata(path)
    record = {
        "archive": f"{split}/{patch_id}.npz",
        "patch_id": patch_id,
        "split": split,
        "dataset_dir": config["dataset_dir"],
    }
    terrain = load_catalog_patch(Path(config["dataset_dir"]), {**record, "archive": f"{split}/{patch_id}.npz"}, schema)
    figure, axes = plt.subplots(1, len(examples), figsize=(4.2 * len(examples), 4.2), squeeze=False)
    with np.load(path, allow_pickle=False) as archive:
        for axis, item in zip(axes[0], examples):
            pair_index = next(index for index, pair in enumerate(metadata["pairs"]) if pair["pair_id"] == item["pair_id"])
            beta_index = int(np.where(np.isclose(archive["beta"], item["beta"]))[0][0])
            sample = pair_index * 7 + beta_index
            raw = reconstruct_raw_path(archive["raw_rc"], archive["raw_offsets"], sample).astype(np.float64)
            rows, cols = denormalize_xy(archive["waypoints_normalized"][pair_index, beta_index], terrain.traversable.shape[0], terrain.traversable.shape[1])
            curve = np.column_stack([rows, cols])
            transform = terrain.transform
            height, width = terrain.risk.shape
            left = float(transform[2])
            right = left + float(transform[0]) * width
            top = float(transform[5])
            bottom = top + float(transform[4]) * height
            axis.imshow(np.ma.masked_invalid(terrain.risk), origin="upper", extent=[left, right, bottom, top], cmap="magma", vmin=0, vmax=1)
            for polyline, color, label in ((raw, "#f2cc8f", "raw A*"), (curve, "#e07a5f", "resampled")):
                easting, northing = pixel_center_coordinates(polyline[:, 0], polyline[:, 1], transform)
                axis.plot(easting, northing, color=color, linewidth=1.3, label=label)
            axis.ticklabel_format(axis="both", useOffset=False, style="plain")
            axis.set_aspect("equal")
            axis.set_title(f"{item['pair_id']} beta {item['beta']}")
            axis.legend(fontsize=7)
    figure.suptitle(f"Recorded resampling collisions, {patch_id}")
    figure.tight_layout()
    figure.savefig(figure_dir / "dataset_v1_representation_failures.png", dpi=140)
    plt.close(figure)


def config_fingerprint_from_run(output_dir: Path) -> str:
    archives = sorted(output_dir.glob("*/*.npz"))
    if not archives:
        raise RuntimeError(f"{output_dir} has no trajectory archives")
    return str(read_metadata(archives[0])["config_fingerprint"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Expert Trajectory Dataset v1.0.")
    parser.add_argument("--config", type=Path, default=Path("configs/expert_dataset.yaml"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = load_config(args.config)
    finalize(config, int(args.workers))


if __name__ == "__main__":
    main()
