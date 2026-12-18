"""Patch-level expert trajectory archives and the portable sample index.

Terrain arrays are not copied. A future dataset reader loads the terrain
patch by ID and indexes this archive with (pair_index, beta_index).
Invalid preference slots stay in the archive. They are masked, not deleted
and not replaced by a zero trajectory.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

from planning.trajectory_processing import BETA_REFERENCE, beta_from_linear, beta_from_log

ARCHIVE_FORMAT = "expert-trajectory-patch-v1"
FAILURE_OK = 0
FAILURE_PLANNING = 1
FAILURE_DEGENERATE = 2
FAILURE_COLLISION = 3
FAILURE_OUT_OF_BOUNDS = 4
FAILURE_ENDPOINT = 5
MISSING = "NaN means this preference slot has no stored trajectory."


def config_fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_savez(path: Path, **arrays: np.ndarray) -> None:
    """Write a compressed NPZ and replace the destination only after it closes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    if temporary.exists():
        temporary.unlink()
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, path)


def read_metadata(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{path} has no metadata_json")
        return json.loads(bytes(archive["metadata_json"]).decode("utf-8"))


def archive_is_complete(path: Path, fingerprint: str) -> bool:
    if not path.is_file():
        return False
    try:
        metadata = read_metadata(path)
    except (OSError, ValueError, json.JSONDecodeError, KeyError):
        return False
    return metadata.get("archive_status") == "complete" and metadata.get("config_fingerprint") == fingerprint


def assert_compatible_directory(directory: Path, fingerprint: str) -> None:
    """Refuse to resume into a directory written by a different configuration."""
    if not directory.exists():
        return
    for path in sorted(directory.glob("*/*.npz")):
        if not archive_is_complete(path, fingerprint):
            metadata_matches = False
            try:
                metadata_matches = read_metadata(path).get("config_fingerprint") == fingerprint
            except (OSError, ValueError, json.JSONDecodeError, KeyError):
                metadata_matches = False
            if not metadata_matches:
                raise RuntimeError(
                    f"{path} belongs to a different expert-dataset configuration. "
                    "Refusing to mix it with this run."
                )


def pack_patch_archive(
    *,
    metadata: dict[str, Any],
    start_rc: np.ndarray,
    goal_rc: np.ndarray,
    start_normalized: np.ndarray,
    goal_normalized: np.ndarray,
    beta: np.ndarray,
    preference_linear: np.ndarray,
    preference_log: np.ndarray,
    waypoints_normalized: np.ndarray,
    raw_rc: np.ndarray,
    raw_offsets: np.ndarray,
    planning_success: np.ndarray,
    path_valid: np.ndarray,
    representation_valid: np.ndarray,
    failure_code: np.ndarray,
    path_sha256: np.ndarray,
    discrete_length_m: np.ndarray,
    discrete_risk: np.ndarray,
    discrete_cost: np.ndarray,
    continuous_length_m: np.ndarray,
    continuous_risk: np.ndarray,
    resampled_length_m: np.ndarray,
    resampled_risk: np.ndarray,
    endpoint_error_m: np.ndarray,
    chord_deviation_m: np.ndarray,
    runtime_s: np.ndarray,
    expanded: np.ndarray,
    waypoint_sha256: np.ndarray,
) -> dict[str, np.ndarray]:
    encoded = json.dumps(metadata, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return {
        "start_rc": np.asarray(start_rc, dtype=np.int32),
        "goal_rc": np.asarray(goal_rc, dtype=np.int32),
        "start_normalized": np.asarray(start_normalized, dtype=np.float32),
        "goal_normalized": np.asarray(goal_normalized, dtype=np.float32),
        "beta": np.asarray(beta, dtype=np.float64),
        "preference_linear": np.asarray(preference_linear, dtype=np.float64),
        "preference_log": np.asarray(preference_log, dtype=np.float64),
        "waypoints_normalized": np.asarray(waypoints_normalized, dtype=np.float32),
        "raw_rc": np.asarray(raw_rc, dtype=np.int32),
        "raw_offsets": np.asarray(raw_offsets, dtype=np.int64),
        "planning_success": np.asarray(planning_success, dtype=np.uint8),
        "path_valid": np.asarray(path_valid, dtype=np.uint8),
        "representation_valid": np.asarray(representation_valid, dtype=np.uint8),
        "failure_code": np.asarray(failure_code, dtype=np.int16),
        "path_sha256": np.asarray(path_sha256, dtype=np.uint8),
        "discrete_length_m": np.asarray(discrete_length_m, dtype=np.float64),
        "discrete_risk": np.asarray(discrete_risk, dtype=np.float64),
        "discrete_cost": np.asarray(discrete_cost, dtype=np.float64),
        "continuous_length_m": np.asarray(continuous_length_m, dtype=np.float64),
        "continuous_risk": np.asarray(continuous_risk, dtype=np.float64),
        "resampled_length_m": np.asarray(resampled_length_m, dtype=np.float64),
        "resampled_risk": np.asarray(resampled_risk, dtype=np.float64),
        "endpoint_error_m": np.asarray(endpoint_error_m, dtype=np.float64),
        "chord_deviation_m": np.asarray(chord_deviation_m, dtype=np.float64),
        "runtime_s": np.asarray(runtime_s, dtype=np.float64),
        "expanded": np.asarray(expanded, dtype=np.int32),
        "waypoint_sha256": np.asarray(waypoint_sha256, dtype=np.uint8),
        "metadata_json": np.frombuffer(encoded, dtype=np.uint8).copy(),
    }


def write_patch_archive(path: Path, **arrays: np.ndarray) -> None:
    atomic_savez(path, **arrays)


def reconstruct_raw_path(raw_rc: np.ndarray, raw_offsets: np.ndarray, sample_index: int) -> np.ndarray:
    start = int(raw_offsets[sample_index])
    stop = int(raw_offsets[sample_index + 1])
    return np.asarray(raw_rc[start:stop], dtype=np.int32)


def flat_sample_index(pair_index: int, beta_index: int, n_beta: int) -> int:
    return int(pair_index) * int(n_beta) + int(beta_index)


def preference_arrays(beta_values: list[float], reference: float = BETA_REFERENCE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta = np.asarray(beta_values, dtype=np.float64)
    linear = np.array([beta_value / reference for beta_value in beta], dtype=np.float64)
    logarithmic = np.array(
        [float(np.log1p(beta_value) / np.log1p(reference)) for beta_value in beta],
        dtype=np.float64,
    )
    return beta, linear, logarithmic


def inverse_preferences_match(beta: float, linear: float, logarithmic: float, reference: float = BETA_REFERENCE) -> bool:
    return (
        abs(beta_from_linear(linear, reference) - beta) <= 1e-12
        and abs(beta_from_log(logarithmic, reference) - beta) <= 1e-12
    )


def select_training_patches(
    records: list[dict[str, Any]],
    counts: dict[str, int],
    seed: int,
    low_below: float,
    high_above: float,
) -> list[dict[str, Any]]:
    """Reproducible mix of training patches. Order of the returned list is sorted by patch ID."""
    train = [record for record in records if record.get("split") == "train"]
    groups = {"low_contrast": [], "moderate_contrast": [], "high_contrast": []}
    for record in train:
        contrast = float(record["risk_contrast"])
        if contrast < low_below:
            label = "low_contrast"
        elif contrast <= high_above:
            label = "moderate_contrast"
        else:
            label = "high_contrast"
        if record.get("difficulty_class") != label:
            raise RuntimeError(f"{record['patch_id']} difficulty label does not match the frozen tertiles")
        groups[label].append(record)
    rng = np.random.default_rng(int(seed))
    selected = []
    for name in ("low_contrast", "moderate_contrast", "high_contrast"):
        pool = sorted(groups[name], key=lambda item: item["patch_id"])
        count = int(counts[name])
        if len(pool) < count:
            raise RuntimeError(f"not enough {name} training patches")
        picks = rng.choice(len(pool), size=count, replace=False)
        selected.extend(pool[int(index)] for index in picks)
    if any(record["split"] != "train" for record in selected):
        raise RuntimeError("selection left the training split")
    return sorted(selected, key=lambda item: item["patch_id"])


def index_records_from_archive(path: Path, split: str) -> list[dict[str, Any]]:
    metadata = read_metadata(path)
    with np.load(path, allow_pickle=False) as archive:
        n_pairs = int(archive["planning_success"].shape[0])
        n_beta = int(archive["beta"].shape[0])
        rows = []
        for pair_index in range(n_pairs):
            for beta_index in range(n_beta):
                rows.append(
                    {
                        "split": split,
                        "patch_id": metadata["patch_id"],
                        "pair_id": metadata["pairs"][pair_index]["pair_id"],
                        "pair_index": pair_index,
                        "beta_index": beta_index,
                        "beta": float(archive["beta"][beta_index]),
                        "preference_linear": float(archive["preference_linear"][beta_index]),
                        "preference_log": float(archive["preference_log"][beta_index]),
                        "archive": str(path),
                        "planning_success": int(archive["planning_success"][pair_index, beta_index]),
                        "path_valid": int(archive["path_valid"][pair_index, beta_index]),
                        "representation_valid": int(archive["representation_valid"][pair_index, beta_index]),
                        "failure_code": int(archive["failure_code"][pair_index, beta_index]),
                        "distance_category": metadata["pairs"][pair_index]["category"],
                        "difficulty_class": metadata["difficulty_class"],
                        "discrete_length_m": float(archive["discrete_length_m"][pair_index, beta_index]),
                        "discrete_risk": float(archive["discrete_risk"][pair_index, beta_index]),
                        "resampled_length_m": float(archive["resampled_length_m"][pair_index, beta_index]),
                        "resampled_risk": float(archive["resampled_risk"][pair_index, beta_index]),
                        "chord_deviation_m": float(archive["chord_deviation_m"][pair_index, beta_index]),
                        "endpoint_error_m": float(archive["endpoint_error_m"][pair_index, beta_index]),
                        "runtime_s": float(archive["runtime_s"][pair_index, beta_index]),
                        "path_sha256": archive["path_sha256"][pair_index, beta_index].tobytes().hex(),
                        "waypoint_sha256": archive["waypoint_sha256"][pair_index, beta_index].tobytes().hex(),
                    }
                )
    return rows


def _json_null(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_null(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_null(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_index(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda row: (row["split"], row["patch_id"], row["pair_index"], row["beta_index"]))
    with path.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(_json_null(row), sort_keys=True) + "\n")


def output_directory_is_safe(output_dir: Path, dataset_dir: Path, *, allow_versioned: bool = False) -> None:
    resolved = output_dir.resolve()
    dataset = dataset_dir.resolve()
    if resolved == dataset or dataset in resolved.parents or resolved in dataset.parents:
        raise RuntimeError(f"{output_dir} would write inside or over the frozen patch dataset")
    final = Path("data/trajectories/v1").resolve()
    if not allow_versioned and (resolved == final or final in resolved.parents):
        raise RuntimeError("the versioned trajectory dataset is not an intermediate output")
