"""Checks for one expert-trajectory patch archive.

These checks do not rerun A*. They confirm the stored arrays, masks, split,
and raw-path offsets agree with the documented schema.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from planning.trajectory_dataset import inverse_preferences_match, read_metadata, reconstruct_raw_path
from planning.trajectory_processing import denormalize_xy

TERRAIN_KEYS = {
    "elevation",
    "slope",
    "roughness",
    "risk",
    "obstacle_mask",
    "traversability",
    "base_cost",
    "ortho",
    "hillshade",
}


def _finite_mask(values: np.ndarray) -> np.ndarray:
    return np.isfinite(values).all(axis=-1)


def validate_archive(
    path: Path,
    *,
    expected_split: str,
    dataset_fingerprint: str,
    config_fingerprint: str,
) -> list[str]:
    errors: list[str] = []
    metadata = read_metadata(path)
    n_pairs = -1
    if metadata.get("split") != expected_split:
        errors.append("split")
    if metadata.get("dataset_fingerprint") != dataset_fingerprint:
        errors.append("dataset_fingerprint")
    if metadata.get("config_fingerprint") != config_fingerprint:
        errors.append("config_fingerprint")
    if metadata.get("archive_status") != "complete":
        errors.append("incomplete")
    with np.load(path, allow_pickle=False) as archive:
        present = set(archive.files)
        if present & TERRAIN_KEYS:
            errors.append("terrain_arrays_copied")
        success = archive["planning_success"]
        valid = archive["path_valid"]
        represented = archive["representation_valid"]
        n_pairs, n_beta = success.shape
        n_waypoints = archive["waypoints_normalized"].shape[2]
        if archive["waypoints_normalized"].dtype != np.float32:
            errors.append("waypoint_dtype")
        if archive["waypoints_normalized"].shape != (n_pairs, n_beta, n_waypoints, 2):
            errors.append("waypoint_shape")
        if archive["beta"].shape != (n_beta,) or n_beta != 7:
            errors.append("beta_count")
        if archive["raw_offsets"].shape != (n_pairs * n_beta + 1,):
            errors.append("offset_shape")
        if archive["path_sha256"].shape != (n_pairs, n_beta, 32):
            errors.append("hash_shape")
        if archive["waypoint_sha256"].shape != (n_pairs, n_beta, 32):
            errors.append("waypoint_hash_shape")
        offsets = archive["raw_offsets"]
        if int(offsets[0]) != 0 or np.any(np.diff(offsets) < 0):
            errors.append("offsets")
        if int(offsets[-1]) != archive["raw_rc"].shape[0]:
            errors.append("offset_end")
        height = int(metadata["height"])
        width = int(metadata["width"])
        for pair_index in range(n_pairs):
            for beta_index in range(n_beta):
                linear = float(archive["preference_linear"][beta_index])
                logarithmic = float(archive["preference_log"][beta_index])
                beta = float(archive["beta"][beta_index])
                if not inverse_preferences_match(beta, linear, logarithmic, metadata["beta_reference"]):
                    errors.append("preference_inverse")
                sample = pair_index * n_beta + beta_index
                raw = reconstruct_raw_path(archive["raw_rc"], offsets, sample)
                planned = bool(success[pair_index, beta_index])
                waypoints = archive["waypoints_normalized"][pair_index, beta_index]
                if not planned:
                    if raw.shape[0] != 0:
                        errors.append("failed_plan_has_raw_path")
                    if np.isfinite(waypoints).any():
                        errors.append("failed_plan_has_waypoints")
                    continue
                if raw.shape[0] < 2:
                    errors.append("successful_plan_missing_raw_path")
                if tuple(raw[0]) != tuple(archive["start_rc"][pair_index]) or tuple(raw[-1]) != tuple(archive["goal_rc"][pair_index]):
                    errors.append("raw_endpoints")
                if represented[pair_index, beta_index]:
                    if np.all(waypoints == 0.0):
                        errors.append("zero_trajectory_placeholder")
                    if not np.isfinite(waypoints).all():
                        errors.append("valid_waypoints_not_finite")
                    if np.max(np.abs(waypoints)) > 1.0 + 1e-5:
                        errors.append("normalized_range")
                    rows, cols = denormalize_xy(waypoints, height, width)
                    if not math.isclose(float(rows[0]), float(archive["start_rc"][pair_index, 0]), abs_tol=1e-3):
                        errors.append("start_roundtrip")
                    if not math.isclose(float(cols[-1]), float(archive["goal_rc"][pair_index, 1]), abs_tol=1e-3):
                        errors.append("goal_roundtrip")
                elif np.all(waypoints == 0.0):
                    errors.append("zero_trajectory_placeholder")
        if np.any(represented & ~success):
            errors.append("represented_without_plan")
        if np.any(valid & ~success):
            errors.append("validated_without_plan")
    if metadata.get("n_pairs") != n_pairs:
        errors.append("pair_count_metadata")
    return sorted(set(errors))


def summarize_index(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["patch_id"], row["pair_id"]), []).append(row)
    complete_plan = 0
    complete_representation = 0
    for members in groups.values():
        if len(members) != 7:
            continue
        if all(int(member["planning_success"]) and int(member["path_valid"]) for member in members):
            complete_plan += 1
        if all(int(member["representation_valid"]) for member in members):
            complete_representation += 1
    return {
        "samples": len(rows),
        "groups": len(groups),
        "planning_complete_groups": complete_plan,
        "representation_complete_groups": complete_representation,
        "planning_success": sum(int(row["planning_success"]) for row in rows),
        "representation_valid": sum(int(row["representation_valid"]) for row in rows),
    }
