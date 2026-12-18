"""Storage, indexing, sampling, and resume tests for expert trajectories."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from planning.astar import plan_path
from planning.dataset_validation import summarize_index, validate_archive
from planning.generate_expert_dataset import encode_path, recommend_waypoint_count, stage_full, _separate_resume_timing
from planning.sample_start_goal import DistanceBin, patch_sampling_seed, sample_start_goal
from planning.trajectory_dataset import (
    FAILURE_OK,
    FAILURE_PLANNING,
    archive_is_complete,
    assert_compatible_directory,
    atomic_savez,
    config_fingerprint,
    index_records_from_archive,
    output_directory_is_safe,
    pack_patch_archive,
    preference_arrays,
    reconstruct_raw_path,
    select_training_patches,
    write_index,
    write_patch_archive,
)
from planning.trajectory_processing import normalize_rc


def _records() -> list[dict]:
    rows = []
    for index, contrast, label in (
        (0, 0.10, "low_contrast"),
        (1, 0.12, "low_contrast"),
        (2, 0.30, "moderate_contrast"),
        (3, 0.32, "moderate_contrast"),
        (4, 0.80, "high_contrast"),
        (5, 0.90, "high_contrast"),
    ):
        rows.append(
            {
                "patch_id": f"r{index:05d}_c00000",
                "split": "train",
                "risk_contrast": contrast,
                "difficulty_class": label,
            }
        )
    rows.append(
        {
            "patch_id": "r99999_c00000",
            "split": "val",
            "risk_contrast": 0.10,
            "difficulty_class": "low_contrast",
        }
    )
    return rows


def _archive_arrays(fingerprint: str, *, failed_slot: bool = True) -> dict[str, np.ndarray]:
    height, width = 32, 32
    start = (4, 4)
    goal = (12, 18)
    raw = np.array([start, (4, 10), goal], dtype=np.int32)
    normalized = normalize_rc(raw[:, 0].astype(np.float64), raw[:, 1].astype(np.float64), height, width).astype(np.float32)
    waypoints = np.repeat(normalized[None, None, :, :], 7, axis=1)
    success = np.ones((1, 7), dtype=np.uint8)
    valid = np.ones((1, 7), dtype=np.uint8)
    represented = np.ones((1, 7), dtype=np.uint8)
    failure = np.zeros((1, 7), dtype=np.int16)
    offsets = [0]
    parts = []
    for beta_index in range(7):
        if failed_slot and beta_index == 3:
            success[0, beta_index] = 0
            valid[0, beta_index] = 0
            represented[0, beta_index] = 0
            failure[0, beta_index] = FAILURE_PLANNING
            waypoints[0, beta_index] = np.nan
            offsets.append(offsets[-1])
            continue
        parts.append(raw)
        offsets.append(offsets[-1] + raw.shape[0])
    beta, linear, logarithmic = preference_arrays([0, 1, 2.5, 5, 10, 20, 30])
    zeros = np.zeros((1, 7), dtype=np.float64)
    metadata = {
        "archive_status": "complete",
        "config_fingerprint": fingerprint,
        "dataset_fingerprint": "dataset",
        "patch_id": "r00000_c00000",
        "split": "train",
        "difficulty_class": "low_contrast",
        "height": height,
        "width": width,
        "beta_reference": 30.0,
        "n_pairs": 1,
        "pairs": [{"pair_id": "p00", "category": "short"}],
    }
    path_hash = np.zeros((1, 7, 32), dtype=np.uint8)
    path_hash[:, :, 0] = 1
    return pack_patch_archive(
        metadata=metadata,
        start_rc=np.array([start], dtype=np.int32),
        goal_rc=np.array([goal], dtype=np.int32),
        start_normalized=normalized[:1],
        goal_normalized=normalized[-1:],
        beta=beta,
        preference_linear=linear,
        preference_log=logarithmic,
        waypoints_normalized=waypoints,
        raw_rc=np.concatenate(parts, axis=0),
        raw_offsets=np.asarray(offsets, dtype=np.int64),
        planning_success=success,
        path_valid=valid,
        representation_valid=represented,
        failure_code=failure,
        path_sha256=path_hash,
        discrete_length_m=zeros,
        discrete_risk=zeros,
        discrete_cost=zeros,
        continuous_length_m=zeros.copy(),
        continuous_risk=zeros.copy(),
        resampled_length_m=zeros.copy(),
        resampled_risk=zeros.copy(),
        endpoint_error_m=zeros.copy(),
        chord_deviation_m=zeros.copy(),
        runtime_s=zeros.copy(),
        expanded=np.zeros((1, 7), dtype=np.int32),
        waypoint_sha256=path_hash.copy(),
    )


class ExpertDatasetTests(unittest.TestCase):
    def test_selection_is_deterministic_and_stays_in_training(self) -> None:
        counts = {"low_contrast": 1, "moderate_contrast": 1, "high_contrast": 1}
        first = select_training_patches(_records(), counts, 42, 0.2, 0.5)
        second = select_training_patches(list(reversed(_records())), counts, 42, 0.2, 0.5)
        self.assertEqual([row["patch_id"] for row in first], [row["patch_id"] for row in second])
        self.assertTrue(all(row["split"] == "train" for row in first))
        self.assertEqual(len(first), 3)

    def test_sampling_ignores_call_order(self) -> None:
        grid = np.ones((40, 40), dtype=bool)
        bins = [DistanceBin("short", 10, 20, 2, False)]
        self.assertEqual(patch_sampling_seed(42, "r00010_c00020"), patch_sampling_seed(42, "r00010_c00020"))
        self.assertNotEqual(patch_sampling_seed(42, "r00010_c00020"), patch_sampling_seed(42, "r00011_c00020"))
        first_a = sample_start_goal(grid, 1.0, 1.0, bins, master_seed=42, patch_id="a")
        first_b = sample_start_goal(grid, 1.0, 1.0, bins, master_seed=42, patch_id="b")
        second_b = sample_start_goal(grid, 1.0, 1.0, bins, master_seed=42, patch_id="b")
        second_a = sample_start_goal(grid, 1.0, 1.0, bins, master_seed=42, patch_id="a")
        self.assertEqual(first_a.pairs, second_a.pairs)
        self.assertEqual(first_b.pairs, second_b.pairs)
        self.assertNotEqual(first_a.pairs, first_b.pairs)

    def test_archive_round_trip_keeps_failed_slots_and_offsets(self) -> None:
        fingerprint = config_fingerprint({"waypoint_count": 3, "seed": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train" / "r00000_c00000.npz"
            write_patch_archive(path, **_archive_arrays(fingerprint))
            self.assertFalse(path.with_name(path.name + ".partial").exists())
            self.assertTrue(archive_is_complete(path, fingerprint))
            self.assertFalse(archive_is_complete(path, "other"))
            errors = validate_archive(path, expected_split="train", dataset_fingerprint="dataset", config_fingerprint=fingerprint)
            self.assertEqual(errors, [])
            with np.load(path, allow_pickle=False) as archive:
                failed = reconstruct_raw_path(archive["raw_rc"], archive["raw_offsets"], 3)
                kept = reconstruct_raw_path(archive["raw_rc"], archive["raw_offsets"], 4)
                self.assertEqual(failed.shape[0], 0)
                self.assertEqual(kept.shape[0], 3)
                self.assertTrue(np.isnan(archive["waypoints_normalized"][0, 3]).all())
                self.assertEqual(archive["waypoints_normalized"].dtype, np.float32)
            rows = index_records_from_archive(path, "train")
            self.assertEqual(len(rows), 7)
            self.assertEqual(sum(int(row["planning_success"]) for row in rows), 6)
            write_index(Path(directory) / "index.jsonl", rows)
            loaded = [json.loads(line) for line in (Path(directory) / "index.jsonl").read_text().splitlines()]
            self.assertEqual(summarize_index(loaded)["planning_complete_groups"], 0)
            self.assertEqual(summarize_index(loaded)["samples"], 7)
            assert_compatible_directory(Path(directory), fingerprint)
            other = Path(directory) / "train" / "other.npz"
            arrays = _archive_arrays("different")
            write_patch_archive(other, **arrays)
            with self.assertRaises(RuntimeError):
                assert_compatible_directory(Path(directory), fingerprint)

    def test_zero_placeholder_and_split_are_rejected(self) -> None:
        fingerprint = "fingerprint"
        arrays = _archive_arrays(fingerprint, failed_slot=False)
        arrays["waypoints_normalized"] = np.zeros_like(arrays["waypoints_normalized"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train" / "r00000_c00000.npz"
            write_patch_archive(path, **arrays)
            errors = validate_archive(path, expected_split="train", dataset_fingerprint="dataset", config_fingerprint=fingerprint)
            self.assertIn("zero_trajectory_placeholder", errors)
            errors = validate_archive(path, expected_split="val", dataset_fingerprint="dataset", config_fingerprint=fingerprint)
            self.assertIn("split", errors)

    def test_atomic_write_replaces_a_partial_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.npz"
            partial = path.with_name(path.name + ".partial")
            partial.write_bytes(b"incomplete")
            atomic_savez(path, values=np.array([1, 2, 3], dtype=np.int32))
            self.assertFalse(partial.exists())
            with np.load(path, allow_pickle=False) as archive:
                self.assertTrue(np.array_equal(archive["values"], [1, 2, 3]))

    def test_resume_skips_a_complete_archive_with_the_same_fingerprint(self) -> None:
        fingerprint = "same"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train" / "r00000_c00000.npz"
            write_patch_archive(path, **_archive_arrays(fingerprint, failed_slot=False))
            self.assertTrue(archive_is_complete(path, fingerprint))
            assert_compatible_directory(Path(directory), fingerprint)

    def test_output_directories_cannot_overwrite_frozen_data(self) -> None:
        with self.assertRaises(RuntimeError):
            output_directory_is_safe(Path("data/patches/v1"), Path("data/patches/v1"))
        with self.assertRaises(RuntimeError):
            output_directory_is_safe(Path("data/trajectories/v1"), Path("data/patches/v1"))
        output_directory_is_safe(Path("outputs/expert/stage_b"), Path("data/patches/v1"))

    def test_preferences_and_recommendation_rule(self) -> None:
        beta, linear, logarithmic = preference_arrays([0, 30])
        self.assertEqual(float(linear[0]), 0.0)
        self.assertEqual(float(linear[-1]), 1.0)
        self.assertAlmostEqual(float(logarithmic[-1]), 1.0)
        summaries = {
            64: _summary(1.0, 2.0, 0.02),
            128: _summary(1.0, 0.4, 0.004),
            256: _summary(1.0, 0.2, 0.002),
        }
        self.assertEqual(recommend_waypoint_count(summaries)["waypoint_count"], 128)
        summaries[128] = _summary(0.9, 0.4, 0.004)
        summaries[64] = _summary(0.9, 1.5, 0.02)
        self.assertEqual(recommend_waypoint_count(summaries)["waypoint_count"], 256)

    def test_encode_preserves_a_legal_path_and_rejects_a_cut_corner(self) -> None:
        traversable = np.ones((8, 8), dtype=bool)
        risk = np.linspace(0.0, 0.4, 64).reshape(8, 8)
        result = plan_path(traversable, risk, (1, 1), (6, 6), 1.0, 1.0, beta=0.0)
        encoded = encode_path(result.path, traversable, risk, 1.0, 1.0, 8, 8, (1, 1), (6, 6), 16, 0.01)
        self.assertTrue(encoded["valid"], encoded["code"])
        self.assertEqual(encoded["waypoints"].dtype, np.float32)
        self.assertEqual(encoded["waypoints"].shape, (16, 2))
        self.assertLess(encoded["endpoint_error"], 1e-3)
        blocked = np.array([[True, False], [False, True]])
        direct = np.array([[0, 0], [1, 1]], dtype=np.int32)
        cut = encode_path(direct, blocked, np.zeros((2, 2)), 1.0, 1.0, 2, 2, (0, 0), (1, 1), 4, 0.01)
        self.assertFalse(cut["valid"])
        self.assertNotEqual(cut["code"], FAILURE_OK)
        self.assertTrue(np.isfinite(cut["waypoints"]).all())

    def test_resume_timing_keeps_the_generation_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "dataset_manifest.json"
            manifest.write_text(
                json.dumps({"generation": {"wrote": 4, "skipped": 0, "elapsed_s": 10.0, "storage_bytes": 100}}),
                encoding="utf-8",
            )
            summary = {"wrote": 0, "skipped": 4, "elapsed_s": 0.2, "storage_bytes": 100}
            _separate_resume_timing(summary, manifest)
            self.assertEqual(summary["generation"]["elapsed_s"], 10.0)
            self.assertEqual(summary["resume_check"]["skipped"], 4)
            self.assertEqual(summary["elapsed_s"], 10.0)

    def test_full_stage_does_not_start_without_approval(self) -> None:
        with self.assertRaises(SystemExit):
            stage_full({}, {}, 1, False)

    def test_one_pilot_curve_is_feasible_when_archives_exist(self) -> None:
        pilot = Path("outputs/pilot/trajectories")
        dataset = Path("data/patches/v1")
        if not pilot.is_dir() or not (dataset / "manifest.json").is_file():
            self.skipTest("pilot or patch dataset is not present")
        from planning.patch_loader import load_catalog_patch, load_index, load_manifest

        manifest = load_manifest(dataset)
        index = {record["patch_id"]: record for record in load_index(dataset)}
        path = sorted(pilot.glob("*.npz"))[0]
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
            raw = reconstruct_raw_path(archive["path_rc"], archive["offsets"], 0)
        self.assertEqual(index[metadata["patch_id"]]["split"], "train")
        patch = load_catalog_patch(dataset, index[metadata["patch_id"]], manifest["array_schema"])
        encoded = encode_path(
            raw,
            patch.traversable,
            patch.risk,
            patch.spacing_x_m,
            patch.spacing_y_m,
            patch.traversable.shape[0],
            patch.traversable.shape[1],
            (int(metadata["start_row"]), int(metadata["start_col"])),
            (int(metadata["goal_row"]), int(metadata["goal_col"])),
            128,
            0.01,
        )
        self.assertTrue(encoded["valid"], encoded["assessed"]["reasons"])
        self.assertAlmostEqual(float(encoded["raw_assessed"]["length_m"]), float(metadata["metrics"][0]["path_length_m"]), delta=1e-4)


def _summary(valid_rate: float, chord_p95: float, length_p95: float) -> dict:
    return {
        "representation_valid_rate": valid_rate,
        "collision_free_rate": valid_rate,
        "chord_deviation_m": {"p95": chord_p95},
        "absolute_relative_length": {"p95": length_p95},
    }


if __name__ == "__main__":
    unittest.main()
