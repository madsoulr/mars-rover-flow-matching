"""Tests for path metrics, validation, sampling, and patch coordinates."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from planning.astar import plan_path
from planning.cost_function import costs_agree
from planning.patch_loader import load_patch, pixel_center_coordinates, traversable_from_obstacle
from planning.path_metrics import metrics_from_path, preference_record
from planning.path_validation import validate_path
from planning.sample_start_goal import DistanceBin, sample_start_goal


def _pair_rows(traversable: np.ndarray, risk: np.ndarray, betas: list[float]) -> list[dict]:
    elevation = np.zeros(risk.shape, dtype=np.float64)
    slope = np.zeros(risk.shape, dtype=np.float64)
    roughness = np.zeros(risk.shape, dtype=np.float64)
    rows = []
    for beta in betas:
        result = plan_path(traversable, risk, (0, 0), (0, risk.shape[1] - 1), 1.0, 1.0, beta=beta)
        validation = validate_path(
            result.path, traversable, risk, (0, 0), (0, risk.shape[1] - 1), 1.0, 1.0, beta, result.objective_cost, success=True
        )
        metrics = metrics_from_path(
            result.path,
            risk=risk,
            elevation=elevation,
            slope=slope,
            roughness=roughness,
            spacing_x_m=1.0,
            spacing_y_m=1.0,
            beta=beta,
            runtime_s=result.runtime_s,
            expanded=result.expanded,
            success=result.success,
            valid=validation.ok,
            status=result.status,
        )
        metrics["path_token"] = result.path.tobytes()
        rows.append(metrics)
        self_ok = validation.ok
        if not self_ok:
            raise AssertionError(validation.reasons)
    return rows


class PlanningTests(unittest.TestCase):
    def test_validation_rejects_corner_cutting_and_accepts_legal_paths(self) -> None:
        traversable, risk = np.ones((4, 4), dtype=bool), np.zeros((4, 4))
        result = plan_path(traversable, risk, (0, 0), (3, 3), 1.0, 1.0, beta=0.0)
        accepted = validate_path(result.path, traversable, risk, (0, 0), (3, 3), 1.0, 1.0, 0.0, result.objective_cost, success=True)
        self.assertTrue(accepted.ok)
        self.assertTrue(costs_agree(accepted.objective_cost, result.objective_cost))
        illegal = np.array([[0, 0], [1, 1]], dtype=np.int32)
        blocked = np.array([[True, False], [False, True]])
        rejected = validate_path(illegal, blocked, np.zeros((2, 2)), (0, 0), (1, 1), 1.0, 1.0, 0.0, 0.0, success=True)
        self.assertFalse(rejected.ok)
        self.assertIn("corner_cut_or_blocked_step", rejected.reasons)
        failed = validate_path(np.zeros((0, 2), dtype=np.int32), traversable, risk, (0, 0), (3, 3), 1.0, 1.0, 0.0, math.nan, success=False)
        self.assertFalse(failed.ok)

    def test_distance_weighted_risk_and_relief(self) -> None:
        path = np.array([[0, 0], [0, 1], [0, 2]], dtype=np.int32)
        risk = np.array([[0.2, 0.4, 0.6]], dtype=np.float64)
        elevation = np.array([[0.0, 1.0, -1.0]], dtype=np.float64)
        slope = np.array([[1.0, 3.0, 5.0]], dtype=np.float64)
        roughness = np.array([[0.1, 0.2, 0.4]], dtype=np.float64)
        metrics = metrics_from_path(
            path,
            risk=risk,
            elevation=elevation,
            slope=slope,
            roughness=roughness,
            spacing_x_m=2.0,
            spacing_y_m=2.0,
            beta=5.0,
            runtime_s=0.01,
            expanded=4,
            success=True,
            valid=True,
            status="success",
        )
        self.assertTrue(costs_agree(metrics["path_length_m"], 4.0))
        self.assertTrue(costs_agree(metrics["accumulated_risk"], 1.6))
        self.assertTrue(costs_agree(metrics["distance_weighted_mean_risk"], 0.4))
        self.assertTrue(costs_agree(metrics["objective_cost"], 12.0))
        self.assertTrue(costs_agree(metrics["max_risk"], 0.6))
        self.assertTrue(costs_agree(metrics["mean_slope_deg"], 3.0))
        self.assertTrue(costs_agree(metrics["ascent_m"], 1.0))
        self.assertTrue(costs_agree(metrics["descent_m"], 2.0))
        self.assertEqual(metrics["n_nodes"], 3)

    def test_preference_monotonicity_on_a_detour(self) -> None:
        traversable = np.ones((5, 8), dtype=bool)
        risk = np.zeros((5, 8))
        risk[0, 3] = 1.0
        risk[0, 4] = 1.0
        betas = [0.0, 1.0, 2.5, 5.0, 10.0]
        rows = _pair_rows(traversable, risk, betas)
        summary = preference_record(rows)
        self.assertTrue(summary["risk_monotone"])
        self.assertTrue(summary["length_monotone"])
        self.assertGreater(summary["n_unique_paths"], 1)
        self.assertGreater(rows[-1]["path_length_m"], rows[0]["path_length_m"])
        self.assertLess(rows[-1]["accumulated_risk"], rows[0]["accumulated_risk"])

    def test_sampling_is_reproducible_and_reports_infeasible_bins(self) -> None:
        grid = np.ones((120, 120), dtype=bool)
        grid[:, 60] = False
        bins = [
            DistanceBin("short", 10.0, 30.0, 4, max_inclusive=False),
            DistanceBin("medium", 30.0, 50.0, 4, max_inclusive=False),
            DistanceBin("long", 50.0, 70.0, 2, max_inclusive=True),
        ]
        first = sample_start_goal(grid, 1.0, 1.0, bins, margin_pixels=5, master_seed=42, patch_id="synthetic")
        second = sample_start_goal(grid, 1.0, 1.0, bins, margin_pixels=5, master_seed=42, patch_id="synthetic")
        self.assertEqual([(item.start, item.goal, item.category) for item in first.pairs], [(item.start, item.goal, item.category) for item in second.pairs])
        self.assertFalse(first.failures)
        labels = {item.category: 0 for item in first.pairs}
        for item in first.pairs:
            labels[item.category] += 1
            self.assertGreaterEqual(min(item.start[0], item.goal[0], item.start[1], item.goal[1]), 5)
            self.assertLess(max(item.start[0], item.goal[0], item.start[1], item.goal[1]), 115)
            self.assertEqual((item.start[1] < 60), (item.goal[1] < 60))
        self.assertEqual(labels, {"short": 4, "medium": 4, "long": 2})
        tiny = np.ones((20, 20), dtype=bool)
        failed = sample_start_goal(
            tiny,
            1.0,
            1.0,
            [DistanceBin("long", 500.0, 600.0, 2, max_inclusive=True)],
            margin_pixels=2,
            master_seed=42,
            patch_id="tiny",
            max_attempts=30,
        )
        self.assertEqual(failed.pairs, [])
        self.assertTrue(failed.failures)
        self.assertIn("not changed", failed.failures[0])

    def test_pixel_centers_use_the_affine_transform(self) -> None:
        transform = [1.0, 0.0, 100.0, 0.0, -2.0, 500.0]
        easting, northing = pixel_center_coordinates(np.array([0, 1]), np.array([0, 2]), transform)
        self.assertTrue(np.allclose(easting, [100.5, 102.5]))
        self.assertTrue(np.allclose(northing, [499.0, 497.0]))
        self.assertGreater(northing[0], northing[1])

    def test_loader_reads_schema_without_pickle(self) -> None:
        schema = {
            "elevation": {"dtype": "float32", "shape": [4, 4], "unit": "m", "nodata": "NaN"},
            "slope": {"dtype": "float32", "shape": [4, 4], "unit": "degree", "nodata": "NaN"},
            "roughness": {"dtype": "float32", "shape": [4, 4], "unit": "m", "nodata": "NaN"},
            "risk": {"dtype": "float32", "shape": [4, 4], "unit": "1", "nodata": "NaN"},
            "obstacle_mask": {"dtype": "uint8", "shape": [4, 4], "unit": "1 blocked, 0 free", "nodata": "none"},
        }
        elevation = np.full((4, 4), -1900.0, dtype=np.float32)
        elevation[0, 0] = np.nan
        risk = np.full((4, 4), 0.2, dtype=np.float32)
        risk[0, 0] = np.nan
        obstacle = np.zeros((4, 4), dtype=np.uint8)
        obstacle[0, 0] = 1
        metadata = {
            "patch_id": "r00000_c00000",
            "split": "train",
            "difficulty_class": "low_contrast",
            "georeference": {
                "transform": [1.0, 0.0, 10.0, 0.0, -1.0, 20.0],
                "width": 4,
                "height": 4,
                "bounds": {"left": 10.0, "bottom": 16.0, "right": 14.0, "top": 20.0},
            },
        }
        encoded = json.dumps(metadata).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "patch.npz"
            np.savez_compressed(
                path,
                elevation=elevation,
                slope=np.zeros((4, 4), dtype=np.float32),
                roughness=np.zeros((4, 4), dtype=np.float32),
                risk=risk,
                obstacle_mask=obstacle,
                metadata_json=np.frombuffer(encoded, dtype=np.uint8).copy(),
            )
            with np.load(path, allow_pickle=False) as archive:
                self.assertIn("metadata_json", archive.files)
            patch = load_patch(path, schema)
        self.assertTrue(np.isnan(patch.elevation[0, 0]))
        self.assertFalse(patch.traversable[0, 0])
        self.assertTrue(patch.traversable[1, 1])
        self.assertEqual(patch.spacing_x_m, 1.0)
        self.assertEqual(patch.spacing_y_m, 1.0)
        with self.assertRaises(ValueError):
            traversable_from_obstacle(np.zeros((2, 2), dtype=np.uint8), np.array([[0.0, np.nan], [0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
