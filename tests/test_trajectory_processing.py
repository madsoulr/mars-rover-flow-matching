"""Tests for resampling, collision checks, coordinates, and preferences."""

from __future__ import annotations

import math
import unittest

import numpy as np

from planning.astar import plan_path
from planning.trajectory_processing import (
    assess_polyline,
    beta_from_linear,
    beta_from_log,
    chord_deviation_m,
    denormalize_xy,
    linear_preference,
    log_preference,
    normalize_rc,
    resample_polyline,
    supercover_cells,
)


class TrajectoryProcessingTests(unittest.TestCase):
    def test_preferences_are_global_and_invertible(self) -> None:
        for beta in (0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0):
            linear = linear_preference(beta)
            logarithmic = log_preference(beta)
            self.assertGreaterEqual(linear, 0.0)
            self.assertLessEqual(linear, 1.0)
            self.assertGreaterEqual(logarithmic, 0.0)
            self.assertLessEqual(logarithmic, 1.0)
            self.assertAlmostEqual(beta_from_linear(linear), beta)
            self.assertAlmostEqual(beta_from_log(logarithmic), beta)
        self.assertAlmostEqual(linear_preference(0.0), 0.0)
        self.assertAlmostEqual(log_preference(30.0), 1.0)
        with self.assertRaises(ValueError):
            linear_preference(31.0)

    def test_straight_and_corner_paths_keep_arc_length_and_endpoints(self) -> None:
        straight = np.array([[0.0, 0.0], [0.0, 4.0]])
        sampled, length, degenerate = resample_polyline(straight, 2.0, 3.0, 5)
        self.assertFalse(degenerate)
        self.assertAlmostEqual(length, 8.0)
        self.assertTrue(np.allclose(sampled[0], straight[0]))
        self.assertTrue(np.allclose(sampled[-1], straight[-1]))
        self.assertTrue(np.allclose(sampled[:, 1], [0.0, 1.0, 2.0, 3.0, 4.0]))
        corner = np.array([[0.0, 0.0], [0.0, 3.0], [4.0, 3.0]])
        sampled, length, _degenerate = resample_polyline(corner, 1.0, 1.0, 8)
        self.assertAlmostEqual(length, 7.0)
        self.assertTrue(np.allclose(sampled[0], corner[0]))
        self.assertTrue(np.allclose(sampled[-1], corner[-1]))
        # Every sample lies on one of the two legs.
        on_first = np.isclose(sampled[:, 0], 0.0) & (sampled[:, 1] >= -1e-9) & (sampled[:, 1] <= 3.0 + 1e-9)
        on_second = np.isclose(sampled[:, 1], 3.0) & (sampled[:, 0] >= -1e-9)
        self.assertTrue(np.all(on_first | on_second))

    def test_degenerate_and_zero_length_segments_are_explicit(self) -> None:
        point = np.array([[2.0, 3.0]])
        sampled, length, degenerate = resample_polyline(point, 1.0, 1.0, 4)
        self.assertTrue(degenerate)
        self.assertEqual(length, 0.0)
        self.assertTrue(np.allclose(sampled, point))
        duplicated = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
        sampled, length, degenerate = resample_polyline(duplicated, 1.0, 1.0, 3)
        self.assertFalse(degenerate)
        self.assertAlmostEqual(length, 2.0)
        self.assertTrue(np.allclose(sampled[[0, -1]], duplicated[[0, -1]]))

    def test_supercover_includes_diagonal_side_cells_and_narrow_gaps(self) -> None:
        diagonal = supercover_cells(0, 0, 1, 1)
        self.assertIn((0, 1), diagonal)
        self.assertIn((1, 0), diagonal)
        orthogonal = supercover_cells(0, 0, 0, 2)
        self.assertEqual(sorted(orthogonal), [(0, 0), (0, 1), (0, 2)])
        blocked = np.ones((3, 3), dtype=bool)
        blocked[0, 1] = False
        corner = assess_polyline(np.array([[0.0, 0.0], [1.0, 1.0]]), blocked, 1.0, 1.0, np.zeros((3, 3)))
        self.assertFalse(corner["ok"])
        self.assertIn("collision", corner["reasons"])
        gap = assess_polyline(np.array([[0.0, 0.0], [0.0, 2.0]]), blocked, 1.0, 1.0, np.zeros((3, 3)))
        self.assertIn("collision", gap["reasons"])
        around = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
        clear = assess_polyline(around, blocked, 1.0, 1.0, np.zeros((3, 3)))
        self.assertTrue(clear["ok"])
        outside = assess_polyline(np.array([[0.0, 0.0], [0.0, -1.2]]), np.ones((4, 4), dtype=bool), 1.0, 1.0)
        self.assertIn("out_of_bounds", outside["reasons"])

    def test_legal_astar_path_passes_and_cut_corner_fails(self) -> None:
        traversable = np.ones((6, 6), dtype=bool)
        traversable[:, 3] = False
        traversable[5, 3] = True
        risk = np.zeros((6, 6))
        result = plan_path(traversable, risk, (2, 0), (2, 5), 1.0, 1.0, beta=0.0)
        self.assertTrue(result.success)
        assessment = assess_polyline(result.path.astype(np.float64), traversable, 1.0, 1.0, risk)
        self.assertTrue(assessment["ok"], assessment["reasons"])
        direct = assess_polyline(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[True, False], [False, True]]), 1.0, 1.0)
        self.assertFalse(direct["ok"])

    def test_continuous_risk_matches_discrete_grid_steps(self) -> None:
        risk = np.array([[0.2, 0.4, 0.8]], dtype=np.float64)
        path = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0]])
        assessment = assess_polyline(path, np.ones(risk.shape, dtype=bool), 2.0, 2.0, risk)
        self.assertAlmostEqual(assessment["length_m"], 4.0)
        self.assertAlmostEqual(float(assessment["accumulated_risk"]), 1.8)

    def test_normalization_inverse_uses_the_patch_not_the_path_box(self) -> None:
        rows = np.array([0.0, 10.0, 255.0])
        cols = np.array([0.0, 3.0, 255.0])
        normalized = normalize_rc(rows, cols, 256, 256)
        self.assertTrue(np.allclose(normalized[0], [-1.0, 1.0]))
        self.assertTrue(np.allclose(normalized[-1], [1.0, -1.0]))
        recovered_rows, recovered_cols = denormalize_xy(normalized, 256, 256)
        self.assertTrue(np.allclose(recovered_rows, rows))
        self.assertTrue(np.allclose(recovered_cols, cols))
        stored = normalized.astype(np.float32)
        round_rows, round_cols = denormalize_xy(stored, 256, 256)
        self.assertTrue(np.allclose(round_rows, rows, atol=1e-3))
        self.assertTrue(np.allclose(round_cols, cols, atol=1e-3))

    def test_chord_deviation_is_zero_for_the_unsampled_polyline(self) -> None:
        path = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
        self.assertAlmostEqual(chord_deviation_m(path, path, 1.0, 1.0), 0.0)
        coarse, _length, _degenerate = resample_polyline(path, 1.0, 1.0, 2)
        self.assertGreater(chord_deviation_m(path, coarse, 1.0, 1.0), 0.5)


if __name__ == "__main__":
    unittest.main()
