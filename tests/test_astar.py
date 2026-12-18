"""Tests for preference-conditioned 8-connected A*."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from planning.astar import plan_path
from planning.cost_function import (
    cell_cost_multiplier,
    costs_agree,
    edge_cost,
    edge_cost_from_endpoint_multipliers,
    minimum_move_distance,
    step_distance,
)
from planning.path_metrics import edge_cost_sum
from planning.path_validation import validate_path


SPACING = 1.0105412400975


def _open(shape: tuple[int, int], risk_value: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    return np.ones(shape, dtype=bool), np.full(shape, risk_value, dtype=np.float64)


class PlannerTests(unittest.TestCase):
    def test_empty_grid_matches_octile_distance(self) -> None:
        traversable, risk = _open((8, 10))
        start, goal = (1, 2), (4, 7)
        result = plan_path(traversable, risk, start, goal, SPACING, SPACING, beta=0.0)
        expected = minimum_move_distance(3, 5, SPACING, SPACING)
        self.assertTrue(result.success)
        self.assertTrue(costs_agree(result.objective_cost, expected))
        self.assertTrue(costs_agree(result.path_length_m, expected))
        self.assertEqual(tuple(result.path[0]), start)
        self.assertEqual(tuple(result.path[-1]), goal)
        straight = plan_path(traversable, risk, (2, 1), (2, 6), SPACING, SPACING, beta=0.0)
        self.assertTrue(np.array_equal(straight.path[:, 0], np.full(6, 2)))
        self.assertTrue(np.array_equal(straight.path[:, 1], np.arange(1, 7)))

    def test_orthogonal_and_diagonal_distances(self) -> None:
        self.assertAlmostEqual(step_distance(0, 1, SPACING, SPACING), SPACING)
        self.assertAlmostEqual(step_distance(1, 0, SPACING, SPACING), SPACING)
        self.assertAlmostEqual(step_distance(1, 1, SPACING, SPACING), SPACING * math.sqrt(2))
        self.assertAlmostEqual(step_distance(0, 1, 2.0, 3.0), 2.0)
        self.assertAlmostEqual(step_distance(1, 0, 2.0, 3.0), 3.0)
        self.assertAlmostEqual(minimum_move_distance(1, 1, 2.0, 3.0), math.hypot(2.0, 3.0))
        traversable, risk = _open((4, 4))
        diagonal = plan_path(traversable, risk, (0, 0), (1, 1), 2.0, 3.0, beta=0.0)
        self.assertTrue(costs_agree(diagonal.objective_cost, math.hypot(2.0, 3.0)))
        mixed = plan_path(traversable, risk, (0, 0), (2, 1), 2.0, 3.0, beta=0.0)
        self.assertTrue(costs_agree(mixed.objective_cost, minimum_move_distance(2, 1, 2.0, 3.0)))

    def test_blocked_start_and_goal(self) -> None:
        traversable, risk = _open((4, 4))
        traversable[0, 0] = False
        start = plan_path(traversable, risk, (0, 0), (3, 3), 1.0, 1.0, beta=0.0)
        self.assertFalse(start.success)
        self.assertEqual(start.status, "invalid_start")
        traversable[0, 0] = True
        traversable[3, 3] = False
        goal = plan_path(traversable, risk, (0, 0), (3, 3), 1.0, 1.0, beta=0.0)
        self.assertEqual(goal.status, "invalid_goal")
        outside = plan_path(traversable, risk, (0, 0), (9, 9), 1.0, 1.0, beta=0.0)
        self.assertEqual(outside.status, "invalid_goal")

    def test_unreachable_goal(self) -> None:
        traversable, risk = _open((5, 5))
        traversable[:, 2] = False
        result = plan_path(traversable, risk, (2, 0), (2, 4), 1.0, 1.0, beta=0.0)
        self.assertEqual(result.status, "unreachable")
        self.assertEqual(result.path.shape, (0, 2))

    def test_obstacle_avoidance(self) -> None:
        traversable, risk = _open((9, 9))
        traversable[:, 4] = False
        traversable[8, 4] = True
        result = plan_path(traversable, risk, (4, 0), (4, 8), 1.0, 1.0, beta=0.0)
        self.assertTrue(result.success)
        self.assertTrue(any(tuple(cell) == (8, 4) for cell in result.path))
        self.assertTrue(all(traversable[int(cell[0]), int(cell[1])] for cell in result.path))

    def test_diagonal_corner_cutting_is_forbidden(self) -> None:
        traversable = np.array([[True, False], [False, True]])
        risk = np.zeros((2, 2))
        result = plan_path(traversable, risk, (0, 0), (1, 1), 1.0, 1.0, beta=0.0)
        self.assertEqual(result.status, "unreachable")
        traversable[0, 1] = True
        around = plan_path(traversable, risk, (0, 0), (1, 1), 1.0, 1.0, beta=1.0)
        self.assertTrue(around.success)
        steps = np.diff(around.path, axis=0)
        self.assertFalse(np.any((np.abs(steps[:, 0]) == 1) & (np.abs(steps[:, 1]) == 1) & (steps[:, 0] == 1) & (steps[:, 1] == -1)))
        self.assertTrue(np.array_equal(around.path, np.array([[0, 0], [0, 1], [1, 1]])))

    def test_nodata_is_not_traversable(self) -> None:
        traversable, risk = _open((3, 3))
        traversable[1, 1] = False
        risk[1, 1] = np.nan
        result = plan_path(traversable, risk, (0, 0), (2, 2), 1.0, 1.0, beta=0.0)
        self.assertTrue(result.success)
        self.assertTrue(all(not (int(cell[0]) == 1 and int(cell[1]) == 1) for cell in result.path))
        traversable[1, 1] = True
        with self.assertRaises(ValueError):
            plan_path(traversable, risk, (0, 0), (2, 2), 1.0, 1.0, beta=0.0)

    def test_uniform_risk_keeps_the_shortest_path(self) -> None:
        traversable, risk = _open((6, 8), risk_value=0.25)
        shortest = plan_path(traversable, risk, (1, 1), (1, 6), 1.0, 1.0, beta=0.0)
        weighted = plan_path(traversable, risk, (1, 1), (1, 6), 1.0, 1.0, beta=10.0)
        self.assertTrue(costs_agree(shortest.path_length_m, weighted.path_length_m))
        self.assertTrue(costs_agree(weighted.accumulated_risk, weighted.path_length_m * 0.25))
        self.assertTrue(costs_agree(weighted.objective_cost, weighted.path_length_m * (1.0 + 10.0 * 0.25)))

    def test_high_risk_region_uses_a_detour(self) -> None:
        traversable, risk = _open((5, 8))
        risk[0, 3] = 1.0
        risk[0, 4] = 1.0
        short = plan_path(traversable, risk, (0, 0), (0, 7), 1.0, 1.0, beta=0.0)
        averse = plan_path(traversable, risk, (0, 0), (0, 7), 1.0, 1.0, beta=10.0)
        self.assertTrue(np.array_equal(short.path, np.column_stack([np.zeros(8, dtype=np.int32), np.arange(8, dtype=np.int32)])))
        self.assertGreater(averse.path_length_m, short.path_length_m + 0.1)
        self.assertLess(averse.accumulated_risk, short.accumulated_risk - 0.1)
        dijkstra = plan_path(traversable, risk, (0, 0), (0, 7), 1.0, 1.0, beta=10.0, heuristic="dijkstra")
        self.assertTrue(costs_agree(averse.objective_cost, dijkstra.objective_cost))

    def test_edge_cost_and_base_cost_beta_five(self) -> None:
        distance = 2.0
        risk_i, risk_j = 0.2, 0.4
        cost = edge_cost(distance, risk_i, risk_j, beta=5.0)
        averaged = edge_cost_from_endpoint_multipliers(
            distance,
            cell_cost_multiplier(risk_i, 5.0),
            cell_cost_multiplier(risk_j, 5.0),
        )
        self.assertTrue(costs_agree(cost, averaged))
        self.assertTrue(costs_agree(cost, distance * (1.0 + 5.0 * 0.5 * (risk_i + risk_j))))
        self.assertTrue(costs_agree(edge_cost(distance, risk_i, risk_j, beta=0.0), distance))
        with self.assertRaises(ValueError):
            edge_cost(distance, risk_i, risk_j, beta=-1.0)

    def test_astar_matches_dijkstra_and_is_deterministic(self) -> None:
        rng = np.random.default_rng(7)
        traversable = rng.random((18, 16)) > 0.2
        traversable[0, 0] = True
        traversable[17, 15] = True
        risk = rng.random((18, 16)) * 0.5
        first = plan_path(traversable, risk, (0, 0), (17, 15), SPACING, SPACING, beta=5.0)
        second = plan_path(traversable, risk, (0, 0), (17, 15), SPACING, SPACING, beta=5.0)
        reference = plan_path(traversable, risk, (0, 0), (17, 15), SPACING, SPACING, beta=5.0, heuristic="dijkstra")
        self.assertTrue(first.success)
        self.assertTrue(np.array_equal(first.path, second.path))
        self.assertEqual(first.expanded, second.expanded)
        self.assertTrue(costs_agree(first.objective_cost, reference.objective_cost))
        self.assertTrue(costs_agree(first.objective_cost, edge_cost_sum(first.path, risk, SPACING, SPACING, 5.0)))
        validation = validate_path(
            first.path, traversable, risk, (0, 0), (17, 15), SPACING, SPACING, 5.0, first.objective_cost, success=True
        )
        self.assertTrue(validation.ok)

    def test_real_training_window_matches_dijkstra_and_base_cost(self) -> None:
        index_path = Path("data/patches/v1/index.jsonl")
        if not index_path.is_file():
            self.skipTest("frozen dataset is not available")
        from planning.patch_loader import filter_index, load_catalog_patch, load_index, load_manifest

        dataset = Path("data/patches/v1")
        manifest = load_manifest(dataset)
        record = filter_index(load_index(dataset), split="train")[0]
        patch = load_catalog_patch(dataset, record, manifest["array_schema"])
        self.assertAlmostEqual(patch.spacing_x_m, SPACING)
        self.assertAlmostEqual(patch.spacing_y_m, SPACING)
        origin = None
        for row in range(0, 220, 6):
            for col in range(0, 220, 6):
                if patch.traversable[row : row + 24, col : col + 24].all():
                    origin = (row, col)
                    break
            if origin is not None:
                break
        self.assertIsNotNone(origin)
        row, col = origin
        window = (slice(row, row + 24), slice(col, col + 24))
        traversable = patch.traversable[window]
        risk = patch.risk[window]
        astar = plan_path(traversable, risk, (0, 0), (23, 23), patch.spacing_x_m, patch.spacing_y_m, beta=5.0)
        dijkstra = plan_path(
            traversable, risk, (0, 0), (23, 23), patch.spacing_x_m, patch.spacing_y_m, beta=5.0, heuristic="dijkstra"
        )
        self.assertTrue(astar.success)
        self.assertTrue(costs_agree(astar.objective_cost, dijkstra.objective_cost, atol=1e-6, rtol=1e-8))
        base = patch.arrays["base_cost"]
        distance = step_distance(0, 1, patch.spacing_x_m, patch.spacing_y_m)
        free = np.argwhere(patch.traversable)
        found = False
        for cell_row, cell_col in free:
            if cell_col + 1 < patch.traversable.shape[1] and patch.traversable[cell_row, cell_col + 1]:
                predicted = edge_cost(
                    distance,
                    float(patch.risk[cell_row, cell_col]),
                    float(patch.risk[cell_row, cell_col + 1]),
                    5.0,
                )
                stored = edge_cost_from_endpoint_multipliers(
                    distance,
                    float(base[cell_row, cell_col]),
                    float(base[cell_row, cell_col + 1]),
                )
                self.assertTrue(math.isclose(predicted, stored, rel_tol=1e-5, abs_tol=1e-5))
                found = True
                break
        self.assertTrue(found)


if __name__ == "__main__":
    unittest.main()
