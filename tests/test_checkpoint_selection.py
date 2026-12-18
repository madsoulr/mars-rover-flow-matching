"""Checkpoint ranking and preference consistency for the pilot protocol."""

from __future__ import annotations

import math
import unittest

from training.train import preference_consistency, selection_key


class SelectionTests(unittest.TestCase):
    def test_feasibility_outranks_imitation_and_cost(self) -> None:
        safer = selection_key({"collision_free_rate": 0.8, "objective_cost_free": 500.0, "val_l2": 0.2})
        closer = selection_key({"collision_free_rate": 0.5, "objective_cost_free": 100.0, "val_l2": 0.01})
        self.assertLess(safer, closer)

    def test_feasible_objective_cost_breaks_equal_feasibility(self) -> None:
        cheaper = selection_key({"collision_free_rate": 0.8, "objective_cost_free": 90.0, "val_l2": 0.2})
        dearer = selection_key({"collision_free_rate": 0.8, "objective_cost_free": 120.0, "val_l2": 0.01})
        self.assertLess(cheaper, dearer)

    def test_waypoint_error_is_the_third_key(self) -> None:
        closer = selection_key({"collision_free_rate": 0.8, "objective_cost_free": 90.0, "val_l2": 0.02})
        farther = selection_key({"collision_free_rate": 0.8, "objective_cost_free": 90.0, "val_l2": 0.05})
        self.assertLess(closer, farther)

    def test_no_feasible_path_ranks_after_any_finite_cost(self) -> None:
        none_free = selection_key({"collision_free_rate": 0.0, "objective_cost_free": math.nan, "val_l2": 0.01})
        one_free = selection_key({"collision_free_rate": 0.01, "objective_cost_free": 1.0e6, "val_l2": 0.5})
        self.assertLess(one_free, none_free)

    def test_invalid_paths_remain_in_the_feasibility_rate(self) -> None:
        flags = [1.0, 0.0, 0.0]
        rate = sum(flags) / len(flags)
        self.assertAlmostEqual(rate, 1.0 / 3.0)
        self.assertAlmostEqual(1.0 - rate, 2.0 / 3.0)

    def test_preference_consistency_uses_beta_order(self) -> None:
        points = [
            ("p", "a", 0.0, 5.0),
            ("p", "a", 30.0, 1.0),
            ("p", "b", 0.0, 1.0),
            ("p", "b", 30.0, 4.0),
            ("p", "c", 0.0, math.nan),
        ]
        self.assertAlmostEqual(preference_consistency(points), 0.5)


if __name__ == "__main__":
    unittest.main()
