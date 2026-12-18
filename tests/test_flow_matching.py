"""Flow-matching geometry, coordinates, and frozen-dataset loading."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch

from models.flow_matching import (
    ConditionalFlowMatcher,
    accumulated_risk,
    binary_obstacle_mean,
    initial_noise,
    integrate,
    interior_residual,
    load_matching_state_dict,
    pair_noise_seed,
    preference_difference_loss,
    preference_rank_penalty,
    reconstruct,
    reference_line,
    sample_prior,
    trajectory_penalties,
)
from models.terrain_encoder import TerrainEncoder, sample_local_features
from planning.trajectory_processing import normalize_rc
from training.dataset import (
    CHANNEL_NAMES,
    ExpertTrajectoryDataset,
    PatchBatchSampler,
    Sample,
    complete_pair_keys,
    load_valid_rows,
    normalize_terrain,
    select_split_patches,
)
from training.runtime import load_config

ROOT = Path(__file__).resolve().parents[1]
STATS = {
    "elevation_relative_mean": 0.0,
    "elevation_relative_std": 1.0,
    "slope_mean": 0.0,
    "slope_std": 1.0,
    "roughness_mean": 0.0,
    "roughness_std": 1.0,
}


class FlowMatchingMathTests(unittest.TestCase):
    def test_reference_and_endpoint_residuals(self) -> None:
        start = torch.tensor([[-0.4, 0.2]])
        goal = torch.tensor([[0.6, -0.3]])
        expert = torch.randn(1, 16, 2)
        expert[:, 0] = torch.tensor([9.0, 9.0])
        expert[:, -1] = torch.tensor([-4.0, 3.0])
        residual, reference = interior_residual(expert, start, goal)
        self.assertTrue(torch.equal(residual[:, 0], torch.zeros(1, 2)))
        self.assertTrue(torch.equal(residual[:, -1], torch.zeros(1, 2)))
        self.assertTrue(torch.allclose(reference[:, 0], start))
        self.assertTrue(torch.allclose(reference[:, -1], goal))
        rebuilt = reconstruct(reference, residual[:, 1:-1])
        self.assertTrue(torch.allclose(rebuilt[:, 0], start))
        self.assertTrue(torch.allclose(rebuilt[:, -1], goal))
        self.assertTrue(torch.allclose(rebuilt[:, 1:-1], reference[:, 1:-1] + residual[:, 1:-1]))

    def test_target_velocity_is_the_time_derivative(self) -> None:
        source = torch.randn(4, 6, 2, dtype=torch.float64)
        target = torch.randn(4, 6, 2, dtype=torch.float64)
        time = torch.tensor([[0.2], [0.4], [0.6], [0.8]], dtype=torch.float64)
        state = (1.0 - time[:, :, None]) * source + time[:, :, None] * target
        epsilon = 1e-3
        shifted = (1.0 - (time + epsilon)[:, :, None]) * source + (time + epsilon)[:, :, None] * target
        derivative = (shifted - state) / epsilon
        self.assertTrue(torch.allclose(derivative, target - source, atol=1e-4))

    def test_integrator_reaches_the_target_for_constant_velocity(self) -> None:
        source = torch.randn(2, 5, 2)
        target = torch.randn(2, 5, 2)

        def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            del state, time
            return target - source

        for method in ("euler", "heun"):
            final, saved = integrate(velocity, source.clone(), 8, method)
            self.assertTrue(torch.allclose(final, target, atol=1e-5))
            self.assertTrue(torch.allclose(saved[0.0], source, atol=1e-5))
            self.assertTrue(torch.allclose(saved[0.5], 0.5 * (source + target), atol=1e-5))
            self.assertTrue(torch.allclose(saved[1.0], target, atol=1e-5))

    def test_clean_residual_parameterization_lands_on_the_prediction(self) -> None:
        clean = torch.randn(1, 8, 2) * 0.02
        source = torch.randn(1, 8, 2) * 0.1

        def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            denominator = (1.0 - time).clamp(min=1.0e-4).unsqueeze(-1)
            return (clean - state) / denominator

        final, _saved = integrate(velocity, source.clone(), 20, "euler")
        self.assertTrue(torch.allclose(final, clean, atol=1e-4))

    def test_heun_lands_on_the_clean_residual_without_evaluating_t_equals_one(self) -> None:
        clean = torch.randn(1, 8, 2, dtype=torch.float64) * 0.02
        source = torch.randn(1, 8, 2, dtype=torch.float64) * 0.1
        queried = []

        def velocity(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            queried.append(float(time.max()))
            self.assertLess(float(time.max()), 1.0)
            return (clean - state) / (1.0 - time).unsqueeze(-1)

        final, saved = integrate(velocity, source.clone(), 20, "heun")
        self.assertTrue(torch.isfinite(final).all())
        self.assertTrue(torch.allclose(final, clean, atol=1e-8))
        self.assertTrue(torch.allclose(saved[1.0], clean, atol=1e-8))
        self.assertLess(max(queried), 1.0)
        self.assertGreater(len(queried), 20)

    def test_same_seed_repeats_the_prior(self) -> None:
        first = initial_noise(2, 16, 0.1, 7, torch.device("cpu"), torch.float32)
        second = initial_noise(2, 16, 0.1, 7, torch.device("cpu"), torch.float32)
        self.assertTrue(torch.equal(first, second))
        self.assertAlmostEqual(float(first.std()), 0.1, delta=0.05)


class CoordinateTests(unittest.TestCase):
    def test_grid_sample_uses_negated_y_and_corner_centers(self) -> None:
        image = torch.zeros(1, 1, 4, 4)
        image[0, 0, 0, 0] = 1.0
        image[0, 0, 0, -1] = 2.0
        image[0, 0, -1, 0] = 3.0
        image[0, 0, -1, -1] = 4.0
        # Stored coordinates: x right, y up. Row 0 is north, so y = +1.
        points = torch.tensor([[[-1.0, 1.0], [1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]]])
        features, inside = sample_local_features(image, points)
        self.assertTrue(torch.allclose(features.view(-1), torch.tensor([1.0, 2.0, 3.0, 4.0])))
        self.assertTrue(torch.equal(inside.view(-1), torch.ones(4)))

    def test_downsampled_map_keeps_full_resolution_coordinates(self) -> None:
        columns = torch.arange(32, dtype=torch.float32).view(1, 1, 1, 32).expand(1, 1, 32, 32).contiguous()
        column = 10
        row = 6
        normalized = normalize_rc(np.array([row]), np.array([column]), 32, 32)[0]
        features, inside = sample_local_features(columns, torch.tensor(normalized, dtype=torch.float32).view(1, 1, 2))
        self.assertAlmostEqual(float(features), float(column), places=4)
        self.assertEqual(float(inside), 1.0)
        outside, flag = sample_local_features(columns, torch.tensor([[[1.5, 0.0]]]))
        self.assertEqual(float(flag), 0.0)
        self.assertEqual(float(outside), 0.0)

    def test_encoder_preserves_spatial_size(self) -> None:
        encoder = TerrainEncoder(width=8)
        local, global_features = encoder(torch.zeros(2, 6, 32, 32))
        self.assertEqual(tuple(local.shape), (2, 8, 32, 32))
        self.assertEqual(tuple(global_features.shape), (2, 128))


class NetworkTests(unittest.TestCase):
    def test_generation_shape_and_exact_endpoints(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=16, local_channels=8, hidden_channels=32, blocks=1)
        terrain = torch.randn(2, 6, 32, 32)
        start = torch.tensor([[-0.2, 0.4], [0.1, -0.3]])
        goal = torch.tensor([[0.5, -0.2], [-0.4, 0.6]])
        preference = torch.tensor([[0.2], [0.8]])
        noise = torch.randn(2, 14, 2) * 0.1
        model.eval()
        trajectory, frames = model.generate(terrain, start, goal, preference, steps=4, method="heun", noise=noise)
        self.assertEqual(tuple(trajectory.shape), (2, 16, 2))
        self.assertEqual(len(frames), 5)
        self.assertTrue(torch.allclose(trajectory[:, 0], start, atol=1e-6))
        self.assertTrue(torch.allclose(trajectory[:, -1], goal, atol=1e-6))
        loss = model.loss(terrain, start, goal, preference, trajectory.detach())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        encoder_grad = sum(float(parameter.grad.abs().sum()) for parameter in model.encoder.parameters() if parameter.grad is not None)
        self.assertGreater(encoder_grad, 0.0)
        self.assertGreater(float(model.velocity_net.output.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(model.velocity_net.lateral)
        self.assertEqual(int(model.velocity_net.output.out_channels), 2)

    def test_clean_residual_depends_on_state_and_time(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=16, local_channels=8, hidden_channels=32, blocks=1)
        model.eval()
        terrain = torch.randn(2, 6, 32, 32)
        start = torch.tensor([[-0.2, 0.4], [0.1, -0.3]])
        goal = torch.tensor([[0.5, -0.2], [-0.4, 0.6]])
        preference = torch.tensor([[0.2], [0.8]])
        reference = reference_line(start, goal, 16)
        encoded = model.encode(terrain)
        state = torch.randn(2, 14, 2) * 0.05
        early = torch.full((2, 1), 0.2)
        late = torch.full((2, 1), 0.7)
        first = model.clean_residual(state, reference, encoded, start, goal, preference, early)
        second = model.clean_residual(state, reference, encoded, start, goal, preference, late)
        shifted = model.clean_residual(state + 0.05, reference, encoded, start, goal, preference, early)
        self.assertEqual(tuple(encoded[0].shape), (2, 14, 32, 32))
        self.assertEqual(tuple(encoded[1].shape), (2, 128))
        self.assertFalse(torch.allclose(first, second, atol=1e-6))
        self.assertFalse(torch.allclose(first, shifted, atol=1e-6))
        self.assertEqual(tuple(first.shape), (2, 14, 2))

    def test_preference_conditions_the_main_residual(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=16, local_channels=8, hidden_channels=32, blocks=1)
        model.eval()
        probe_channels = model.velocity_net.raw_channels
        expected_channels = (
            2 + 2 + 1 + (8 + 6 + 1) + len(model.velocity_net.probe_offsets) * (probe_channels + 1)
            + 128 + 2 + 2 + 1 + 32
        )
        self.assertEqual(model.velocity_net.input.in_channels, expected_channels)
        self.assertIsNone(model.velocity_net.lateral)
        terrain = torch.randn(2, 6, 32, 32)
        start = torch.tensor([[-0.2, 0.4], [0.1, -0.3]])
        goal = torch.tensor([[0.5, -0.2], [-0.4, 0.6]])
        reference = reference_line(start, goal, 16)
        encoded = model.encode(terrain)
        state = torch.randn(2, 14, 2) * 0.05
        time = torch.full((2, 1), 0.4)
        low = model.clean_residual(state, reference, encoded, start, goal, torch.zeros(2, 1), time)
        high = model.clean_residual(state, reference, encoded, start, goal, torch.ones(2, 1), time)
        self.assertTrue(torch.isfinite(low).all())
        self.assertTrue(torch.isfinite(high).all())
        self.assertFalse(torch.allclose(low, high, atol=1e-6))

    def test_lateral_baseline_has_no_along_track_component(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(
            sigma=0.1, waypoints=16, local_channels=8, hidden_channels=32, blocks=1, variant="lateral"
        )
        model.eval()
        terrain = torch.randn(2, 6, 32, 32)
        start = torch.tensor([[-0.2, 0.4], [0.1, -0.3]])
        goal = torch.tensor([[0.5, -0.2], [-0.4, 0.6]])
        preference = torch.zeros(2, 1)
        reference = reference_line(start, goal, 16)
        encoded = model.encode(terrain)
        state = torch.randn(2, 14, 2) * 0.05
        predicted = model.clean_residual(state, reference, encoded, start, goal, preference, torch.full((2, 1), 0.3))
        direction = goal - start
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
        along_track = (predicted.detach() * direction[:, None, :]).sum(dim=-1).abs().max()
        self.assertLess(float(along_track), 1.0e-4)

    def test_correlated_prior_is_smoother_and_shared_by_seed(self) -> None:
        torch.manual_seed(0)
        independent = sample_prior(16, 64, 0.1, "independent", 8, device=torch.device("cpu"), dtype=torch.float32)
        correlated = sample_prior(16, 64, 0.1, "correlated", 8, device=torch.device("cpu"), dtype=torch.float32)
        independent_second = (independent[:, 2:] - 2 * independent[:, 1:-1] + independent[:, :-2]).pow(2).mean()
        correlated_second = (correlated[:, 2:] - 2 * correlated[:, 1:-1] + correlated[:, :-2]).pow(2).mean()
        self.assertLess(float(correlated_second), float(independent_second))
        first = initial_noise(1, 32, 0.1, 5, torch.device("cpu"), torch.float32, prior="correlated", controls=8)
        second = initial_noise(1, 32, 0.1, 5, torch.device("cpu"), torch.float32, prior="correlated", controls=8)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(pair_noise_seed(3, "patch", "pair"), pair_noise_seed(3, "patch", "pair"))
        self.assertNotEqual(pair_noise_seed(3, "patch", "pair"), pair_noise_seed(3, "patch", "other"))

    def test_geometry_weights_scale_the_normalized_terms(self) -> None:
        model = ConditionalFlowMatcher(
            waypoints=16, local_channels=4, hidden_channels=8, blocks=1, oob_loss_weight=0.5
        )
        reference = torch.zeros(1, 16, 2)
        terminal = torch.full((1, 14, 2), 2.0)
        terrain = torch.zeros(1, 6, 8, 8)
        expert = torch.zeros(1, 16, 2)
        terms = model._geometric_terms(terminal, reference, terrain, expert)
        self.assertGreater(float(terms["oob"]), 0.0)
        self.assertAlmostEqual(float(terms["weighted_oob"]), 0.5 * float(terms["oob_normalized"]), places=5)
        self.assertEqual(terms["oob"].dtype, torch.float32)

    def test_out_of_bounds_path_receives_a_positive_penalty(self) -> None:
        path = torch.zeros(1, 256, 2)
        path[:, 1:-1, :] = 3.0
        terrain = torch.zeros(1, 6, 32, 32)
        expert = torch.zeros(1, 256, 2)
        terms = trajectory_penalties(path, terrain, expert)
        self.assertGreater(float(terms["oob"]), 0.0)
        model = ConditionalFlowMatcher(waypoints=256, local_channels=4, hidden_channels=16, blocks=1)
        reference = reference_line(torch.zeros(1, 2), torch.zeros(1, 2), 256)
        clean = torch.full((1, 254, 2), 3.0)
        imitation = model._risk_imitation(clean, reference, terrain, expert)
        self.assertEqual(float(imitation), 0.0)

    def test_direct_velocity_matches_r1_minus_r0_and_can_sample_t_near_one(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(waypoints=16, local_channels=4, hidden_channels=16, blocks=1)
        expert = torch.randn(8, 16, 2) * 0.02
        start = expert[:, 0].clone()
        goal = expert[:, -1].clone()
        state, target, time, _reference, _noise = model.flow_batch(expert, start, goal)
        largest = float(time.max())
        for _ in range(20):
            state, target, time, _reference, _noise = model.flow_batch(expert, start, goal)
            largest = max(largest, float(time.max()))
        self.assertGreater(largest, 0.9)
        residual, _reference = interior_residual(expert, start, goal)
        recovered = model.terminal_residual(state, target, time)
        self.assertTrue(torch.allclose(recovered, residual[:, 1:-1, :], atol=1e-5))

    def test_encoder_parameters_change_during_an_optimizer_step(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(waypoints=16, local_channels=4, hidden_channels=16, blocks=1)
        terrain = torch.randn(2, 6, 16, 16)
        start = torch.tensor([[-0.2, 0.2], [0.1, -0.1]])
        goal = torch.tensor([[0.4, -0.2], [-0.3, 0.5]])
        preference = torch.tensor([[0.1], [0.9]])
        expert = reference_line(start, goal, 16) + 0.01 * torch.randn(2, 16, 2)
        expert[:, 0] = start
        expert[:, -1] = goal
        before = model.encoder.stem[0].weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-2)
        loss = model.loss(terrain, start, goal, preference, expert)
        loss.backward()
        self.assertGreater(float(model.encoder.stem[0].weight.grad.abs().sum()), 0.0)
        optimizer.step()
        self.assertFalse(torch.allclose(before, model.encoder.stem[0].weight))

    def test_both_integrators_keep_endpoints_and_stay_finite(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=16, local_channels=8, hidden_channels=32, blocks=1)
        model.eval()
        terrain = torch.randn(2, 6, 32, 32)
        start = torch.tensor([[-0.2, 0.4], [0.1, -0.3]])
        goal = torch.tensor([[0.5, -0.2], [-0.4, 0.6]])
        preference = torch.tensor([[0.0], [1.0]])
        noise = torch.randn(2, 14, 2) * 0.1
        for method in ("euler", "heun"):
            trajectory, frames = model.generate(
                terrain, start, goal, preference, steps=5, method=method, noise=noise.clone()
            )
            self.assertTrue(torch.isfinite(trajectory).all())
            self.assertTrue(all(torch.isfinite(frame).all() for frame in frames))
            self.assertTrue(torch.allclose(trajectory[:, 0], start, atol=1e-6))
            self.assertTrue(torch.allclose(trajectory[:, -1], goal, atol=1e-6))


class DatasetTests(unittest.TestCase):
    def test_invalid_continuous_values_become_zero(self) -> None:
        elevation = np.array([[1.0, np.nan], [3.0, 5.0]], dtype=np.float64)
        slope = np.array([[10.0, 4.0], [np.nan, 2.0]], dtype=np.float64)
        roughness = np.array([[0.2, 0.4], [0.6, np.nan]], dtype=np.float64)
        risk = np.array([[0.25, np.nan], [1.5, 0.5]], dtype=np.float64)
        obstacle = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        valid = np.array([[1, 0], [0, 1]], dtype=np.uint8)
        stacked = normalize_terrain(elevation, slope, roughness, risk, obstacle, valid, STATS)
        self.assertEqual(stacked.shape, (6, 2, 2))
        self.assertTrue(np.isfinite(stacked).all())
        self.assertTrue(np.all(stacked[1:, 0, 1] == 0.0) or np.all(stacked[:4, 0, 1] == 0.0))
        self.assertEqual(stacked[3, 0, 0], np.float32(0.25))
        self.assertEqual(stacked[3, 1, 1], np.float32(0.5))
        self.assertEqual(stacked[3, 0, 1], np.float32(0.0))
        self.assertTrue(np.all(stacked[4] == obstacle))
        self.assertTrue(np.all(stacked[5] == valid))
        self.assertEqual(list(CHANNEL_NAMES)[3], "risk")

    def test_relative_elevation_removes_the_patch_mean(self) -> None:
        elevation = np.array([[10.0, 12.0], [14.0, 100.0]], dtype=np.float64)
        valid = np.array([[1, 1], [1, 0]], dtype=np.uint8)
        zeros = np.zeros((2, 2))
        stacked = normalize_terrain(elevation, zeros, zeros, zeros, valid, valid, STATS)
        # Valid elevations 10, 12, 14 have mean 12. Relative values are -2, 0, 2.
        self.assertAlmostEqual(float(stacked[0, 0, 0]), -2.0, places=5)
        self.assertAlmostEqual(float(stacked[0, 0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(stacked[0, 1, 0]), 2.0, places=5)
        self.assertEqual(float(stacked[0, 1, 1]), 0.0)

    def test_test_split_is_refused(self) -> None:
        row = Sample("test", "r00000_c00000", "p00", 0, 0, 0.0, 0.0, "short", "low_contrast")
        with self.assertRaises(RuntimeError):
            ExpertTrajectoryDataset([row], ROOT / "data/patches/v1", ROOT / "data/trajectories/v1", STATS)

    def test_frozen_index_counts_and_one_real_sample(self) -> None:
        rows = load_valid_rows(ROOT / "data/trajectories/v1/index.jsonl")
        counts = {}
        for row in rows:
            counts[row.split] = counts.get(row.split, 0) + 1
        self.assertEqual(counts, {"train": 223430, "val": 44240, "test": 33320})
        groups = complete_pair_keys(rows)
        self.assertEqual(sum(key[0] == "train" for key in groups), 31917)
        self.assertEqual(sum(key[0] == "val" for key in groups), 6320)
        train_row = next(row for row in rows if row.split == "train")
        dataset = ExpertTrajectoryDataset(
            [train_row],
            ROOT / "data/patches/v1",
            ROOT / "data/trajectories/v1",
            STATS,
            preload=True,
        )
        sample = dataset[0]
        self.assertEqual(tuple(sample["terrain"].shape), (6, 256, 256))
        self.assertEqual(tuple(sample["expert_trajectory"].shape), (256, 2))
        self.assertEqual(tuple(sample["start"].shape), (2,))
        self.assertEqual(tuple(sample["preference"].shape), (1,))
        self.assertTrue(torch.isfinite(sample["terrain"]).all())
        self.assertTrue(torch.isfinite(sample["expert_trajectory"]).all())
        self.assertTrue(torch.all((sample["terrain"][4:] == 0) | (sample["terrain"][4:] == 1)))
        residual, _reference = interior_residual(sample["expert_trajectory"].unsqueeze(0), sample["start"].unsqueeze(0), sample["goal"].unsqueeze(0))
        self.assertTrue(torch.allclose(residual[:, 0], torch.zeros(1, 2)))
        self.assertTrue(torch.allclose(residual[:, -1], torch.zeros(1, 2)))
        config = load_config(ROOT / "configs/flow_matching.yaml")
        from planning.patch_loader import load_index

        records = load_index(ROOT / "data/patches/v1")
        selected = select_split_patches(
            records,
            "train",
            config["pilot_patch_counts"],
            int(config["seed"]),
            float(config["risk_contrast_low_below"]),
            float(config["risk_contrast_high_above"]),
        )
        self.assertEqual(len(selected), 150)
        self.assertTrue(all(record["split"] == "train" for record in selected))
        self.assertEqual(len({record["patch_id"] for record in selected}), 150)


class TerrainHierarchyTests(unittest.TestCase):
    def test_zero_hierarchy_ignores_the_coarse_maps(self) -> None:
        torch.manual_seed(0)
        encoder = TerrainEncoder(width=8)
        terrain = torch.randn(1, 6, 16, 16)
        before, _global = encoder(terrain)
        with torch.no_grad():
            for parameter in encoder.levels.parameters():
                parameter.normal_()
        after, _global = encoder(terrain)
        self.assertTrue(torch.equal(encoder.hierarchy.weight, torch.zeros_like(encoder.hierarchy.weight)))
        self.assertTrue(torch.allclose(before, after))
        self.assertEqual(tuple(after.shape), (1, 8, 16, 16))

    def test_old_checkpoint_matches_until_the_hierarchy_learns(self) -> None:
        torch.manual_seed(1)
        trained = ConditionalFlowMatcher(waypoints=8, local_channels=4, hidden_channels=8, blocks=1)
        state = {key: value for key, value in trained.state_dict().items() if not key.startswith(("encoder.levels.", "encoder.hierarchy."))}
        fresh = ConditionalFlowMatcher(waypoints=8, local_channels=4, hidden_channels=8, blocks=1)
        missing = load_matching_state_dict(fresh, state)
        self.assertTrue(missing)
        terrain = torch.randn(1, 6, 16, 16)
        self.assertTrue(torch.allclose(trained.encoder(terrain)[0], fresh.encoder(terrain)[0]))


class ObstacleGradientTests(unittest.TestCase):
    def test_a_segment_crossing_a_blocked_cell_has_a_gradient(self) -> None:
        height = 8
        row = 3
        column = 3
        spacing = 2.0 / (height - 1)
        center_x = 2.0 * column / (height - 1) - 1.0
        center_y = 1.0 - 2.0 * row / (height - 1)
        left = center_x - 2.0 * spacing
        right = center_x + 2.0 * spacing
        terrain = torch.zeros(1, 6, height, height)
        terrain[0, 5] = 1.0
        terrain[0, 4, row, column] = 1.0
        path = torch.tensor(
            [[[left, center_y], [right, center_y], [right, center_y]]],
            dtype=torch.float32,
            requires_grad=True,
        )
        expert = torch.zeros_like(path)
        crossing = trajectory_penalties(path, terrain, expert)
        free = torch.tensor([[[left, center_y], [left, center_y], [left, center_y]]], dtype=torch.float32)
        stayed = trajectory_penalties(free, terrain, expert)
        self.assertGreater(float(crossing["obstacle"]), float(stayed["obstacle"]))
        self.assertGreater(float(crossing["obstacle"]), 0.05)
        crossing["obstacle"].backward()
        self.assertIsNotNone(path.grad)
        self.assertGreater(float(path.grad.abs().sum()), 0.0)

    def test_clearance_has_a_gradient_where_the_binary_mask_is_flat(self) -> None:
        height = 16
        terrain = torch.zeros(1, 6, height, height)
        terrain[0, 5] = 1.0
        terrain[0, 4, 4:12, 4:12] = 1.0
        point = torch.tensor(normalize_rc(np.array([6.0]), np.array([5.0]), height, height), dtype=torch.float32)
        binary_point = point.view(1, 1, 2).detach().clone().requires_grad_(True)
        binary = binary_obstacle_mean(binary_point, terrain)
        binary.backward()
        self.assertGreater(float(binary), 0.99)
        self.assertLess(float(binary_point.grad.abs().sum()), 1.0e-6)
        path = point.view(1, 1, 2).repeat(1, 3, 1).detach().clone().requires_grad_(True)
        clearance = trajectory_penalties(path, terrain, torch.zeros_like(path))["clearance"]
        clearance.backward()
        self.assertGreater(float(clearance), 0.0)
        self.assertIsNotNone(path.grad)
        self.assertGreater(float(path.grad.abs().sum()), 1.0e-4)

    def test_out_of_bounds_samples_are_high_risk(self) -> None:
        terrain = torch.zeros(1, 6, 8, 8)
        terrain[0, 5] = 1.0
        inside = torch.zeros(1, 3, 2)
        inside[0, 1, 0] = 0.2
        inside[0, 2, 0] = 0.4
        outside = torch.tensor([[[1.5, -0.2], [1.7, 0.1], [1.9, 0.4]]], dtype=torch.float32)
        self.assertGreater(float(accumulated_risk(outside, terrain)), float(accumulated_risk(inside, terrain)) + 0.1)

    def test_preference_difference_penalizes_a_flat_risk_curve(self) -> None:
        preference = torch.tensor([0.1, 0.9])
        expert_risk = torch.tensor([4.0, 1.0])
        expert_length = torch.tensor([1.0, 1.4])
        flat = preference_difference_loss(torch.tensor([3.0, 3.0]), torch.tensor([1.2, 1.2]), expert_risk, expert_length, preference)
        matched = preference_difference_loss(expert_risk, expert_length, expert_risk, expert_length, preference)
        self.assertGreater(float(flat), 0.0)
        self.assertAlmostEqual(float(matched), 0.0, places=6)


class PreferenceRankTests(unittest.TestCase):
    def test_penalty_is_zero_when_risk_falls_and_positive_when_it_rises(self) -> None:
        preference = torch.tensor([0.2, 0.8])
        falling = preference_rank_penalty(torch.tensor([4.0, 1.0]), preference)
        rising = preference_rank_penalty(torch.tensor([1.0, 4.0], requires_grad=True), preference)
        self.assertEqual(float(falling), 0.0)
        self.assertGreater(float(rising), 0.0)
        rising.backward()

    def test_shared_noise_rank_reaches_the_velocity_weights(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(
            waypoints=8,
            local_channels=4,
            hidden_channels=8,
            blocks=1,
            preference_rank_weight=1.0,
            prior="correlated",
            prior_controls=4,
        )
        terrain = torch.zeros(2, 6, 16, 16)
        terrain[:, 3, :, 8:] = 1.0
        start = torch.tensor([[-0.4, 0.0], [-0.4, 0.0]])
        goal = torch.tensor([[0.4, 0.0], [0.4, 0.0]])
        preference = torch.tensor([[0.1], [0.9]])
        expert = reference_line(start, goal, 8)
        original = model.velocity

        def biased(residual, reference, encoded, start_xy, goal_xy, pref, time):
            base = original(residual, reference, encoded, start_xy, goal_xy, pref, time)
            return base + pref.view(-1, 1, 1) * residual.new_tensor([0.8, 0.0])

        model.velocity = biased
        loss = model.loss(
            terrain, start, goal, preference, expert, patch_id=["patch", "patch"], pair_id=["pair", "pair"]
        )
        self.assertGreater(float(model.last_loss_parts["preference_rank"]), 0.0)
        loss.backward()
        self.assertGreater(float(model.velocity_net.output.weight.grad.abs().sum()), 0.0)


class SamplingAndMarkerTests(unittest.TestCase):
    def test_high_contrast_pairs_are_repeated_without_splitting_betas(self) -> None:
        betas = (0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0)
        rows = []
        for difficulty, patch in (("low_contrast", "easy"), ("high_contrast", "hard")):
            for pair in ("p0", "p1"):
                for beta_index, beta in enumerate(betas):
                    rows.append(Sample("train", patch, pair, 0, beta_index, beta, 0.0, "long", difficulty))
        sampler = PatchBatchSampler(rows, batch_size=14, seed=0, difficult_oversample=3, preference_groups=True)
        drawn = [batch for batch in sampler]
        hard = 0
        easy = 0
        for batch in drawn:
            self.assertLessEqual(len(batch), 14)
            keys = {(rows[index].patch_id, rows[index].pair_id) for index in batch}
            for key in keys:
                members = [index for index in batch if (rows[index].patch_id, rows[index].pair_id) == key]
                self.assertEqual(len(members) % 7, 0)
                self.assertEqual({rows[index].beta_index for index in members}, set(range(7)))
            hard += sum(1 for index in batch if rows[index].patch_id == "hard")
            easy += sum(1 for index in batch if rows[index].patch_id == "easy")
        self.assertEqual(hard, 3 * easy)
        self.assertEqual(easy, 2 * 7)

    def test_endpoint_marker_uses_the_polyline_conversion(self) -> None:
        from evaluation.preview import endpoint_markers, project_rc
        from planning.patch_loader import pixel_center_coordinates

        transform = [1.0, 0.0, 100.0, 0.0, -1.0, 500.0]
        start_rc = np.array([[10, 20]], dtype=np.int32)
        goal_rc = np.array([[40, 80]], dtype=np.int32)
        start = normalize_rc(start_rc[:, 0], start_rc[:, 1], 256, 256)[0]
        goal = normalize_rc(goal_rc[:, 0], goal_rc[:, 1], 256, 256)[0]
        marker_start, marker_goal = endpoint_markers(start, goal, transform)
        self.assertTrue(np.allclose(marker_start, project_rc(start_rc, transform)[0]))
        self.assertTrue(np.allclose(marker_goal, project_rc(goal_rc, transform)[0]))
        east, north = pixel_center_coordinates(np.array([10.0]), np.array([20.0]), transform)
        self.assertAlmostEqual(float(marker_start[0]), float(east[0]))
        self.assertAlmostEqual(float(marker_start[1]), float(north[0]))
        corner_east = 100.0 + 1.0 * 20.0
        self.assertAlmostEqual(float(marker_start[0]), corner_east + 0.5)


if __name__ == "__main__":
    unittest.main()
