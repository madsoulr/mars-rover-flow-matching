"""Full-data geometry run: frozen normalization, checkpoint interval, and config."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from evaluation.metrics import max_waypoint_error_m
from inference.generate_path import build_model
from models.flow_matching import ConditionalFlowMatcher
from training.dataset import ensure_normalization, training_patch_digest
from training.runtime import load_config
from training.train import train_steps


class _TinyTrajectories(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict:
        return {
            "terrain": torch.zeros(6, 8, 8),
            "start": torch.zeros(2),
            "goal": torch.tensor([0.5, -0.25]),
            "preference": torch.zeros(1),
            "expert_trajectory": torch.zeros(8, 2),
            "patch_id": "patch",
            "pair_id": f"pair-{index}",
        }


class GeometryFullTests(unittest.TestCase):
    def test_max_waypoint_error_is_the_largest_offset(self) -> None:
        expert = np.zeros((4, 2), dtype=np.float64)
        generated = expert.copy()
        generated[2, 0] = 2.0 / 255.0
        error = max_waypoint_error_m(generated, expert, spacing_x_m=1.5, spacing_y_m=1.5)
        self.assertAlmostEqual(error, 1.5, places=6)

    def test_frozen_normalization_is_not_rewritten(self) -> None:
        records = [{"split": "train", "patch_id": "a"}, {"split": "test", "patch_id": "b"}]
        digest, _identifiers = training_patch_digest(records)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frozen = root / "normalization.json"
            frozen.write_text(json.dumps({"training_patch_sha256": digest, "kept": True}), encoding="utf-8")
            before = frozen.read_bytes()
            stats = ensure_normalization(
                {"normalization_path": str(frozen), "output_dir": str(root / "drive"), "terrain_dataset": "missing"},
                records,
            )
            self.assertTrue(stats["kept"])
            self.assertEqual(frozen.read_bytes(), before)
            self.assertFalse((root / "drive" / "normalization.json").exists())

    def test_mismatched_frozen_normalization_raises(self) -> None:
        records = [{"split": "train", "patch_id": "a"}]
        with tempfile.TemporaryDirectory() as directory:
            frozen = Path(directory) / "normalization.json"
            frozen.write_text(json.dumps({"training_patch_sha256": "not-the-digest"}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                ensure_normalization(
                    {"normalization_path": str(frozen), "output_dir": directory, "terrain_dataset": "missing"},
                    records,
                )
            self.assertIn("not-the-digest", frozen.read_text(encoding="utf-8"))

    def test_full_config_keeps_the_geometry_model(self) -> None:
        config = load_config("configs/flow_matching_geometry_aware.yaml")
        self.assertEqual(config["run_name"], "geometry_aware")
        self.assertEqual(config["full_epochs"], 3)
        self.assertEqual(config["learning_rate"], 0.0001)
        self.assertEqual(config["waypoints"], 256)
        self.assertEqual(config["prior"], "correlated")
        self.assertEqual(config["prior_controls"], 16)
        self.assertEqual(config["variant"], "velocity")
        self.assertFalse(config["value_guidance"])
        self.assertEqual(config["value_loss_weight"], 0)
        self.assertFalse(config["preload"])
        self.assertEqual(config["difficult_oversample"], 1)
        self.assertEqual(config["eval_interval_steps"], 1000)
        self.assertEqual(config["early_stop_patience"], 0)
        self.assertEqual(config["clearance_margin_m"], 0.4)
        self.assertEqual(config["init_checkpoint"], "outputs/geometry/best.pt")
        self.assertEqual(config["normalization_path"], "outputs/flow_matching/normalization.json")
        model = build_model(config)
        self.assertIsInstance(model, ConditionalFlowMatcher)
        self.assertEqual(model.waypoints, 256)
        self.assertEqual(model.prior, "correlated")
        self.assertEqual(model.prior_controls, 16)
        self.assertEqual(model.variant, "velocity")
        self.assertFalse(model.value_guidance)
        self.assertEqual(model.value_loss_weight, 0.0)
        self.assertEqual(model.clearance_margin_m, 0.4)
        self.assertFalse(any(name.startswith("value") for name, _parameter in model.named_parameters()))

    def test_validation_hook_runs_every_interval(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=8, local_channels=4, hidden_channels=8, blocks=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4)
        loader = DataLoader(_TinyTrajectories(), batch_size=2)
        calls: list[int] = []

        def hook(step: int, epoch: int, value: float) -> None:
            model.eval()
            calls.append(step)
            self.assertTrue(np.isfinite(value))

        with tempfile.TemporaryDirectory() as directory:
            step, _mean, first = train_steps(
                model,
                loader,
                optimizer,
                torch.device("cpu"),
                "flow_matching",
                1.0,
                Path(directory) / "metrics.jsonl",
                step=0,
                epoch=0,
                max_steps=4,
                log_every=100,
                interval_steps=2,
                interval_hook=hook,
            )
        self.assertEqual(calls, [2, 4])
        self.assertEqual(step, 4)
        self.assertTrue(np.isfinite(first))
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
