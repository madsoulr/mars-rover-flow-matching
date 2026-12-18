"""Packaging rules, float32 geometric losses, and CPU checkpoints."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from models.flow_matching import ConditionalFlowMatcher, trajectory_penalties
from training.train import save_checkpoint


class PrecisionTests(unittest.TestCase):
    def test_geometric_penalty_stays_float32_under_autocast(self) -> None:
        path = torch.zeros(1, 16, 2)
        path[:, 1:-1, :] = 1.5
        terrain = torch.zeros(1, 6, 16, 16)
        expert = torch.zeros(1, 16, 2)
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
            terms = trajectory_penalties(path, terrain, expert)
        self.assertEqual(terms["oob"].dtype, torch.float32)
        self.assertGreater(float(terms["oob"]), 0.0)

    def test_saved_checkpoint_tensors_are_on_cpu(self) -> None:
        torch.manual_seed(0)
        model = ConditionalFlowMatcher(sigma=0.1, waypoints=8, local_channels=4, hidden_channels=8, blocks=1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3)
        loss = model.loss(
            torch.randn(1, 6, 8, 8),
            torch.zeros(1, 2),
            torch.ones(1, 2),
            torch.zeros(1, 1),
            torch.zeros(1, 8, 2),
        )
        loss.backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best.pt"
            save_checkpoint(path, model, optimizer, {"epoch": 0, "stage": "pilot", "objective": "flow_matching"})
            blob = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(blob["checkpoint_tensors"], "cpu")
        for tensor in blob["model"].values():
            if torch.is_tensor(tensor):
                self.assertEqual(tensor.device.type, "cpu")
        for state in blob["optimizer"]["state"].values():
            for value in state.values():
                if torch.is_tensor(value):
                    self.assertEqual(value.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
