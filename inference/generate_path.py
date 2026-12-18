"""Reusable path generation for later visualization, including PyVista.

`generate_path` accepts any start and goal in normalized patch coordinates and
any beta in [0, 30]. It does not clamp, smooth, or reject colliding outputs.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from models.flow_matching import ConditionalFlowMatcher, initial_noise, load_matching_state_dict
from planning.patch_loader import load_index
from planning.trajectory_processing import log_preference, normalize_rc
from training.dataset import PatchBundle, normalize_terrain
from training.runtime import choose_device


def build_model(config: dict[str, Any]) -> ConditionalFlowMatcher:
    return ConditionalFlowMatcher(
        sigma=float(config["sigma"]),
        waypoints=int(config["waypoints"]),
        local_channels=int(config["local_channels"]),
        hidden_channels=int(config["hidden_channels"]),
        blocks=int(config["velocity_blocks"]),
        risk_loss_weight=float(config.get("risk_loss_weight", 0.05)),
        variant=str(config.get("variant", "velocity")),
        obstacle_loss_weight=float(config.get("obstacle_loss_weight", 0.0)),
        oob_loss_weight=float(config.get("oob_loss_weight", 0.0)),
        length_loss_weight=float(config.get("length_loss_weight", 0.0)),
        smoothness_weight=float(config.get("smoothness_weight", 0.0)),
        prior=str(config.get("prior", "independent")),
        prior_controls=int(config.get("prior_controls", 16)),
        preference_rank_weight=float(config.get("preference_rank_weight", 0.0)),
        preference_integrate_steps=int(config.get("preference_integrate_steps", 4)),
        value_guidance=bool(config.get("value_guidance", False)),
        value_loss_weight=float(config.get("value_loss_weight", 0.0)),
        clearance_margin_m=float(config.get("clearance_margin_m", 3.0)),
        pixel_spacing_m=float(config.get("pixel_spacing_m", 1.0105412400975)),
        heatmap_sigma=float(config.get("heatmap_sigma", 0.05)),
    )


def load_checkpoint(path: str | Path, device: Optional[torch.device] = None) -> dict[str, Any]:
    target = torch.device("cpu") if device is None else device
    return torch.load(Path(path), map_location=target, weights_only=False)


class MarsPathGenerator:
    """Loads one checkpoint and generates normalized trajectories."""

    def __init__(self, checkpoint_path: str | Path, terrain_root: str | Path = "data/patches/v1", device: Optional[torch.device] = None) -> None:
        self.device = choose_device() if device is None else torch.device(device)
        self.checkpoint = load_checkpoint(checkpoint_path, torch.device("cpu"))
        self.config = self.checkpoint["config"]
        self.stats = self.checkpoint["normalization"]
        self.objective = self.checkpoint.get("objective", "flow_matching")
        self.model = build_model(self.config)
        load_matching_state_dict(self.model, self.checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()
        self.terrain_root = Path(terrain_root)
        self._splits = {record["patch_id"]: record["split"] for record in load_index(self.terrain_root)}

    def generate_path(
        self,
        terrain: np.ndarray | torch.Tensor,
        start: np.ndarray | torch.Tensor,
        goal: np.ndarray | torch.Tensor,
        beta: float,
        seed: int = 0,
        num_steps: int = 50,
        method: str = "heun",
    ) -> dict[str, Any]:
        """Generate one path.

        terrain is the normalized [6, 256, 256] tensor, or a batch of them.
        start and goal are normalized [2] coordinates. beta is in [0, 30].
        The returned trajectory has exactly those endpoints.
        """
        preference = log_preference(float(beta))
        terrain_tensor = _tensor(terrain, self.device)
        start_tensor = _tensor(start, self.device)
        goal_tensor = _tensor(goal, self.device)
        if terrain_tensor.ndim == 3:
            terrain_tensor = terrain_tensor.unsqueeze(0)
        if start_tensor.ndim == 1:
            start_tensor = start_tensor.unsqueeze(0)
        if goal_tensor.ndim == 1:
            goal_tensor = goal_tensor.unsqueeze(0)
        preference_tensor = terrain_tensor.new_full((terrain_tensor.shape[0], 1), preference)
        started = time.perf_counter()
        with torch.no_grad():
            if self.objective == "residual_regression":
                trajectory = self.model.predict_residual(terrain_tensor, start_tensor, goal_tensor, preference_tensor)
                frames = [trajectory]
            else:
                noise = initial_noise(
                    terrain_tensor.shape[0],
                    self.model.waypoints,
                    self.model.sigma,
                    int(seed),
                    self.device,
                    terrain_tensor.dtype,
                    prior=self.model.prior,
                    controls=self.model.prior_controls,
                )
                trajectory, frames = self.model.generate(
                    terrain_tensor,
                    start_tensor,
                    goal_tensor,
                    preference_tensor,
                    steps=int(num_steps),
                    method=method,
                    noise=noise,
                )
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        output = trajectory.detach().to(dtype=torch.float32, device="cpu").numpy()
        frame_arrays = [frame.detach().to(dtype=torch.float32, device="cpu").numpy() for frame in frames]
        return {
            "trajectory": output[0] if output.shape[0] == 1 else output,
            "frames": [frame[0] if frame.shape[0] == 1 else frame for frame in frame_arrays],
            "preference_log": preference,
            "beta": float(beta),
            "seed": int(seed),
            "num_steps": int(num_steps),
            "method": method,
            "runtime_s": elapsed,
            "endpoint_error_normalized": _endpoint_error(output, start_tensor, goal_tensor),
        }

    def generate_on_patch(
        self,
        patch_id: str,
        start_rc: tuple[int, int],
        goal_rc: tuple[int, int],
        beta: float,
        seed: int = 0,
        num_steps: int = 50,
        method: str = "heun",
    ) -> dict[str, Any]:
        """Select a frozen patch, an arbitrary cell pair, and a continuous beta."""
        from evaluation.metrics import assess_normalized_path

        split = self._splits.get(patch_id)
        if split is None:
            raise KeyError(f"unknown patch {patch_id}")
        bundle = PatchBundle(
            self.terrain_root / split / f"{patch_id}.npz",
            Path("data/trajectories/v1") / split / f"{patch_id}.npz",
            self.stats,
        )
        start = normalize_rc(np.array([start_rc[0]]), np.array([start_rc[1]]), 256, 256)[0]
        goal = normalize_rc(np.array([goal_rc[0]]), np.array([goal_rc[1]]), 256, 256)[0]
        generated = self.generate_path(bundle.terrain, start.astype(np.float32), goal.astype(np.float32), beta, seed, num_steps, method)
        scored = assess_normalized_path(
            np.asarray(generated["trajectory"], dtype=np.float64),
            start_rc,
            goal_rc,
            bundle.risk,
            bundle.obstacle,
            bundle.spacing_x_m,
            bundle.spacing_y_m,
            float(beta),
        )
        generated.update(scored)
        generated["patch_id"] = patch_id
        generated["split"] = split
        generated["start_rc"] = [int(start_rc[0]), int(start_rc[1])]
        generated["goal_rc"] = [int(goal_rc[0]), int(goal_rc[1])]
        return generated


def generate_path(
    model: ConditionalFlowMatcher,
    terrain: np.ndarray | torch.Tensor,
    start: np.ndarray | torch.Tensor,
    goal: np.ndarray | torch.Tensor,
    beta: float,
    seed: int = 0,
    num_steps: int = 50,
    method: str = "heun",
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Functional API. Returns the normalized [256, 2] trajectory."""
    target = choose_device() if device is None else torch.device(device)
    model = model.to(target)
    model.eval()
    preference = log_preference(float(beta))
    terrain_tensor = _tensor(terrain, target)
    start_tensor = _tensor(start, target)
    goal_tensor = _tensor(goal, target)
    if terrain_tensor.ndim == 3:
        terrain_tensor = terrain_tensor.unsqueeze(0)
    if start_tensor.ndim == 1:
        start_tensor = start_tensor.unsqueeze(0)
    if goal_tensor.ndim == 1:
        goal_tensor = goal_tensor.unsqueeze(0)
    preference_tensor = terrain_tensor.new_full((terrain_tensor.shape[0], 1), preference)
    noise = initial_noise(
        terrain_tensor.shape[0],
        model.waypoints,
        model.sigma,
        int(seed),
        target,
        terrain_tensor.dtype,
        prior=getattr(model, "prior", "independent"),
        controls=int(getattr(model, "prior_controls", 16)),
    )
    with torch.no_grad():
        trajectory, _frames = model.generate(
            terrain_tensor,
            start_tensor,
            goal_tensor,
            preference_tensor,
            steps=int(num_steps),
            method=method,
            noise=noise,
        )
    output = trajectory.detach().to(dtype=torch.float32, device="cpu").numpy()
    return output[0]


def _tensor(values: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(values):
        return values.to(device=device, dtype=torch.float32)
    return torch.tensor(np.asarray(values), dtype=torch.float32, device=device)


def _endpoint_error(trajectory: np.ndarray, start: torch.Tensor, goal: torch.Tensor) -> float:
    start_np = start.detach().to(dtype=torch.float32, device="cpu").numpy()
    goal_np = goal.detach().to(dtype=torch.float32, device="cpu").numpy()
    first = np.linalg.norm(trajectory[:, 0, :] - start_np, axis=-1)
    last = np.linalg.norm(trajectory[:, -1, :] - goal_np, axis=-1)
    return float(np.max(np.maximum(first, last)))


def normalized_terrain_from_patch(path: Path, stats: dict[str, Any]) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        return normalize_terrain(
            archive["elevation"],
            archive["slope"],
            archive["roughness"],
            archive["risk"],
            archive["obstacle_mask"],
            archive["feature_valid_mask"],
            stats,
        )
