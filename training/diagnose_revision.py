"""Diagnostics recorded before the direct-velocity revision trains.

Reads the pilot subset and any checkpoint that is still on disk. Does not
use the test split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from models.flow_matching import interior_residual
from training.dataset import ExpertTrajectoryDataset
from training.runtime import load_config
from training.train import filter_rows, prepare, selection

ROOT = Path(__file__).resolve().parents[1]


def _perpendicular_projection(rows: list, stats: dict, limit: int) -> dict[str, float]:
    dataset = ExpertTrajectoryDataset(
        rows[:limit],
        ROOT / "data/patches/v1",
        ROOT / "data/trajectories/v1",
        stats,
        preload=True,
        allow_test=False,
    )
    longitudinal = []
    total = []
    for index in range(len(dataset)):
        sample = dataset[index]
        expert = sample["expert_trajectory"].unsqueeze(0)
        start = sample["start"].unsqueeze(0)
        goal = sample["goal"].unsqueeze(0)
        residual, _reference = interior_residual(expert, start, goal)
        interior = residual[:, 1:-1, :]
        direction = goal - start
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        perpendicular = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        lateral = (interior * perpendicular[:, None, :]).sum(dim=-1, keepdim=True) * perpendicular[:, None, :]
        longitudinal.append(float((interior - lateral).pow(2).mean().sqrt()))
        total.append(float(interior.pow(2).mean().sqrt()))
    return {
        "samples": float(len(dataset)),
        "mean_interior_rms": float(np.mean(total)),
        "mean_longitudinal_rms": float(np.mean(longitudinal)),
        "longitudinal_fraction_of_rms": float(np.mean(longitudinal) / max(np.mean(total), 1e-12)),
    }


def _path_geometry(path: Path) -> dict[str, float] | None:
    archive = path / "figures" / "figure_trajectories.npz"
    if not archive.is_file():
        return None
    with np.load(archive) as data:
        curves = np.asarray(data["trajectories"], dtype=np.float64)
    steps = np.linalg.norm(curves[:, 1:] - curves[:, :-1], axis=-1)
    second = curves[:, 2:] - 2.0 * curves[:, 1:-1] + curves[:, :-2]
    return {
        "curves": float(curves.shape[0]),
        "waypoints": float(curves.shape[1]),
        "mean_segment": float(steps.mean()),
        "max_segment": float(steps.max()),
        "p95_segment": float(np.quantile(steps, 0.95)),
        "mean_second_difference": float(np.linalg.norm(second, axis=-1).mean()),
        "max_second_difference": float(np.linalg.norm(second, axis=-1).max()),
        "mean_first_segment": float(steps[:, 0].mean()),
        "mean_last_segment": float(steps[:, -1].mean()),
    }


def main() -> None:
    config = load_config(ROOT / "configs/flow_matching.yaml")
    records, rows, stats = prepare(config)
    chosen = selection(records, config)
    train_rows = filter_rows(rows, split="train", patch_ids=set(chosen["train_patch_ids"]))
    report = {
        "pilot_v9_checkpoint": str(ROOT / "outputs/flow_matching/pilot_v9/best.pt"),
        "pilot_v9_exists": (ROOT / "outputs/flow_matching/pilot_v9/best.pt").is_file(),
        "lateral_projection": _perpendicular_projection(train_rows, stats, limit=512),
        "existing_generated_paths": _path_geometry(ROOT / "outputs/flow_matching/pilot"),
    }
    manifest = ROOT / "outputs/flow_matching/pilot/best_manifest.json"
    if manifest.is_file():
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        report["on_disk_best_architecture"] = payload.get("architecture")
        report["on_disk_best_validation"] = payload.get("validation")
        report["on_disk_best_epoch"] = payload.get("epoch")
    else:
        report["on_disk_best_architecture"] = None
    destination = ROOT / "outputs/flow_matching/revision_diagnostics.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
