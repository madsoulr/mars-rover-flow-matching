"""Draw figures from a finished best.pt without training.

The checkpoint file is only read. Figures go to a separate directory.
Validation rows recorded in the checkpoint are used. The test split is refused.
The model is built from the checkpoint config, including its noise prior.

Colab, after overlaying code_update.zip:

    python -m training.visualize_checkpoint \\
      --checkpoint /content/drive/MyDrive/MarsFM/outputs/geometry/best.pt \\
      --output /content/drive/MyDrive/MarsFM/outputs/geometry/figures_best
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.figures import beta_color, save_map_grid
from evaluation.preview import (
    _extent,
    _score_curve,
    conditioning_distances,
    endpoint_markers,
    figure_caption,
    generate_index,
    project_normalized,
    render_examples,
)
from inference.generate_path import build_model
from models.flow_matching import initial_noise, load_matching_state_dict, pair_noise_seed
from training.dataset import assert_manifests, filter_rows, load_valid_rows
from training.runtime import choose_device
from training.train import dataset_for


def _history(checkpoint: Path) -> list[dict[str, Any]]:
    log_path = checkpoint.parent / "metrics.jsonl"
    if not log_path.is_file():
        return []
    rows = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _validation_rows(config: dict[str, Any], blob: dict[str, Any]) -> list:
    assert_manifests(config)
    rows = load_valid_rows(Path(config["trajectory_dataset"]) / "index.jsonl")
    patch_ids = blob.get("val_patch_ids")
    if patch_ids:
        selected = filter_rows(rows, split="val", patch_ids=set(patch_ids))
    else:
        selected = filter_rows(rows, split="val")
    if any(row.split != "val" for row in selected):
        raise RuntimeError("figure generation received a non-validation row")
    if not selected:
        raise RuntimeError("the checkpoint has no validation rows to draw")
    return selected


def _pair_indices(dataset: Any, patch_id: str, pair_id: str) -> list[int]:
    return [
        index
        for index, row in enumerate(dataset.rows)
        if row.patch_id == patch_id and row.pair_id == pair_id
    ]


@torch.no_grad()
def _write_ablation(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    indices: list[int],
    output_dir: Path,
    seed: int,
    steps: int,
    method: str,
    caption: str,
) -> dict[str, Any]:
    """Zero and spatially rolled terrain, same noise, on one preference pair."""
    output_dir.mkdir(parents=True, exist_ok=True)
    per_beta = []
    figure_index = min(indices, key=lambda index: abs(float(dataset.rows[index].beta) - 10.0))
    item = dataset[figure_index]
    bundle = dataset.bundle(item["split"], item["patch_id"])
    terrain = item["terrain"].unsqueeze(0).to(device)
    start = item["start"].unsqueeze(0).to(device)
    goal = item["goal"].unsqueeze(0).to(device)
    preference = item["preference"].unsqueeze(0).to(device)
    noise = initial_noise(
        1,
        model.waypoints,
        model.sigma,
        pair_noise_seed(int(seed), str(item["patch_id"]), str(item["pair_id"])),
        device,
        terrain.dtype,
        prior=getattr(model, "prior", "independent"),
        controls=int(getattr(model, "prior_controls", 16)),
    )
    shift = (max(terrain.shape[-2] // 2, 1), max(terrain.shape[-1] // 2, 1))
    fields = {
        "real terrain": terrain,
        "zero terrain": torch.zeros_like(terrain),
        "shuffled terrain": torch.roll(terrain, shifts=shift, dims=(-2, -1)),
    }
    panels = []
    for name, field in fields.items():
        trajectory, _frames = model.generate(
            field, start, goal, preference, steps=int(steps), method=method, noise=noise
        )
        curve = trajectory[0].detach().to(dtype=torch.float32, device="cpu").numpy()
        panels.append(
            {
                "title": name,
                "polylines": [
                    {"xy": project_normalized(item["expert_trajectory"].numpy(), bundle.transform), "color": "#4c78a8", "linewidth": 1.4, "label": "Expert"},
                    {"xy": project_normalized(curve, bundle.transform), "color": "#e45756", "linewidth": 2.0, "label": "Generated"},
                ],
            }
        )
        del raw
    start_xy, goal_xy = endpoint_markers(item["start"].numpy(), item["goal"].numpy(), bundle.transform)
    save_map_grid(
        output_dir / "terrain_ablation.png",
        bundle.risk,
        _extent(bundle),
        panels,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Risk",
        title=f"{caption} | terrain ablation beta {float(item['beta']):g}",
        start_xy=start_xy,
        goal_xy=goal_xy,
    )
    for index in indices:
        sample = dataset[index]
        distances = conditioning_distances(
            model,
            sample["terrain"].unsqueeze(0).to(device),
            sample["start"].unsqueeze(0).to(device),
            sample["goal"].unsqueeze(0).to(device),
            sample["preference"].unsqueeze(0).to(device),
            noise,
            steps,
            method,
        )
        per_beta.append({"beta": float(sample["beta"]), **distances})
    report = {
        "patch_id": item["patch_id"],
        "pair_id": item["pair_id"],
        "caption": caption,
        "zero_mean_waypoint_l2": float(np.mean([row["zero_mean_waypoint_l2"] for row in per_beta])),
        "shuffled_mean_waypoint_l2": float(np.mean([row["shuffled_mean_waypoint_l2"] for row in per_beta])),
        "per_beta": per_beta,
    }
    (output_dir / "ablation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


@torch.no_grad()
def _write_step_comparison(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    indices: list[int],
    output_dir: Path,
    seed: int,
    method: str,
    caption: str,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = (20, 50, 100)
    rows = []
    figure_index = min(indices, key=lambda index: abs(float(dataset.rows[index].beta) - 10.0))
    item = dataset[figure_index]
    bundle = dataset.bundle(item["split"], item["patch_id"])
    noise = initial_noise(
        1,
        model.waypoints,
        model.sigma,
        pair_noise_seed(int(seed), str(item["patch_id"]), str(item["pair_id"])),
        device,
        torch.float32,
        prior=getattr(model, "prior", "independent"),
        controls=int(getattr(model, "prior_controls", 16)),
    )
    panels = []
    for steps in counts:
        curve, _frames, sample = generate_index(
            model, dataset, figure_index, device, seed, steps, method, "flow_matching", shared_noise=noise
        )
        scored = _score_curve(curve, sample, bundle)
        rows.append({"beta": float(sample["beta"]), "steps": int(steps), "collision_free": bool(scored["collision_free"]), "accumulated_risk": scored["accumulated_risk"], "length_m": scored["length_m"]})
        panels.append(
            {
                "title": f"{steps} steps" + ("" if scored["collision_free"] else " (invalid)"),
                "polylines": [
                    {"xy": project_normalized(sample["expert_trajectory"].numpy(), bundle.transform), "color": "#4c78a8", "linewidth": 1.4, "label": "Expert"},
                    {"xy": project_normalized(curve, bundle.transform), "color": beta_color(float(sample["beta"])), "linewidth": 2.0, "label": "Generated"},
                ],
            }
        )
    all_betas = []
    for index in indices:
        for steps in counts:
            curve, _frames, sample = generate_index(
                model, dataset, index, device, seed, steps, method, "flow_matching", shared_noise=noise
            )
            scored = _score_curve(curve, sample, bundle)
            all_betas.append(
                {
                    "beta": float(sample["beta"]),
                    "steps": int(steps),
                    "collision_free": bool(scored["collision_free"]),
                    "accumulated_risk": scored["accumulated_risk"],
                    "length_m": scored["length_m"],
                }
            )
    start_xy, goal_xy = endpoint_markers(item["start"].numpy(), item["goal"].numpy(), bundle.transform)
    save_map_grid(
        output_dir / "step_comparison.png",
        bundle.risk,
        _extent(bundle),
        panels,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Risk",
        title=f"{caption} | ODE steps at beta {float(item['beta']):g}",
        start_xy=start_xy,
        goal_xy=goal_xy,
    )
    report = {"patch_id": item["patch_id"], "pair_id": item["pair_id"], "caption": caption, "figure_beta": rows, "all_betas": all_betas}
    (output_dir / "step_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Render figures from best.pt without training or overwriting it.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--steps", type=int, default=0, help="Euler steps. 0 uses the checkpoint config.")
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    output = Path(args.output).resolve() if args.output else checkpoint.parent / "figures_best"
    if output == checkpoint or output.suffix == ".pt":
        raise SystemExit("the figure directory must not be the checkpoint file")
    output.mkdir(parents=True, exist_ok=True)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = blob["config"]
    model = build_model(config)
    missing = load_matching_state_dict(model, blob["model"])
    if missing:
        print(f"new encoder layers not in this checkpoint stay at initialization: {len(missing)} tensors", flush=True)
    device = choose_device()
    model.to(device)
    model.eval()
    rows = _validation_rows(config, blob)
    dataset = dataset_for(rows, config, blob["normalization"], preload=True)
    epoch = int(blob.get("epoch", -1))
    run_name = str(config.get("run_name") or blob.get("stage") or checkpoint.parent.name)
    steps = int(args.steps) if int(args.steps) > 0 else int(config.get("eval_steps", 20))
    seed = int(blob.get("seed", config.get("seed", 0)))
    objective = str(blob.get("objective", config.get("objective", "flow_matching")))
    method = "euler"
    caption = figure_caption(
        run_name=run_name,
        epoch=epoch,
        prior=str(getattr(model, "prior", "independent")),
        controls=int(getattr(model, "prior_controls", 16)),
        method=method,
        steps=steps,
        seed=seed,
    )
    print(f"checkpoint {checkpoint}", flush=True)
    print(f"caption {caption}", flush=True)
    print(f"figures {output}", flush=True)
    drawn = render_examples(
        model,
        dataset,
        device,
        output,
        _history(checkpoint),
        seed=seed,
        steps=steps,
        method=method,
        objective=objective,
        epoch=epoch,
        run_name=run_name,
        scan_limit=48,
        checkpoint_path=str(checkpoint),
    )
    high_rows = [row for row in rows if row.difficulty_class == "high_contrast"]
    if high_rows:
        render_examples(
            model,
            dataset_for(high_rows, config, blob["normalization"], preload=True),
            device,
            output / "high_contrast",
            [],
            seed=seed,
            steps=steps,
            method=method,
            objective=objective,
            epoch=epoch,
            run_name=run_name,
            scan_limit=24,
            checkpoint_path=str(checkpoint),
        )
    long_rows = [row for row in high_rows if row.distance_category == "long"] or [
        row for row in rows if row.distance_category == "long"
    ]
    if long_rows:
        render_examples(
            model,
            dataset_for(long_rows, config, blob["normalization"], preload=True),
            device,
            output / "long_distance",
            [],
            seed=seed,
            steps=steps,
            method=method,
            objective=objective,
            epoch=epoch,
            run_name=run_name,
            scan_limit=24,
            checkpoint_path=str(checkpoint),
        )
    if drawn.get("figures"):
        indices = _pair_indices(dataset, drawn["patch_id"], drawn["pair_id"])
        ablation = _write_ablation(model, dataset, device, indices, output / "ablation", seed, steps, method, caption)
        steps_report = _write_step_comparison(model, dataset, device, indices, output / "steps", seed, method, caption)
        print(
            f"terrain ablation mean waypoint L2 zero {ablation['zero_mean_waypoint_l2']:.6f} "
            f"shuffled {ablation['shuffled_mean_waypoint_l2']:.6f}",
            flush=True,
        )
        print(f"step comparison wrote {len(steps_report['all_betas'])} scores", flush=True)
    (output / "figure_source.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint),
                "epoch": epoch,
                "step": int(blob.get("step", -1)),
                "run_name": run_name,
                "caption": caption,
                "prior": str(getattr(model, "prior", "independent")),
                "prior_controls": int(getattr(model, "prior_controls", 16)),
                "method": method,
                "steps": steps,
                "seed": seed,
                "validation_rows": len(rows),
                "hard_pair": {"patch_id": drawn.get("patch_id"), "pair_id": drawn.get("pair_id")},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"figures written to {output}", flush=True)


if __name__ == "__main__":
    main()
