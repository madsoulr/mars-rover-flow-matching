"""Controlled pilot comparison on one frozen 150/12 split.

A  lateral-field flow matching
B  direct 2D velocity flow matching
C  direct 2D velocity flow matching with geometric penalties
D  deterministic 2D residual regression
E  straight line

The test split is not loaded. Checkpoint selection uses validation waypoint
L2. Geometric weights are fixed before training and are not adjusted on any
single validation pair.
"""

from __future__ import annotations

import copy
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.metrics import assess_normalized_path, finite_mean, mean_waypoint_distance_m, straight_line
from inference.generate_path import build_model
from models.flow_matching import initial_noise, pair_noise_seed
from training.runtime import batch_to_device, choose_device, load_config, set_seed
from training.train import dataset_for, filter_rows, load_weights, make_loader, prepare, run_stage, selection

ROOT = Path(__file__).resolve().parents[1]

EXPERIMENTS = (
    {
        "label": "A",
        "name": "compare_v2_a_lateral",
        "description": "lateral-field flow matching with the perpendicular head and lateral skip",
        "variant": "lateral",
        "objective": "flow_matching",
        "risk_loss_weight": 0.2,
        "obstacle_loss_weight": 0.0,
        "oob_loss_weight": 0.0,
        "length_loss_weight": 0.0,
        "smoothness_weight": 0.0,
    },
    {
        "label": "B",
        "name": "compare_v2_b_velocity",
        "description": "direct 2D velocity flow matching, matching loss only",
        "variant": "velocity",
        "objective": "flow_matching",
        "risk_loss_weight": 0.0,
        "obstacle_loss_weight": 0.0,
        "oob_loss_weight": 0.0,
        "length_loss_weight": 0.0,
        "smoothness_weight": 0.0,
    },
    {
        "label": "C",
        "name": "compare_v2_c_geometric",
        "description": "direct 2D velocity flow matching with fixed geometric penalties",
        "variant": "velocity",
        "objective": "flow_matching",
        "risk_loss_weight": 0.2,
        "obstacle_loss_weight": 0.5,
        "oob_loss_weight": 1.0,
        "length_loss_weight": 0.2,
        "smoothness_weight": 0.05,
    },
    {
        "label": "D",
        "name": "compare_v2_d_regression",
        "description": "deterministic 2D residual regression with the same terrain conditioning",
        "variant": "velocity",
        "objective": "residual_regression",
        "risk_loss_weight": 0.0,
        "obstacle_loss_weight": 0.0,
        "oob_loss_weight": 0.0,
        "length_loss_weight": 0.0,
        "smoothness_weight": 0.0,
    },
)


def _preference_slope(groups: dict[tuple[str, str], list[tuple[float, float]]]) -> dict[str, float]:
    slopes = []
    for points in groups.values():
        if len(points) < 2:
            continue
        beta = np.asarray([item[0] for item in points], dtype=np.float64)
        risk = np.asarray([item[1] for item in points], dtype=np.float64)
        if beta.size < 2 or not np.isfinite(risk).all() or float(np.std(beta)) == 0.0:
            continue
        slopes.append(float(np.polyfit(beta, risk, 1)[0]))
    return {
        "pairs": float(len(slopes)),
        "mean_risk_slope_per_beta": finite_mean(slopes),
        "fraction_risk_decreases_with_beta": finite_mean([1.0 if slope < 0.0 else 0.0 for slope in slopes]),
    }


def _score_curves(
    curves: np.ndarray,
    batch: dict[str, Any],
    dataset,
    waypoint_m: list[float],
    free: list[float],
    outside: list[float],
    lengths: list[float],
    risks: list[float],
    endpoints: list[float],
    groups: dict[tuple[str, str], list[tuple[float, float]]],
) -> None:
    count = curves.shape[0]
    for index in range(count):
        bundle = dataset.bundle(batch["split"][index], batch["patch_id"][index])
        scored = assess_normalized_path(
            curves[index],
            batch["start_rc"][index].numpy(),
            batch["goal_rc"][index].numpy(),
            bundle.risk,
            bundle.obstacle,
            bundle.spacing_x_m,
            bundle.spacing_y_m,
            float(batch["beta"][index]),
        )
        expert = batch["expert_trajectory"][index].numpy()
        waypoint_m.append(
            mean_waypoint_distance_m(curves[index], expert, bundle.spacing_x_m, bundle.spacing_y_m)
        )
        free.append(1.0 if scored["collision_free"] else 0.0)
        outside.append(1.0 if scored["out_of_bounds"] else 0.0)
        lengths.append(float(scored["length_m"]))
        risks.append(float(scored["accumulated_risk"]))
        endpoints.append(float(scored["endpoint_error_m"]))
        groups[(batch["patch_id"][index], batch["pair_id"][index])].append(
            (float(batch["beta"][index]), float(scored["accumulated_risk"]))
        )


def score_model(config: dict[str, Any], rows: list, stats: dict[str, Any], device: torch.device, objective: str) -> dict[str, Any]:
    dataset = dataset_for(rows, config, stats, preload=True)
    loader = make_loader(dataset, batch_size=int(config["batch_size"]), shuffle=False, num_workers=0, seed=int(config["seed"]), grouped=True)
    checkpoint = Path(config["output_dir"]) / str(config["run_name"]) / "best.pt"
    model = build_model(config).to(device)
    load_weights(checkpoint, model, None, device)
    model.eval()
    waypoint_m: list[float] = []
    free: list[float] = []
    outside: list[float] = []
    lengths: list[float] = []
    risks: list[float] = []
    endpoints: list[float] = []
    normalized: list[float] = []
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            moved = batch_to_device(batch, device)
            if objective == "residual_regression":
                trajectory = model.predict_residual(moved["terrain"], moved["start"], moved["goal"], moved["preference"])
            else:
                count = int(moved["terrain"].shape[0])
                noises = [
                    initial_noise(
                        1,
                        model.waypoints,
                        model.sigma,
                        pair_noise_seed(int(config["seed"]), str(batch["patch_id"][index]), str(batch["pair_id"][index])),
                        device,
                        moved["terrain"].dtype,
                        prior=getattr(model, "prior", "independent"),
                        controls=int(getattr(model, "prior_controls", 16)),
                    )
                    for index in range(count)
                ]
                trajectory, _frames = model.generate(
                    moved["terrain"],
                    moved["start"],
                    moved["goal"],
                    moved["preference"],
                    steps=int(config["eval_steps"]),
                    method="euler",
                    noise=torch.cat(noises, dim=0),
                )
            normalized.extend(torch.linalg.norm(trajectory - moved["expert_trajectory"], dim=-1).mean(dim=-1).cpu().tolist())
            curves = trajectory.detach().to(dtype=torch.float32, device="cpu").numpy()
            _score_curves(curves, batch, dataset, waypoint_m, free, outside, lengths, risks, endpoints, groups)
    elapsed = time.perf_counter() - started
    count = max(len(normalized), 1)
    return {
        "waypoint_l2": finite_mean(normalized),
        "waypoint_error_m": finite_mean(waypoint_m),
        "endpoint_error_m": finite_mean(endpoints),
        "max_endpoint_error_m": float(np.max(endpoints)) if endpoints else math.nan,
        "collision_free_rate": finite_mean(free),
        "out_of_bounds_rate": finite_mean(outside),
        "path_length_m": finite_mean(lengths),
        "integrated_risk": finite_mean(risks),
        "preference": _preference_slope(groups),
        "inference_seconds_per_path": float(elapsed / count),
        "paths": float(len(normalized)),
    }


def score_straight(config: dict[str, Any], rows: list, stats: dict[str, Any]) -> dict[str, Any]:
    dataset = dataset_for(rows, config, stats, preload=True)
    waypoint_m: list[float] = []
    free: list[float] = []
    outside: list[float] = []
    lengths: list[float] = []
    risks: list[float] = []
    endpoints: list[float] = []
    normalized: list[float] = []
    groups: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    started = time.perf_counter()
    for index in range(len(dataset)):
        sample = dataset[index]
        start = sample["start"].numpy()
        goal = sample["goal"].numpy()
        curve = straight_line(start, goal, int(config["waypoints"])).astype(np.float32)
        expert = sample["expert_trajectory"].numpy()
        normalized.append(float(np.linalg.norm(curve - expert, axis=-1).mean()))
        bundle = dataset.bundle(sample["split"], sample["patch_id"])
        scored = assess_normalized_path(
            curve,
            sample["start_rc"].numpy(),
            sample["goal_rc"].numpy(),
            bundle.risk,
            bundle.obstacle,
            bundle.spacing_x_m,
            bundle.spacing_y_m,
            float(sample["beta"]),
        )
        waypoint_m.append(mean_waypoint_distance_m(curve, expert, bundle.spacing_x_m, bundle.spacing_y_m))
        free.append(1.0 if scored["collision_free"] else 0.0)
        outside.append(1.0 if scored["out_of_bounds"] else 0.0)
        lengths.append(float(scored["length_m"]))
        risks.append(float(scored["accumulated_risk"]))
        endpoints.append(float(scored["endpoint_error_m"]))
        groups[(sample["patch_id"], sample["pair_id"])].append((float(sample["beta"]), float(scored["accumulated_risk"])))
    elapsed = time.perf_counter() - started
    count = max(len(normalized), 1)
    return {
        "waypoint_l2": finite_mean(normalized),
        "waypoint_error_m": finite_mean(waypoint_m),
        "endpoint_error_m": finite_mean(endpoints),
        "max_endpoint_error_m": float(np.max(endpoints)) if endpoints else math.nan,
        "collision_free_rate": finite_mean(free),
        "out_of_bounds_rate": finite_mean(outside),
        "path_length_m": finite_mean(lengths),
        "integrated_risk": finite_mean(risks),
        "preference": _preference_slope(groups),
        "inference_seconds_per_path": float(elapsed / count),
        "paths": float(len(normalized)),
    }


def main() -> None:
    config = load_config(ROOT / "configs/flow_matching.yaml")
    device = choose_device()
    print(f"device {device}", flush=True)
    records, rows, stats = prepare(config)
    chosen = selection(records, config)
    selection_path = Path(config["output_dir"]) / "pilot" / "selection.json"
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection_path.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    train_rows = filter_rows(rows, split="train", patch_ids=set(chosen["train_patch_ids"]))
    val_rows = filter_rows(rows, split="val", patch_ids=set(chosen["val_patch_ids"]))
    print(f"subset train {len(train_rows)} val {len(val_rows)}", flush=True)
    results = []
    for experiment in EXPERIMENTS:
        trial = copy.deepcopy(config)
        trial.update(
            {
                "run_name": experiment["name"],
                "variant": experiment["variant"],
                "objective": experiment["objective"],
                "risk_loss_weight": experiment["risk_loss_weight"],
                "obstacle_loss_weight": experiment["obstacle_loss_weight"],
                "oob_loss_weight": experiment["oob_loss_weight"],
                "length_loss_weight": experiment["length_loss_weight"],
                "smoothness_weight": experiment["smoothness_weight"],
            }
        )
        set_seed(int(trial["seed"]))
        print(f"starting {experiment['label']} {experiment['name']}", flush=True)
        summary = run_stage(
            trial,
            records,
            rows,
            stats,
            device,
            "pilot",
            experiment["objective"],
            train_rows,
            val_rows,
            epochs=int(trial["pilot_epochs"]),
            max_steps=None,
            resume=False,
            init_path="",
        )
        measured = score_model(trial, val_rows, stats, device, experiment["objective"])
        results.append(
            {
                "label": experiment["label"],
                "name": experiment["name"],
                "description": experiment["description"],
                "training": summary,
                "validation": measured,
                "figures": str(Path(trial["output_dir"]) / experiment["name"] / "figures"),
            }
        )
        destination = Path(config["output_dir"]) / "comparison.json"
        destination.write_text(json.dumps({"experiments": results}, indent=2) + "\n", encoding="utf-8")
        print(f"finished {experiment['label']} {json.dumps(measured)}", flush=True)
    straight = score_straight(config, val_rows, stats)
    results.append(
        {
            "label": "E",
            "name": "straight_line",
            "description": "straight line from start to goal",
            "training": None,
            "validation": straight,
            "figures": None,
        }
    )
    report = {
        "protocol": {
            "train_patches": len(chosen["train_patch_ids"]),
            "val_patches": len(chosen["val_patch_ids"]),
            "train_samples": len(train_rows),
            "val_samples": len(val_rows),
            "seed": int(config["seed"]),
            "test_split_used": False,
            "full_data_training": False,
            "checkpoint_metric": "validation waypoint L2",
            "geometric_weights_fixed_a_priori": {
                "oob": 1.0,
                "obstacle": 0.5,
                "integrated_risk": 0.2,
                "excess_length": 0.2,
                "smoothness": 0.05,
            },
        },
        "diagnostics": json.loads((Path(config["output_dir"]) / "revision_diagnostics.json").read_text(encoding="utf-8")),
        "experiments": results,
    }
    destination = Path(config["output_dir"]) / "comparison.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({item["label"]: item["validation"] for item in results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
