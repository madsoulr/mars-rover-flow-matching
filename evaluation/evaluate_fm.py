"""Quantitative checks for a trained flow-matching checkpoint.

The test split is not read. Seeds are reported separately. Means across seeds
are means of single-sample runs, not a best-of-N selection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.metrics import assess_normalized_path, finite_mean, mean_waypoint_distance_m, relative_cost, straight_line
from evaluation.preview import render_examples
from inference.generate_path import build_model, load_checkpoint
from models.flow_matching import initial_noise, pair_noise_seed
from planning.astar import plan_path
from training.dataset import (
    ExpertTrajectoryDataset,
    filter_rows,
    load_valid_rows,
    make_loader,
)
from training.runtime import assert_frozen_datasets, batch_to_device, choose_device, load_config

LENGTH_FLOOR_M = 0.05
RISK_FLOOR = 0.05
UNSEEN_BETAS = (0.5, 1.5, 3.5, 7.5, 15.0, 25.0)
TRAIN_BETAS = (0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0)


def _synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def score_loader(
    model: torch.nn.Module,
    dataset: ExpertTrajectoryDataset,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    seed: int,
    steps: int,
    method: str,
    objective: str,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for batch in loader:
        moved = batch_to_device(batch, device)
        count = int(moved["terrain"].shape[0])
        _synchronize(device)
        started = time.perf_counter()
        if objective == "residual_regression":
            trajectory = model.predict_residual(moved["terrain"], moved["start"], moved["goal"], moved["preference"])
        else:
            noise = torch.cat(
                [
                    initial_noise(
                        1,
                        model.waypoints,
                        model.sigma,
                        pair_noise_seed(int(seed), str(batch["patch_id"][index]), str(batch["pair_id"][index])),
                        device,
                        moved["terrain"].dtype,
                        prior=getattr(model, "prior", "independent"),
                        controls=int(getattr(model, "prior_controls", 16)),
                    )
                    for index in range(count)
                ],
                dim=0,
            )
            trajectory, _frames = model.generate(
                moved["terrain"],
                moved["start"],
                moved["goal"],
                moved["preference"],
                steps=int(steps),
                method=method,
                noise=noise,
            )
        _synchronize(device)
        elapsed = time.perf_counter() - started
        curves = trajectory.detach().to(dtype=torch.float32, device="cpu").numpy()
        experts = batch["expert_trajectory"].numpy()
        for index in range(count):
            bundle = dataset.bundle(batch["split"][index], batch["patch_id"][index])
            beta = float(batch["beta"][index])
            scored = assess_normalized_path(
                curves[index],
                batch["start_rc"][index].numpy(),
                batch["goal_rc"][index].numpy(),
                bundle.risk,
                bundle.obstacle,
                bundle.spacing_x_m,
                bundle.spacing_y_m,
                beta,
            )
            scored["distance_to_resampled_expert_m"] = mean_waypoint_distance_m(
                curves[index], experts[index], bundle.spacing_x_m, bundle.spacing_y_m
            )
            expert_objective = float(batch["resampled_length_m"][index]) + beta * float(batch["resampled_risk"][index])
            discrete_objective = float(batch["discrete_cost"][index])
            scored.update(
                {
                    "beta": beta,
                    "patch_id": batch["patch_id"][index],
                    "pair_id": batch["pair_id"][index],
                    "difficulty_class": batch["difficulty_class"][index],
                    "distance_category": batch["distance_category"][index],
                    "sample_index": int(batch["sample_index"][index]),
                    "runtime_s": elapsed / count,
                    "resampled_expert_objective": expert_objective,
                    "discrete_astar_objective": discrete_objective,
                    "discrete_length_m": float(batch["discrete_length_m"][index]),
                    "discrete_risk": float(batch["discrete_risk"][index]),
                    "resampled_length_m": float(batch["resampled_length_m"][index]),
                    "resampled_risk": float(batch["resampled_risk"][index]),
                    "relative_cost_vs_resampled_expert": relative_cost(scored["objective"], expert_objective),
                    "continuous_minus_discrete_astar": (
                        scored["objective"] - discrete_objective
                        if math.isfinite(scored["objective"]) and math.isfinite(discrete_objective)
                        else math.nan
                    ),
                    "seed": int(seed),
                    "steps": int(steps),
                    "method": method,
                }
            )
            line = straight_line(batch["start"][index].numpy(), batch["goal"][index].numpy(), curves.shape[1])
            straight = assess_normalized_path(
                line,
                batch["start_rc"][index].numpy(),
                batch["goal_rc"][index].numpy(),
                bundle.risk,
                bundle.obstacle,
                bundle.spacing_x_m,
                bundle.spacing_y_m,
                beta,
            )
            straight["distance_to_resampled_expert_m"] = mean_waypoint_distance_m(
                line, experts[index], bundle.spacing_x_m, bundle.spacing_y_m
            )
            scored["straight_line"] = straight
            rows.append(scored)
    return rows


def summarize(rows: list[dict[str, Any]], prefix: str = "") -> dict[str, float]:
    def values(name: str) -> list[float]:
        return [float(row[name]) for row in rows]

    collision_free = [1.0 if row["collision_free"] else 0.0 for row in rows]
    out_of_bounds = [1.0 if row["out_of_bounds"] else 0.0 for row in rows]
    summary = {
        f"{prefix}count": float(len(rows)),
        f"{prefix}collision_free_rate": finite_mean(collision_free),
        f"{prefix}out_of_bounds_rate": finite_mean(out_of_bounds),
        f"{prefix}mean_endpoint_error_m": finite_mean(values("endpoint_error_m")),
        f"{prefix}max_endpoint_error_m": float(np.max(values("endpoint_error_m"))) if rows else math.nan,
        f"{prefix}mean_length_m": finite_mean(values("length_m")),
        f"{prefix}mean_accumulated_risk": finite_mean(values("accumulated_risk")),
        f"{prefix}mean_objective": finite_mean(values("objective")),
        f"{prefix}mean_distance_to_resampled_expert_m": finite_mean(values("distance_to_resampled_expert_m")),
        f"{prefix}mean_relative_cost_vs_resampled_expert": finite_mean(values("relative_cost_vs_resampled_expert")),
        f"{prefix}mean_continuous_minus_discrete_astar": finite_mean(values("continuous_minus_discrete_astar")),
        f"{prefix}mean_runtime_s": finite_mean(values("runtime_s")),
    }
    if rows and "straight_line" in rows[0]:
        straight_free = [1.0 if row["straight_line"]["collision_free"] else 0.0 for row in rows]
        summary[f"{prefix}straight_collision_free_rate"] = finite_mean(straight_free)
        summary[f"{prefix}straight_mean_distance_to_resampled_expert_m"] = finite_mean(
            [row["straight_line"]["distance_to_resampled_expert_m"] for row in rows]
        )
        summary[f"{prefix}straight_mean_objective"] = finite_mean([row["straight_line"]["objective"] for row in rows])
    return summary


def preference_consistency(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["patch_id"], row["pair_id"])].append(row)
    comparisons = 0
    length_violations = 0
    risk_violations = 0
    length_backward: list[float] = []
    risk_backward: list[float] = []
    expert_length_violations = 0
    expert_risk_violations = 0
    skipped = 0
    complete = 0
    for members in grouped.values():
        if len(members) != 7:
            continue
        complete += 1
        ordered = sorted(members, key=lambda item: item["beta"])
        expert_ordered = ordered
        for left, right in zip(ordered, ordered[1:]):
            if not (math.isfinite(left["length_m"]) and math.isfinite(right["length_m"]) and math.isfinite(left["accumulated_risk"]) and math.isfinite(right["accumulated_risk"])):
                skipped += 1
                continue
            comparisons += 1
            length_drop = float(left["length_m"] - right["length_m"])
            risk_rise = float(right["accumulated_risk"] - left["accumulated_risk"])
            length_backward.append(max(length_drop, 0.0))
            risk_backward.append(max(risk_rise, 0.0))
            if length_drop > LENGTH_FLOOR_M:
                length_violations += 1
            if risk_rise > RISK_FLOOR:
                risk_violations += 1
            expert_length_drop = float(left["resampled_length_m"] - right["resampled_length_m"])
            expert_risk_rise = float(right["resampled_risk"] - left["resampled_risk"])
            if expert_length_drop > LENGTH_FLOOR_M:
                expert_length_violations += 1
            if expert_risk_rise > RISK_FLOOR:
                expert_risk_violations += 1
        _ = expert_ordered
    return {
        "complete_groups": complete,
        "adjacent_comparisons": comparisons,
        "skipped_non_finite": skipped,
        "length_floor_m": LENGTH_FLOOR_M,
        "risk_floor": RISK_FLOOR,
        "generated_length_violations": length_violations,
        "generated_risk_violations": risk_violations,
        "generated_length_violation_rate": length_violations / comparisons if comparisons else math.nan,
        "generated_risk_violation_rate": risk_violations / comparisons if comparisons else math.nan,
        "generated_max_backward_length_m": float(np.max(length_backward)) if length_backward else math.nan,
        "generated_median_backward_length_m": float(np.median(length_backward)) if length_backward else math.nan,
        "generated_max_backward_risk": float(np.max(risk_backward)) if risk_backward else math.nan,
        "generated_median_backward_risk": float(np.median(risk_backward)) if risk_backward else math.nan,
        "resampled_expert_length_violations": expert_length_violations,
        "resampled_expert_risk_violations": expert_risk_violations,
        "note": (
            "A violation is an adjacent step toward higher beta whose length falls by more than 0.05 m "
            "or whose accumulated risk rises by more than 0.05. The resampled expert length is itself not monotone."
        ),
    }


def integration_study(
    model: torch.nn.Module,
    dataset: ExpertTrajectoryDataset,
    device: torch.device,
    objective: str,
) -> list[dict[str, Any]]:
    subset = ExpertTrajectoryDataset(
        dataset.rows[:32],
        dataset.terrain_dir,
        dataset.trajectory_dir,
        dataset.stats,
        preload=True,
        allow_test=False,
    )
    reports = []
    for method in ("euler", "heun"):
        for steps in (20, 50, 100):
            loader = make_loader(subset, batch_size=8, shuffle=False, num_workers=0, seed=0, grouped=True)
            rows = score_loader(model, subset, loader, device, seed=0, steps=steps, method=method, objective=objective)
            summary = summarize(rows)
            summary["method"] = method
            summary["steps"] = steps
            reports.append(summary)
            print(f"integration {method} {steps}: l2 {summary['mean_distance_to_resampled_expert_m']:.3f} m free {summary['collision_free_rate']:.3f}", flush=True)
    return reports


def unseen_preferences(
    model: torch.nn.Module,
    dataset: ExpertTrajectoryDataset,
    device: torch.device,
    seeds: tuple[int, ...],
) -> list[dict[str, Any]]:
    """New A* references on validation patches at betas that were not in training."""
    chosen = []
    seen_classes = set()
    for index, row in enumerate(dataset.rows):
        if row.difficulty_class in seen_classes or row.beta_index != 0:
            continue
        seen_classes.add(row.difficulty_class)
        chosen.append(index)
        if len(chosen) == 4:
            break
    reports = []
    model.eval()
    for index in chosen:
        item = dataset[index]
        bundle = dataset.bundle(item["split"], item["patch_id"])
        traversable = bundle.obstacle == 0
        for seed in seeds:
            noise = initial_noise(
                1,
                model.waypoints,
                model.sigma,
                int(seed),
                device,
                torch.float32,
                prior=getattr(model, "prior", "independent"),
                controls=int(getattr(model, "prior_controls", 16)),
            )
            for beta in UNSEEN_BETAS:
                preference = torch.tensor([[_log_preference(beta)]], dtype=torch.float32, device=device)
                terrain = item["terrain"].unsqueeze(0).to(device)
                start = item["start"].unsqueeze(0).to(device)
                goal = item["goal"].unsqueeze(0).to(device)
                _synchronize(device)
                started = time.perf_counter()
                trajectory, _frames = model.generate(
                    terrain, start, goal, preference, steps=50, method="heun", noise=noise
                )
                _synchronize(device)
                runtime = time.perf_counter() - started
                curve = trajectory[0].detach().to(dtype=torch.float32, device="cpu").numpy()
                generated = assess_normalized_path(
                    curve,
                    item["start_rc"].numpy(),
                    item["goal_rc"].numpy(),
                    bundle.risk,
                    bundle.obstacle,
                    bundle.spacing_x_m,
                    bundle.spacing_y_m,
                    beta,
                )
                planned = plan_path(
                    traversable,
                    bundle.risk,
                    (int(item["start_rc"][0]), int(item["start_rc"][1])),
                    (int(item["goal_rc"][0]), int(item["goal_rc"][1])),
                    bundle.spacing_x_m,
                    bundle.spacing_y_m,
                    beta,
                )
                astar_continuous = None
                if planned.success:
                    astar_continuous = assess_normalized_path(
                        _normalized_from_rc(planned.path),
                        item["start_rc"].numpy(),
                        item["goal_rc"].numpy(),
                        bundle.risk,
                        bundle.obstacle,
                        bundle.spacing_x_m,
                        bundle.spacing_y_m,
                        beta,
                    )
                reports.append(
                    {
                        "patch_id": item["patch_id"],
                        "pair_id": item["pair_id"],
                        "difficulty_class": item["difficulty_class"],
                        "beta": beta,
                        "seed": int(seed),
                        "generated": generated,
                        "runtime_s": runtime,
                        "astar_success": bool(planned.success),
                        "astar_discrete_length_m": planned.path_length_m,
                        "astar_discrete_risk": planned.accumulated_risk,
                        "astar_discrete_objective": planned.objective_cost,
                        "astar_continuous": astar_continuous,
                    }
                )
            print(f"unseen {item['patch_id']} {item['pair_id']} seed {seed}", flush=True)
    return reports


def _log_preference(beta: float) -> float:
    from planning.trajectory_processing import log_preference

    return log_preference(beta)


def _normalized_from_rc(path_rc: np.ndarray) -> np.ndarray:
    from planning.trajectory_processing import normalize_rc

    return normalize_rc(path_rc[:, 0], path_rc[:, 1], 256, 256)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if value is None or isinstance(value, str):
        return value
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/flow_matching.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--regression-checkpoint", default="")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    config = load_config(args.config)
    assert_frozen_datasets(config)
    device = choose_device()
    checkpoint = load_checkpoint(args.checkpoint, torch.device("cpu"))
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    objective = checkpoint.get("objective", "flow_matching")
    records = load_terrain_records(config)
    rows = load_valid_rows(Path(config["trajectory_dataset"]) / "index.jsonl")
    val_ids = set(checkpoint.get("val_patch_ids") or [])
    if not val_ids:
        raise RuntimeError("checkpoint has no validation patch ids")
    val_rows = filter_rows(rows, split="val", patch_ids=val_ids)
    if any(row.split != "val" for row in val_rows):
        raise RuntimeError("evaluation rows left the validation split")
    dataset = ExpertTrajectoryDataset(
        val_rows,
        Path(config["terrain_dataset"]),
        Path(config["trajectory_dataset"]),
        checkpoint["normalization"],
        preload=True,
        allow_test=False,
    )
    seeds = [int(part) for part in args.seeds.split(",") if part.strip()]
    by_seed = {}
    detailed_seed0 = None
    for seed in seeds:
        loader = make_loader(dataset, batch_size=16, shuffle=False, num_workers=0, seed=seed, grouped=True)
        scored = score_loader(model, dataset, loader, device, seed, steps=50, method="heun", objective=objective)
        by_seed[str(seed)] = {
            "summary": summarize(scored),
            "preference": preference_consistency(scored),
        }
        if seed == seeds[0]:
            detailed_seed0 = scored
        print(f"seed {seed} {by_seed[str(seed)]['summary']}", flush=True)
    output = Path(args.checkpoint).resolve().parent / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    integration = integration_study(model, dataset, device, objective) if objective == "flow_matching" else []
    unseen = unseen_preferences(model, dataset, device, tuple(seeds[:2])) if objective == "flow_matching" else []
    regression_summary = None
    if args.regression_checkpoint and Path(args.regression_checkpoint).is_file():
        other = load_checkpoint(args.regression_checkpoint, torch.device("cpu"))
        regressor = build_model(other["config"]).to(device)
        regressor.load_state_dict(other["model"])
        loader = make_loader(dataset, batch_size=16, shuffle=False, num_workers=0, seed=seeds[0], grouped=True)
        regression_rows = score_loader(
            regressor, dataset, loader, device, seeds[0], steps=1, method="euler", objective="residual_regression"
        )
        regression_summary = summarize(regression_rows)
    history_path = Path(args.checkpoint).resolve().parent / "metrics.jsonl"
    history = []
    if history_path.is_file():
        history = [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    figure_info = render_examples(
        model,
        dataset,
        device,
        output / "figures",
        history,
        seed=seeds[0],
        steps=50,
        method="heun",
        objective=objective,
        note="validation",
    )
    report = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "objective": objective,
        "validation_samples": len(dataset),
        "validation_patches": sorted(val_ids),
        "seeds": by_seed,
        "aggregation": "Each seed is one sample per condition. The mean across seeds is not a best-of-N result.",
        "integration_steps": integration,
        "unseen_beta": unseen,
        "regression": regression_summary,
        "figures": figure_info,
        "trained_betas": list(TRAIN_BETAS),
        "unseen_betas": list(UNSEEN_BETAS),
        "interpretation": (
            "Continuous cost minus discrete A* compares different feasible sets. "
            "A negative difference does not show that the generated curve is a better optimum than A*."
        ),
        "normalization": checkpoint.get("normalization"),
        "architecture": checkpoint.get("architecture"),
        "fingerprints": checkpoint.get("fingerprints"),
        "seed": checkpoint.get("seed"),
        "epoch": checkpoint.get("epoch"),
        "step": checkpoint.get("step"),
    }
    (output / "validation_report.json").write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    lines = [
        f"Device: {device}",
        f"Validation samples: {len(dataset)}",
        f"Checkpoint step: {checkpoint.get('step')} epoch: {checkpoint.get('epoch')}",
    ]
    for seed, payload in by_seed.items():
        summary = payload["summary"]
        lines.append(
            f"Seed {seed}: collision-free {summary['collision_free_rate']:.3f}, "
            f"out of bounds {summary['out_of_bounds_rate']:.3f}, "
            f"mean distance to resampled expert {summary['mean_distance_to_resampled_expert_m']:.3f} m, "
            f"mean endpoint error {summary['mean_endpoint_error_m']:.6f} m, "
            f"relative cost vs resampled expert {summary['mean_relative_cost_vs_resampled_expert']:.4f}, "
            f"runtime {summary['mean_runtime_s']:.4f} s"
        )
        preference = payload["preference"]
        lines.append(
            f"  Preference violations: length {preference['generated_length_violations']}/{preference['adjacent_comparisons']} "
            f"(max backward {preference['generated_max_backward_length_m']:.3f} m), "
            f"risk {preference['generated_risk_violations']}/{preference['adjacent_comparisons']} "
            f"(max backward {preference['generated_max_backward_risk']:.3f}). "
            f"Resampled expert length violations {preference['resampled_expert_length_violations']}."
        )
    lines.append(report["interpretation"])
    text = "\n".join(lines) + "\n"
    (output / "validation_report.txt").write_text(text, encoding="utf-8")
    print(text, flush=True)
    _ = detailed_seed0


if __name__ == "__main__":
    main()
