"""Train conditional flow matching on the frozen expert trajectories.

Stages:
  smoke     shapes, finite loss, backward, endpoints, loader throughput
  overfit   56–64 training trajectories
  pilot     about 150 training patches
  regression  direct residual predictor on the pilot patches
  full      every valid training trajectory

Validation patches are used for checkpoint selection. The test split is never loaded.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.metrics import assess_normalized_path, max_waypoint_error_m
from evaluation.preview import render_examples
from inference.generate_path import build_model
from models.flow_matching import initial_noise, load_matching_state_dict, pair_noise_seed, reference_line, segment_samples
from models.terrain_encoder import sample_local_features
from planning.distance_field import signed_distance
from training.dataset import (
    ExpertTrajectoryDataset,
    benchmark_loader,
    complete_pair_keys,
    ensure_normalization,
    filter_rows,
    load_terrain_records,
    load_valid_rows,
    make_loader,
    overfit_rows,
    select_split_patches,
    should_preload,
)
from training.precision import amp_enabled, make_scaler
from training.runtime import assert_frozen_datasets, batch_to_device, choose_device, load_config, set_seed


def architecture_record(model: torch.nn.Module, config: dict[str, Any], objective: str) -> dict[str, Any]:
    return {
        "objective": objective,
        "probability_path": "r_t = (1 - t) * r_0 + t * r_1",
        "prior": (
            f"correlated {int(config.get('prior_controls', 16))}-control Gaussian, sigma {float(config['sigma'])}"
            if config.get("prior", "independent") == "correlated"
            else f"independent r_0 ~ Normal(0, {float(config['sigma'])}**2 I)"
        ),
        "target_velocity": "r_1 - r_0",
        "interpolation_time": (
            "lateral baseline trains t ~ Uniform(0, 0.9); direct velocity trains t ~ Uniform(0, 1). "
            "Inference integrates t from 0 to 1. Not rover time."
        ),
        "waypoints": int(config["waypoints"]),
        "interior_waypoints": int(config["waypoints"]) - 2,
        "sigma": float(config["sigma"]),
        "hidden_channels": int(config["hidden_channels"]),
        "local_channels": int(config["local_channels"]),
        "velocity_blocks": int(config["velocity_blocks"]),
        "terrain_encoder": (
            "dilated full-resolution map, plus a zero-initialized residual from three stride-2 maps "
            "restored to full resolution; 4x4 pooled global vector; six raw channels concatenated for probes"
        ),
        "reference_probes": "raw terrain at normalized offsets 0, ±0.08, ±0.24 (about 0, 10, and 31 m), each with an in-bounds flag",
        "variant": str(config.get("variant", "velocity")),
        "velocity_head": (
            "lateral perpendicular offset plus handcrafted skip"
            if config.get("variant", "velocity") == "lateral"
            else "unconstrained 2D output, no lateral skip, no perpendicular projection"
        ),
        "geometric_weights": {
            "risk": float(config.get("risk_loss_weight", 0.0)),
            "obstacle": float(config.get("obstacle_loss_weight", 0.0)),
            "oob": float(config.get("oob_loss_weight", 0.0)),
            "excess_length": float(config.get("length_loss_weight", 0.0)),
            "smoothness": float(config.get("smoothness_weight", 0.0)),
            "preference_rank": float(config.get("preference_rank_weight", 0.0)),
        },
        "noise_prior": str(config.get("prior", "independent")),
        "prior_controls": int(config.get("prior_controls", 16)),
        "difficult_oversample": int(config.get("difficult_oversample", 1)),
        "preference_groups": bool(config.get("preference_groups", False)),
        "value_guidance": bool(config.get("value_guidance", False)),
        "value_loss_weight": float(config.get("value_loss_weight", 0.0)),
        "clearance_margin_m": float(config.get("clearance_margin_m", 3.0)),
        "preference_integrate_steps": int(config.get("preference_integrate_steps", 4)),
        "global_dropout": 0.3,
        "risk_loss_weight": float(config.get("risk_loss_weight", 0.05)),
        "velocity_parameterization": (
            "lateral: v = (f - r_t) / (1 - t), loss ||f - r_1||^2. "
            "velocity: network outputs v, loss ||v - (r_1 - r_0)||^2, geometric terms on r_t + (1 - t) v."
        ),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "preference": "log1p(beta) / log1p(30)",
    }


def _loss(model, batch, objective: str) -> torch.Tensor:
    if objective == "residual_regression":
        return model.regression_loss(
            batch["terrain"], batch["start"], batch["goal"], batch["preference"], batch["expert_trajectory"]
        )
    return model.loss(
        batch["terrain"],
        batch["start"],
        batch["goal"],
        batch["preference"],
        batch["expert_trajectory"],
        patch_id=list(batch["patch_id"]),
        pair_id=list(batch["pair_id"]),
    )


def _finite_mean(values: list[float]) -> float:
    usable = [float(value) for value in values if math.isfinite(float(value))]
    if not usable:
        return math.nan
    return float(np.mean(usable))


def preference_consistency(points: list[tuple[str, str, float, float]]) -> float:
    """Fraction of pairs whose accumulated risk falls as beta rises.

    A pair counts when at least two betas have a finite risk. Non-finite
    scores are left out of this fraction. They still count in the
    collision-free denominator.
    """
    groups: dict[tuple[str, str], list[tuple[float, float]]] = {}
    for patch_id, pair_id, beta, risk in points:
        groups.setdefault((patch_id, pair_id), []).append((float(beta), float(risk)))
    flags: list[float] = []
    for samples in groups.values():
        finite = [(beta, risk) for beta, risk in samples if math.isfinite(beta) and math.isfinite(risk)]
        if len(finite) < 2:
            continue
        finite.sort(key=lambda item: item[0])
        flags.append(1.0 if finite[-1][1] < finite[0][1] else 0.0)
    return _finite_mean(flags)


def selection_key(metrics: dict[str, Any]) -> tuple[float, float, float]:
    """Lower is better: feasibility, then feasible L + beta*R, then waypoint L2.

    When collision was not scored, the key falls back to waypoint L2 so the
    overfit stage can still rank checkpoints.
    """
    free = float(metrics.get("collision_free_rate", math.nan))
    imitation = float(metrics["val_l2"])
    if not math.isfinite(free):
        return (0.0, 0.0, imitation)
    cost = float(metrics.get("objective_cost_free", math.nan))
    if not math.isfinite(cost):
        cost = math.inf
    return (-free, cost, imitation)


def _format_number(value: Any, spec: str) -> str:
    number = float(value)
    if not math.isfinite(number):
        return "nan"
    return format(number, spec)


def _format_validation(metrics: dict[str, Any]) -> str:
    if not math.isfinite(float(metrics.get("collision_free_rate", math.nan))):
        return f"val l2 {metrics['val_l2']:.5f} straight {metrics['straight_l2']:.5f}"
    return (
        f"free {metrics['collision_free_rate']:.3f} "
        f"invalid {int(metrics['invalid_count'])}/{int(metrics['count'])} "
        f"straight free {metrics['straight_collision_free_rate']:.3f} | "
        f"cost {metrics['objective_cost_free']:.1f} straight {metrics['straight_objective_cost_free']:.1f} | "
        f"risk {metrics['accumulated_risk']:.2f} straight {metrics['straight_accumulated_risk']:.2f} | "
        f"length {metrics['length_ratio']:.3f} straight {metrics['straight_length_ratio']:.3f} | "
        f"l2 {metrics['val_l2']:.5f} straight {metrics['straight_l2']:.5f} | "
        f"preference {metrics['preference_consistency']:.3f} straight {metrics['straight_preference_consistency']:.3f} | "
        f"max waypoint {_format_number(metrics.get('max_waypoint_error_m', math.nan), '.2f')} m "
        f"clearance min {_format_number(metrics.get('min_clearance_m', math.nan), '.2f')} "
        f"mean {_format_number(metrics.get('mean_min_clearance_m', math.nan), '.2f')} m | "
        f"difficult free {_format_number(metrics.get('difficult_collision_free_rate', math.nan), '.3f')} "
        f"cost {_format_number(metrics.get('difficult_objective_cost_free', math.nan), '.1f')} "
        f"risk {_format_number(metrics.get('difficult_accumulated_risk', math.nan), '.2f')} "
        f"max waypoint {_format_number(metrics.get('difficult_max_waypoint_error_m', math.nan), '.2f')} m "
        f"clearance min {_format_number(metrics.get('difficult_min_clearance_m', math.nan), '.2f')} "
        f"mean {_format_number(metrics.get('difficult_mean_min_clearance_m', math.nan), '.2f')} m "
        f"preference {_format_number(metrics.get('difficult_preference_consistency', math.nan), '.3f')} "
        f"n {int(metrics.get('difficult_count', 0))}"
    )


def _minimum_clearance_m(curve: np.ndarray, field: np.ndarray) -> float:
    """Most negative in-bounds signed distance along waypoints and segment interiors."""
    path = torch.from_numpy(np.ascontiguousarray(curve, dtype=np.float32)).view(1, -1, 2)
    raster = torch.from_numpy(np.ascontiguousarray(field, dtype=np.float32)).view(1, 1, *field.shape)
    sampled, inside = sample_local_features(raster, segment_samples(path))
    usable = inside > 0.5
    if not bool(usable.any()):
        return -1000.0
    return float(sampled[usable].min())


def _clearance_field(bundle: Any) -> np.ndarray:
    blocked = (np.asarray(bundle.obstacle) > 0.5) | (np.asarray(bundle.terrain[5]) < 0.5)
    return signed_distance(blocked, float(bundle.spacing_x_m)).astype(np.float32)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    dataset: ExpertTrajectoryDataset,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    seed: int,
    steps: int,
    method: str,
    objective: str,
    score_collision: bool = True,
) -> dict[str, float]:
    model.eval()
    distances: list[float] = []
    straight: list[float] = []
    length_ratio: list[float] = []
    straight_length_ratio: list[float] = []
    endpoints: list[float] = []
    free: list[float] = []
    collision: list[float] = []
    outside: list[float] = []
    risks: list[float] = []
    free_risks: list[float] = []
    costs: list[float] = []
    free_costs: list[float] = []
    straight_free: list[float] = []
    straight_risks: list[float] = []
    straight_costs: list[float] = []
    straight_free_costs: list[float] = []
    preference_points: list[tuple[str, str, float, float]] = []
    straight_preference_points: list[tuple[str, str, float, float]] = []
    expert_preference_points: list[tuple[str, str, float, float]] = []
    max_errors: list[float] = []
    clearances: list[float] = []
    difficult_distances: list[float] = []
    difficult_max_errors: list[float] = []
    difficult_clearances: list[float] = []
    difficult_free: list[float] = []
    difficult_risks: list[float] = []
    difficult_free_costs: list[float] = []
    difficult_preference_points: list[tuple[str, str, float, float]] = []
    clearance_fields: dict[tuple[str, str], np.ndarray] = {}
    for batch in loader:
        moved = batch_to_device(batch, device)
        count = int(moved["terrain"].shape[0])
        if objective == "residual_regression":
            trajectory = model.predict_residual(moved["terrain"], moved["start"], moved["goal"], moved["preference"])
        else:
            noises = [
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
            ]
            trajectory, _frames = model.generate(
                moved["terrain"],
                moved["start"],
                moved["goal"],
                moved["preference"],
                steps=int(steps),
                method=method,
                noise=torch.cat(noises, dim=0),
            )
        distances.extend(torch.linalg.norm(trajectory - moved["expert_trajectory"], dim=-1).mean(dim=-1).cpu().tolist())
        generated_length = torch.linalg.norm(trajectory[:, 1:] - trajectory[:, :-1], dim=-1).sum(dim=-1)
        expert_length = torch.linalg.norm(moved["expert_trajectory"][:, 1:] - moved["expert_trajectory"][:, :-1], dim=-1).sum(dim=-1)
        length_ratio.extend((generated_length / expert_length.clamp_min(1e-6)).cpu().tolist())
        reference = reference_line(moved["start"], moved["goal"], model.waypoints)
        reference_length = torch.linalg.norm(reference[:, 1:] - reference[:, :-1], dim=-1).sum(dim=-1)
        straight_length_ratio.extend((reference_length / expert_length.clamp_min(1e-6)).cpu().tolist())
        straight.extend(torch.linalg.norm(reference - moved["expert_trajectory"], dim=-1).mean(dim=-1).cpu().tolist())
        endpoint = torch.maximum(
            torch.linalg.norm(trajectory[:, 0] - moved["start"], dim=-1),
            torch.linalg.norm(trajectory[:, -1] - moved["goal"], dim=-1),
        )
        endpoints.extend(endpoint.cpu().tolist())
        if score_collision:
            curves = trajectory.detach().to(dtype=torch.float32, device="cpu").numpy()
            experts = moved["expert_trajectory"].detach().to(dtype=torch.float32, device="cpu").numpy()
            references = reference.detach().to(dtype=torch.float32, device="cpu").numpy()
            batch_l2 = distances[-count:]
            for index in range(count):
                bundle = dataset.bundle(batch["split"][index], batch["patch_id"][index])
                beta = float(batch["beta"][index])
                start_rc = batch["start_rc"][index].numpy()
                goal_rc = batch["goal_rc"][index].numpy()
                scored = assess_normalized_path(
                    curves[index],
                    start_rc,
                    goal_rc,
                    bundle.risk,
                    bundle.obstacle,
                    bundle.spacing_x_m,
                    bundle.spacing_y_m,
                    beta,
                )
                feasible = bool(scored["collision_free"])
                free.append(1.0 if feasible else 0.0)
                collision.append(1.0 if scored["collision"] else 0.0)
                outside.append(1.0 if scored["out_of_bounds"] else 0.0)
                risks.append(float(scored["accumulated_risk"]))
                costs.append(float(scored["objective"]))
                if feasible:
                    free_risks.append(float(scored["accumulated_risk"]))
                    free_costs.append(float(scored["objective"]))
                field_key = (str(batch["split"][index]), str(batch["patch_id"][index]))
                field = clearance_fields.get(field_key)
                if field is None:
                    field = _clearance_field(bundle)
                    clearance_fields[field_key] = field
                point_error = max_waypoint_error_m(
                    curves[index],
                    experts[index],
                    bundle.spacing_x_m,
                    bundle.spacing_y_m,
                    height=int(bundle.risk.shape[0]),
                    width=int(bundle.risk.shape[1]),
                )
                clearance = _minimum_clearance_m(curves[index], field)
                max_errors.append(point_error)
                clearances.append(clearance)
                pair = (str(batch["patch_id"][index]), str(batch["pair_id"][index]))
                preference_points.append((*pair, beta, float(scored["accumulated_risk"])))
                if str(batch["difficulty_class"][index]) == "high_contrast":
                    difficult_distances.append(float(batch_l2[index]))
                    difficult_max_errors.append(point_error)
                    difficult_clearances.append(clearance)
                    difficult_free.append(1.0 if feasible else 0.0)
                    difficult_risks.append(float(scored["accumulated_risk"]))
                    if feasible:
                        difficult_free_costs.append(float(scored["objective"]))
                    difficult_preference_points.append((*pair, beta, float(scored["accumulated_risk"])))
                if "resampled_risk" in batch:
                    expert_preference_points.append((*pair, beta, float(batch["resampled_risk"][index])))
                straight_scored = assess_normalized_path(
                    references[index],
                    start_rc,
                    goal_rc,
                    bundle.risk,
                    bundle.obstacle,
                    bundle.spacing_x_m,
                    bundle.spacing_y_m,
                    beta,
                )
                straight_feasible = bool(straight_scored["collision_free"])
                straight_free.append(1.0 if straight_feasible else 0.0)
                straight_risks.append(float(straight_scored["accumulated_risk"]))
                straight_costs.append(float(straight_scored["objective"]))
                if straight_feasible:
                    straight_free_costs.append(float(straight_scored["objective"]))
                straight_preference_points.append((*pair, beta, float(straight_scored["accumulated_risk"])))
    invalid_count = float(sum(1.0 - flag for flag in free)) if free else math.nan
    return {
        "val_l2": float(np.mean(distances)) if distances else math.nan,
        "straight_l2": float(np.mean(straight)) if straight else math.nan,
        "length_ratio": _finite_mean(length_ratio),
        "straight_length_ratio": _finite_mean(straight_length_ratio),
        "max_endpoint_error": float(np.max(endpoints)) if endpoints else math.nan,
        "collision_free_rate": _finite_mean(free),
        "invalid_count": invalid_count,
        "invalid_rate": invalid_count / float(len(free)) if free else math.nan,
        "collision_rate": _finite_mean(collision),
        "out_of_bounds_rate": _finite_mean(outside),
        "accumulated_risk": _finite_mean(risks),
        "accumulated_risk_free": _finite_mean(free_risks),
        "objective_cost": _finite_mean(costs),
        "objective_cost_free": _finite_mean(free_costs),
        "straight_collision_free_rate": _finite_mean(straight_free),
        "straight_accumulated_risk": _finite_mean(straight_risks),
        "straight_objective_cost": _finite_mean(straight_costs),
        "straight_objective_cost_free": _finite_mean(straight_free_costs),
        "preference_consistency": preference_consistency(preference_points),
        "straight_preference_consistency": preference_consistency(straight_preference_points),
        "expert_preference_consistency": preference_consistency(expert_preference_points),
        "max_waypoint_error_m": float(np.max(max_errors)) if max_errors else math.nan,
        "mean_max_waypoint_error_m": _finite_mean(max_errors),
        "min_clearance_m": float(np.min(clearances)) if clearances else math.nan,
        "mean_min_clearance_m": _finite_mean(clearances),
        "difficult_count": float(len(difficult_free)),
        "difficult_val_l2": _finite_mean(difficult_distances),
        "difficult_collision_free_rate": _finite_mean(difficult_free),
        "difficult_accumulated_risk": _finite_mean(difficult_risks),
        "difficult_objective_cost_free": _finite_mean(difficult_free_costs),
        "difficult_max_waypoint_error_m": float(np.max(difficult_max_errors)) if difficult_max_errors else math.nan,
        "difficult_min_clearance_m": float(np.min(difficult_clearances)) if difficult_clearances else math.nan,
        "difficult_mean_min_clearance_m": _finite_mean(difficult_clearances),
        "difficult_preference_consistency": preference_consistency(difficult_preference_points),
        "count": float(len(distances)),
    }


def _cpu_copy(value: Any) -> Any:
    """Copy checkpoint tensors to CPU so a CUDA run reloads on MPS or CPU."""
    if torch.is_tensor(value):
        return value.detach().to(device="cpu")
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_copy(item) for item in value)
    return value


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = _cpu_copy(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "checkpoint_tensors": "cpu",
            **payload,
        }
    )
    torch.save(blob, path)
    manifest = {key: value for key, value in payload.items()}
    path.with_name(path.stem + "_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_weights(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None, device: torch.device) -> dict[str, Any]:
    blob = torch.load(path, map_location=device, weights_only=False)
    missing = load_matching_state_dict(model, blob["model"])
    if missing:
        print(f"initialized new encoder layers left out of {path.name}: {len(missing)} tensors", flush=True)
    if optimizer is not None and blob.get("optimizer") is not None:
        optimizer.load_state_dict(blob["optimizer"])
    return blob


def append_log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def train_steps(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    objective: str,
    grad_clip: float,
    log_path: Path,
    *,
    step: int,
    epoch: int,
    max_steps: int | None,
    log_every: int,
    mixed_precision: bool = False,
    interval_steps: int = 0,
    interval_hook: Any = None,
    stop_requested: Any = None,
) -> tuple[int, float, float]:
    model.train()
    sampler = getattr(loader, "batch_sampler", None)
    if hasattr(sampler, "epoch"):
        sampler.epoch = epoch
    use_amp = amp_enabled(device, mixed_precision)
    scaler = make_scaler(True) if use_amp else None
    total = 0.0
    seen = 0
    first = None
    started = time.perf_counter()
    for batch in loader:
        moved = batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = _loss(model, moved, objective)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = _loss(model, moved, objective)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            optimizer.step()
        value = float(loss.detach().cpu())
        if first is None:
            first = value
        total += value
        seen += 1
        step += 1
        if step % log_every == 0:
            record = {"step": step, "epoch": epoch, "train_loss": value, "grad_norm": grad_norm}
            record.update(getattr(model, "last_loss_parts", {}))
            append_log(log_path, record)
            weighted = float(record.get("weighted_total", 0.0))
            rank = float(record.get("weighted_preference_rank", 0.0))
            print(
                f"step {step} loss {value:.6f} matching {float(record.get('matching', value)):.6f} "
                f"geometry {weighted:.6f} rank {rank:.6f} value {float(record.get('weighted_value', 0.0)):.6f} "
                f"grad {grad_norm:.3f}",
                flush=True,
            )
        if interval_hook is not None and interval_steps > 0 and step % interval_steps == 0:
            interval_hook(step, epoch, value)
            model.train()
            if stop_requested is not None and stop_requested():
                break
        if max_steps is not None and step >= max_steps:
            break
    elapsed = time.perf_counter() - started
    mean_loss = total / max(seen, 1)
    print(f"epoch {epoch} mean loss {mean_loss:.6f} steps {seen} seconds {elapsed:.1f}", flush=True)
    return step, mean_loss, first if first is not None else math.nan


def prepare(config: dict[str, Any]) -> tuple[list, list, dict[str, Any]]:
    assert_frozen_datasets(config)
    records = load_terrain_records(config)
    stats = ensure_normalization(config, records)
    rows = load_valid_rows(Path(config["trajectory_dataset"]) / "index.jsonl")
    return records, rows, stats


def dataset_for(
    rows: list,
    config: dict[str, Any],
    stats: dict[str, Any],
    preload: bool | None = None,
) -> ExpertTrajectoryDataset:
    if any(row.split == "test" for row in rows):
        raise RuntimeError("training or validation rows include the test split")
    use_preload = should_preload(rows) if preload is None else preload
    return ExpertTrajectoryDataset(
        rows,
        Path(config["terrain_dataset"]),
        Path(config["trajectory_dataset"]),
        stats,
        cache_size=int(config["cache_patches"]),
        preload=use_preload,
        allow_test=False,
    )


def selection(records: list, config: dict[str, Any]) -> dict[str, list[str]]:
    train_patches = select_split_patches(
        records,
        "train",
        config["pilot_patch_counts"],
        int(config["seed"]),
        float(config["risk_contrast_low_below"]),
        float(config["risk_contrast_high_above"]),
    )
    val_counts = {
        "low_contrast": int(config["val_patches_per_class"]),
        "moderate_contrast": int(config["val_patches_per_class"]),
        "high_contrast": int(config["val_patches_per_class"]),
    }
    val_patches = select_split_patches(
        records,
        "val",
        val_counts,
        int(config["seed"]),
        float(config["risk_contrast_low_below"]),
        float(config["risk_contrast_high_above"]),
    )
    train_ids = [record["patch_id"] for record in train_patches]
    val_ids = [record["patch_id"] for record in val_patches]
    if set(train_ids) & set(val_ids):
        raise RuntimeError("training and validation patch selections overlap")
    return {"train_patch_ids": train_ids, "val_patch_ids": val_ids}


def run_smoke(config: dict[str, Any], records: list, rows: list, stats: dict[str, Any], device: torch.device) -> None:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.split] = counts.get(row.split, 0) + 1
    expected = {"train": 223430, "val": 44240, "test": 33320}
    if counts != expected:
        raise RuntimeError(f"valid trajectory counts are {counts}, expected {expected}")
    groups = complete_pair_keys(rows)
    train_groups = sum(key[0] == "train" for key in groups)
    if train_groups != 31917:
        raise RuntimeError(f"complete training groups are {train_groups}, expected 31917")
    subset = overfit_rows(rows, records, config)[:8]
    data = dataset_for(subset, config, stats, preload=True)
    loader = make_loader(data, batch_size=4, shuffle=False, num_workers=0, seed=int(config["seed"]))
    throughput = benchmark_loader(loader, batches=2)
    batch = next(iter(loader))
    moved = batch_to_device(batch, device)
    if tuple(moved["terrain"].shape[1:]) != (6, 256, 256):
        raise RuntimeError(f"terrain shape {tuple(moved['terrain'].shape)}")
    if tuple(moved["expert_trajectory"].shape[1:]) != (256, 2):
        raise RuntimeError("expert trajectory shape is not [256, 2]")
    if not torch.isfinite(moved["terrain"]).all() or not torch.isfinite(moved["expert_trajectory"]).all():
        raise RuntimeError("smoke batch is not finite")
    masks = moved["terrain"][:, 4:]
    if not torch.all((masks == 0) | (masks == 1)):
        raise RuntimeError("masks are not binary")
    risk = moved["terrain"][:, 3]
    if float(risk.min()) < -1e-6 or float(risk.max()) > 1.0 + 1e-5:
        raise RuntimeError("risk channel left [0, 1]")
    set_seed(int(config["seed"]))
    model = build_model(config).to(device)
    model.train()
    loss = _loss(model, moved, "flow_matching")
    if not torch.isfinite(loss):
        raise RuntimeError("smoke loss is not finite")
    loss.backward()
    grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    if not grads or not all(torch.isfinite(grad).all() for grad in grads):
        raise RuntimeError("smoke backward is not finite")
    model.eval()
    noise = initial_noise(
        moved["terrain"].shape[0],
        model.waypoints,
        model.sigma,
        int(config["seed"]),
        device,
        moved["terrain"].dtype,
        prior=getattr(model, "prior", "independent"),
        controls=int(getattr(model, "prior_controls", 16)),
    )
    trajectory, frames = model.generate(
        moved["terrain"], moved["start"], moved["goal"], moved["preference"], steps=4, method="heun", noise=noise
    )
    endpoint = torch.maximum(
        torch.linalg.norm(trajectory[:, 0] - moved["start"], dim=-1),
        torch.linalg.norm(trajectory[:, -1] - moved["goal"], dim=-1),
    )
    if float(endpoint.max()) > 1e-5:
        raise RuntimeError(f"endpoints moved by {float(endpoint.max())}")
    if len(frames) != 5:
        raise RuntimeError("flow snapshots are missing")
    mixed: dict[str, Any] = {"enabled": False, "reason": "training stays in float32"}
    try:
        autocast_device = device.type if device.type in {"cuda", "mps", "cpu"} else "cpu"
        with torch.autocast(device_type=autocast_device, dtype=torch.float16):
            mixed_loss = _loss(model, moved, "flow_matching")
        mixed = {
            "enabled": False,
            "probe_finite": bool(torch.isfinite(mixed_loss).item()),
            "probe_loss": float(mixed_loss.detach().cpu()) if torch.isfinite(mixed_loss) else None,
            "float32_loss": float(loss.detach().cpu()),
            "reason": "float32 is used for training; the probe is diagnostic only",
        }
    except Exception as exc:
        mixed = {"enabled": False, "reason": f"autocast unavailable: {exc}"}
    report = {
        "device": str(device),
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(torch.backends.mps.is_available()),
        "samples": counts,
        "complete_train_groups": train_groups,
        "throughput": throughput,
        "loss": float(loss.detach().cpu()),
        "endpoint_error_normalized": float(endpoint.max()),
        "parameter_count": int(sum(parameter.numel() for parameter in model.parameters())),
        "mixed_precision": mixed,
        "normalization": stats,
    }
    destination = Path(config["output_dir"]) / "smoke" / "report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("device", "loss", "endpoint_error_normalized", "throughput", "parameter_count")}, indent=2), flush=True)


def run_stage(
    config: dict[str, Any],
    records: list,
    rows: list,
    stats: dict[str, Any],
    device: torch.device,
    stage: str,
    objective: str,
    train_rows: list,
    val_rows: list,
    epochs: int,
    max_steps: int | None,
    resume: bool,
    init_path: str,
) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    output = Path(config["output_dir"]) / str(config.get("run_name") or stage)
    output.mkdir(parents=True, exist_ok=True)
    train_preload = False if config.get("preload") is False else None
    train_data = dataset_for(train_rows, config, stats, preload=train_preload)
    if config.get("preload") is False and train_data._memory:
        raise RuntimeError("training loader preloaded patches despite preload: false")
    val_data = dataset_for(val_rows, config, stats, preload=True)
    print(
        f"{stage}: {len(train_rows)} train samples, {len(val_rows)} val samples, "
        f"preload={bool(train_data._memory)} device={device}",
        flush=True,
    )
    batch_size = min(int(config["batch_size"]), len(train_rows))
    loader = make_loader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config["num_workers"]),
        seed=int(config["seed"]),
        grouped=True,
        difficult_oversample=int(config.get("difficult_oversample", 1)),
        preference_groups=bool(config.get("preference_groups", False)),
    )
    val_loader = make_loader(val_data, batch_size=batch_size, shuffle=False, num_workers=0, seed=int(config["seed"]), grouped=True)
    if stage in {"pilot", "full"}:
        throughput = benchmark_loader(loader, batches=10)
        (output / "loader_benchmark.json").write_text(json.dumps(throughput, indent=2) + "\n", encoding="utf-8")
        print(f"loader {throughput}", flush=True)
    model = build_model(config).to(device)
    print(
        f"architecture variant {getattr(model, 'variant', '')} prior {getattr(model, 'prior', '')} "
        f"controls {getattr(model, 'prior_controls', '')} waypoints {getattr(model, 'waypoints', '')} "
        f"value_guidance {getattr(model, 'value_guidance', False)} "
        f"value_loss_weight {getattr(model, 'value_loss_weight', 0.0)} "
        f"clearance_margin_m {getattr(model, 'clearance_margin_m', 3.0)}",
        flush=True,
    )
    learning_rate = float(config["learning_rate"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(config["weight_decay"]),
    )
    print(
        f"AdamW lr {learning_rate} uniform, early-stop patience {int(config.get('early_stop_patience', 10))}, "
        f"mixed precision {bool(config.get('mixed_precision', False)) and device.type == 'cuda'}",
        flush=True,
    )
    step = 0
    start_epoch = 0
    best_key = (0.0, math.inf, math.inf)
    best_report: dict[str, Any] = {}
    if resume and (output / "last.pt").is_file():
        blob = load_weights(output / "last.pt", model, optimizer, device)
        step = int(blob["step"])
        start_epoch = int(blob["epoch"]) + 1
        stored_key = blob.get("selection_key")
        if isinstance(stored_key, (list, tuple)) and len(stored_key) == 3:
            best_key = tuple(float(value) for value in stored_key)
        else:
            best_key = (0.0, 0.0, float(blob.get("best_metric", math.inf)))
        print(f"resumed at epoch {start_epoch} step {step}", flush=True)
    elif init_path:
        load_weights(Path(init_path), model, None, device)
        print(f"initialized weights from {init_path}", flush=True)
    log_path = output / "metrics.jsonl"
    history: list[dict[str, Any]] = []
    if log_path.is_file() and not resume:
        log_path.unlink()
    if log_path.is_file() and resume:
        history = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    initial_loss = None
    final_loss = None
    final_report: dict[str, Any] = {}
    stale = 0
    log_every = 1 if stage == "overfit" else 20
    interval = int(config.get("eval_interval_steps", 0) or 0)
    control = {"stop": False}

    def record_validation(step_now: int, epoch_now: int, train_loss: float) -> None:
        nonlocal best_key, best_report, final_report, stale, history
        metrics = validate(
            model,
            val_data,
            val_loader,
            device,
            int(config["seed"]),
            int(config["eval_steps"]),
            "euler",
            objective,
            score_collision=stage != "overfit" or (max_steps is not None and step_now >= max_steps),
        )
        metrics.update({"step": step_now, "epoch": epoch_now, "train_loss": train_loss})
        final_report = metrics
        history.append(metrics)
        append_log(log_path, metrics)
        print(_format_validation(metrics), flush=True)
        key = selection_key(metrics)
        improved = key < best_key
        stale = 0 if improved else stale + 1
        if improved:
            best_key = key
            best_report = metrics
        payload = _payload(
            config, stats, model, objective, stage, epoch_now, step_now, best_key, metrics, train_rows, val_rows
        )
        if improved:
            save_checkpoint(output / "best.pt", model, optimizer, payload)
        save_checkpoint(output / "last.pt", model, optimizer, payload)
        if interval > 0:
            save_checkpoint(output / "checkpoints" / f"step_{step_now:06d}.pt", model, optimizer, payload)
        if stage != "overfit" and improved:
            figure_dir = output / "figures"
            print(f"visualizing improved checkpoint epoch {epoch_now} step {step_now} into {figure_dir.resolve()}", flush=True)
            render_examples(
                model,
                val_data,
                device,
                figure_dir,
                history,
                seed=int(config["seed"]),
                steps=int(config["eval_steps"]),
                method="euler",
                objective=objective,
                epoch=int(epoch_now),
                run_name=str(config.get("run_name") or stage),
                checkpoint_path=str((output / "best.pt").resolve()),
            )
        patience = int(config.get("early_stop_patience", 10))
        if patience > 0 and stage in {"pilot", "full", "regression"} and stale >= patience and max_steps is None:
            control["stop"] = True
            print(
                f"stopping after {stale} comparisons without a better checkpoint "
                f"(collision-free rate, then feasible objective cost, then waypoint L2)",
                flush=True,
            )

    for epoch in range(start_epoch, epochs):
        step, mean_loss, first_loss = train_steps(
            model,
            loader,
            optimizer,
            device,
            objective,
            float(config["grad_clip"]),
            log_path,
            step=step,
            epoch=epoch,
            max_steps=max_steps,
            log_every=log_every,
            mixed_precision=bool(config.get("mixed_precision", False)),
            interval_steps=interval,
            interval_hook=record_validation if interval > 0 else None,
            stop_requested=lambda: control["stop"],
        )
        if initial_loss is None:
            initial_loss = first_loss
        final_loss = mean_loss
        if control["stop"]:
            break
        finished = max_steps is not None and step >= max_steps
        if stage == "overfit" and not finished and step % 100 != 0:
            append_log(log_path, {"step": step, "epoch": epoch, "train_loss": mean_loss})
            continue
        just_scored = interval > 0 and step > 0 and step % interval == 0
        if finished and stage != "overfit" and not just_scored:
            payload = _payload(
                config,
                stats,
                model,
                objective,
                stage,
                epoch,
                step,
                best_key,
                {"val_l2": math.nan, "validation_skipped": True, "train_loss": mean_loss},
                train_rows,
                val_rows,
            )
            save_checkpoint(output / "last.pt", model, optimizer, payload)
            allocated = 0
            if device.type == "cuda":
                allocated = int(torch.cuda.memory_allocated(device))
            elif device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
                allocated = int(torch.mps.current_allocated_memory())
            print(
                f"saved last.pt at step {step} before the first validation interval; "
                f"preloaded_patches {len(train_data._memory)} device_bytes {allocated}",
                flush=True,
            )
            break
        if not just_scored:
            record_validation(step, epoch, mean_loss)
        if control["stop"] or finished:
            break
    summary = {
        "stage": stage,
        "objective": objective,
        "device": str(device),
        "epochs": epochs,
        "step": step,
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "best_val_l2": float(best_report.get("val_l2", math.nan)) if best_report else math.nan,
        "best_selection_key": list(best_key),
        "selection_rule": "collision-free rate, then mean feasible L+beta*R, then waypoint L2",
        "early_stop_patience": int(config.get("early_stop_patience", 10)),
        "learning_rate": float(config["learning_rate"]),
        "best_report": best_report,
        "final_report": final_report,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    best_path = output / "best.pt"
    if best_path.is_file() and stage != "overfit":
        blob = load_weights(best_path, model, None, device)
        best_epoch = int(blob.get("epoch", -1))
        figure_dir = output / "figures"
        print(
            f"visualizing final best.pt epoch {best_epoch} step {int(blob.get('step', -1))} "
            f"into {figure_dir.resolve()}",
            flush=True,
        )
        render_examples(
            model,
            val_data,
            device,
            figure_dir,
            history,
            seed=int(config["seed"]),
            steps=int(config["eval_steps"]),
            method="euler",
            objective=objective,
            epoch=best_epoch,
            run_name=str(config.get("run_name") or stage),
            checkpoint_path=str(best_path.resolve()),
        )
        print(f"figures written to {figure_dir.resolve()}", flush=True)
    return summary


def _payload(config, stats, model, objective, stage, epoch, step, best_key, metrics, train_rows, val_rows) -> dict[str, Any]:
    return {
        "config": config,
        "normalization": stats,
        "seed": int(config["seed"]),
        "stage": stage,
        "objective": objective,
        "epoch": int(epoch),
        "step": int(step),
        "best_metric": float(metrics["val_l2"]),
        "selection_key": [float(value) for value in best_key],
        "architecture": architecture_record(model, config, objective),
        "validation": metrics,
        "fingerprints": {
            "terrain": config["terrain_fingerprint"],
            "trajectory": config["trajectory_fingerprint"],
        },
        "train_patch_ids": sorted({row.patch_id for row in train_rows}),
        "val_patch_ids": sorted({row.patch_id for row in val_rows}),
        "checkpoint_metric": (
            "higher collision-free rate, then lower mean feasible objective "
            "L + beta * accumulated risk, then lower waypoint L2. "
            "Invalid paths stay in the feasibility denominator and are reported separately."
        ),
    }


def apply_value_calibration(config: dict[str, Any]) -> None:
    """Use gradient-norm weights when the diagnostic file is present."""
    if not config.get("value_guidance"):
        return
    path = Path(config["output_dir"]) / "value_diagnostics" / "calibration.json"
    if not path.is_file():
        print(f"no value calibration at {path}; using config weights", flush=True)
        return
    suggested = json.loads(path.read_text(encoding="utf-8")).get("weights", {})
    applied = {}
    for key, value in suggested.items():
        if key in config:
            config[key] = float(value)
            applied[key] = float(value)
    print(f"loaded calibrated weights from {path}: {applied}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/flow_matching.yaml")
    parser.add_argument("--stage", required=True, choices=("smoke", "overfit", "pilot", "regression", "full", "all"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--run-name", default="")
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    apply_value_calibration(config)
    if args.run_name:
        config["run_name"] = args.run_name
    device = choose_device()
    print(f"device {device} torch {torch.__version__}", flush=True)
    records, rows, stats = prepare(config)
    stages = ["smoke", "overfit", "pilot", "regression"] if args.stage == "all" else [args.stage]
    chosen = None
    for stage in stages:
        if stage == "smoke":
            run_smoke(config, records, rows, stats, device)
            continue
        if stage == "overfit":
            train = overfit_rows(rows, records, config)
            summary = run_stage(
                config, records, rows, stats, device, "overfit", "flow_matching",
                train, train, epochs=1000, max_steps=int(config["overfit_steps"]),
                resume=args.resume, init_path=args.init,
            )
            final_report = summary.get("final_report") or {}
            length_ratio = float(final_report.get("length_ratio", 99.0))
            straight = float(final_report.get("straight_l2", 1.0))
            if not (summary["best_val_l2"] < min(0.05, straight) and length_ratio < 1.5):
                raise RuntimeError(
                    f"overfit paths did not approach the experts: l2 {summary['best_val_l2']} "
                    f"straight {straight} length ratio {length_ratio}"
                )
            continue
        if stage == "full" and config.get("validation_selection"):
            frozen_selection = Path(config["validation_selection"])
            if not frozen_selection.is_file():
                raise RuntimeError(f"fixed validation subset is missing: {frozen_selection}")
            chosen = json.loads(frozen_selection.read_text(encoding="utf-8"))
        elif chosen is None:
            chosen = selection(records, config)
            selection_path = Path(config["output_dir"]) / "pilot" / "selection.json"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            if selection_path.is_file() and stage != "pilot":
                chosen = json.loads(selection_path.read_text(encoding="utf-8"))
            else:
                selection_path.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
        train_ids = set(chosen["train_patch_ids"])
        val_ids = set(chosen["val_patch_ids"])
        if stage == "pilot":
            train = filter_rows(rows, split="train", patch_ids=train_ids)
            val = filter_rows(rows, split="val", patch_ids=val_ids)
            run_stage(
                config, records, rows, stats, device, "pilot", str(config.get("objective", "flow_matching")),
                train, val, epochs=int(config["pilot_epochs"]), max_steps=None,
                resume=args.resume, init_path=args.init,
            )
        elif stage == "regression":
            train = filter_rows(rows, split="train", patch_ids=train_ids)
            val = filter_rows(rows, split="val", patch_ids=val_ids)
            run_stage(
                config, records, rows, stats, device, "regression", "residual_regression",
                train, val, epochs=8, max_steps=None, resume=args.resume, init_path="",
            )
        elif stage == "full":
            train = filter_rows(rows, split="train")
            val = filter_rows(rows, split="val", patch_ids=val_ids)
            if any(row.split == "test" for row in train) or any(row.split == "test" for row in val):
                raise RuntimeError("full training included the test split")
            if len(train) != 223430:
                raise RuntimeError(f"expected 223430 training trajectories, found {len(train)}")
            if len({row.patch_id for row in train}) != 1596:
                raise RuntimeError(f"expected 1596 training patches, found {len({row.patch_id for row in train})}")
            max_steps = int(args.max_steps) if int(args.max_steps) > 0 else None
            init = args.init or str(config.get("init_checkpoint") or "")
            if not init:
                fallback = Path(config["output_dir"]) / "pilot" / "best.pt"
                init = str(fallback) if fallback.is_file() else ""
            if not Path(init).is_file():
                if config.get("init_checkpoint") and max_steps is None:
                    raise RuntimeError(
                        f"geometry_aware requires the checkpoint at {init}. "
                        "Training will not start from scratch or from another run."
                    )
                if init:
                    print(f"init checkpoint is not on this machine ({init}); continuing without those weights", flush=True)
                init = ""
            run_stage(
                config, records, rows, stats, device, "full", "flow_matching",
                train, val, epochs=int(config["full_epochs"]), max_steps=max_steps,
                resume=args.resume, init_path=init,
            )


if __name__ == "__main__":
    main()
