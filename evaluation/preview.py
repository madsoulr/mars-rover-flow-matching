"""Build poster figures from a checkpoint and real expert samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.figures import beta_color, save_flow_strip, save_loss_curves, save_map_grid, save_preference_plot
from evaluation.metrics import assess_normalized_path, mean_waypoint_distance_m, straight_line
from models.flow_matching import initial_noise, pair_noise_seed
from planning.patch_loader import pixel_center_coordinates
from planning.trajectory_dataset import flat_sample_index, reconstruct_raw_path
from planning.trajectory_processing import denormalize_xy


def project_normalized(points: np.ndarray, transform: list[float]) -> np.ndarray:
    rows, cols = denormalize_xy(points, 256, 256)
    east, north = pixel_center_coordinates(rows, cols, transform)
    return np.column_stack([np.asarray(east, dtype=np.float64).reshape(-1), np.asarray(north, dtype=np.float64).reshape(-1)])


def project_rc(path_rc: np.ndarray, transform: list[float]) -> np.ndarray:
    east, north = pixel_center_coordinates(path_rc[:, 0], path_rc[:, 1], transform)
    return np.column_stack([np.asarray(east, dtype=np.float64).reshape(-1), np.asarray(north, dtype=np.float64).reshape(-1)])


def endpoint_markers(start_xy: np.ndarray, goal_xy: np.ndarray, transform: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Map normalized endpoints with the same conversion as the polyline.

    ``project_normalized`` inverts ``normalize_rc`` and then places the pixel
    center at ``row + 0.5``, ``col + 0.5``. Markers use that path, so they sit
    on the first and last waypoints. Integer ``start_rc`` goes through the same
    ``+0.5`` only when it is the cell index that produced the normalized point.
    """
    start = project_normalized(np.asarray(start_xy, dtype=np.float64).reshape(1, 2), transform)[0]
    goal = project_normalized(np.asarray(goal_xy, dtype=np.float64).reshape(1, 2), transform)[0]
    return start, goal


def figure_caption(
    *,
    run_name: str,
    epoch: int | None,
    prior: str,
    controls: int,
    method: str,
    steps: int,
    seed: int,
) -> str:
    epoch_text = "epoch unknown" if epoch is None else f"epoch {int(epoch)}"
    name = run_name.strip() or "run"
    return (
        f"{name} | {epoch_text} | prior {prior} x{int(controls)} | "
        f"{method} {int(steps)} steps | seed {int(seed)}"
    )


def _extent(bundle: Any) -> list[float]:
    bounds = bundle.bounds
    return [float(bounds["left"]), float(bounds["right"]), float(bounds["bottom"]), float(bounds["top"])]


@torch.no_grad()
def conditioning_distances(
    model: torch.nn.Module,
    terrain: torch.Tensor,
    start: torch.Tensor,
    goal: torch.Tensor,
    preference: torch.Tensor,
    noise: torch.Tensor,
    steps: int,
    method: str,
) -> dict[str, float]:
    """Waypoint distance between a normal generation and two terrain ablations.

    Zero terrain removes the map. The shuffled map is a half-raster roll, so
    the channel values stay the same and the spatial layout moves. The noise
    draw is shared. A model that ignores terrain returns distances near zero.
    """
    model.eval()

    def run(field: torch.Tensor) -> torch.Tensor:
        trajectory, _frames = model.generate(
            field, start, goal, preference, steps=int(steps), method=method, noise=noise
        )
        return trajectory

    base = run(terrain)
    zero = run(torch.zeros_like(terrain))
    shuffled = torch.roll(
        terrain,
        shifts=(max(terrain.shape[-2] // 2, 1), max(terrain.shape[-1] // 2, 1)),
        dims=(-2, -1),
    )
    rolled = run(shuffled)

    def distance(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(torch.linalg.norm(left - right, dim=-1).mean())

    return {
        "zero_mean_waypoint_l2": distance(base, zero),
        "shuffled_mean_waypoint_l2": distance(base, rolled),
    }


def complete_groups(dataset: Any) -> dict[tuple[str, str, str], list[int]]:
    grouped: dict[tuple[str, str, str], list[int]] = {}
    for index, row in enumerate(dataset.rows):
        grouped.setdefault((row.split, row.patch_id, row.pair_id), []).append(index)
    return {key: indices for key, indices in grouped.items() if len(indices) == 7}


@torch.no_grad()
def generate_index(
    model: torch.nn.Module,
    dataset: Any,
    index: int,
    device: torch.device,
    seed: int,
    steps: int,
    method: str,
    objective: str,
    shared_noise: torch.Tensor | None = None,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, Any]]:
    item = dataset[index]
    terrain = item["terrain"].unsqueeze(0).to(device)
    start = item["start"].unsqueeze(0).to(device)
    goal = item["goal"].unsqueeze(0).to(device)
    preference = item["preference"].unsqueeze(0).to(device)
    model.eval()
    if objective == "residual_regression":
        trajectory = model.predict_residual(terrain, start, goal, preference)
        frames: list[torch.Tensor] = []
    else:
        noise = shared_noise if shared_noise is not None else initial_noise(
            1,
            model.waypoints,
            model.sigma,
            pair_noise_seed(int(seed), str(item["patch_id"]), str(item["pair_id"])),
            device,
            terrain.dtype,
            prior=getattr(model, "prior", "independent"),
            controls=int(getattr(model, "prior_controls", 16)),
        )
        trajectory, frames = model.generate(
            terrain, start, goal, preference, steps=int(steps), method=method, noise=noise
        )
    curve = trajectory[0].detach().to(dtype=torch.float32, device="cpu").numpy()
    stored_frames = [frame[0].detach().to(dtype=torch.float32, device="cpu").numpy() for frame in frames]
    return curve, stored_frames, item


def _score_curve(curve: np.ndarray, item: dict[str, Any], bundle: Any) -> dict[str, Any]:
    scored = assess_normalized_path(
        curve,
        item["start_rc"].numpy(),
        item["goal_rc"].numpy(),
        bundle.risk,
        bundle.obstacle,
        bundle.spacing_x_m,
        bundle.spacing_y_m,
        float(item["beta"]),
    )
    expert = item["expert_trajectory"].numpy()
    scored["distance_to_expert_m"] = mean_waypoint_distance_m(
        curve, expert, bundle.spacing_x_m, bundle.spacing_y_m
    )
    return scored


def render_examples(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    output_dir: Path,
    history: list[dict[str, Any]],
    *,
    seed: int = 0,
    steps: int = 20,
    method: str = "euler",
    objective: str = "flow_matching",
    note: str = "",
    epoch: int | None = None,
    run_name: str = "",
    scan_limit: int = 24,
    checkpoint_path: str = "",
) -> dict[str, Any]:
    """Write figures for one real preference group and a success/failure pair."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prior = str(getattr(model, "prior", "independent"))
    controls = int(getattr(model, "prior_controls", 16))
    caption = figure_caption(
        run_name=run_name or note,
        epoch=epoch,
        prior=prior,
        controls=controls,
        method=method,
        steps=int(steps),
        seed=int(seed),
    )
    if history:
        save_loss_curves(output_dir / "loss_curves.png", history, title=caption)
    groups = complete_groups(dataset)
    if not groups:
        return {"figures": False, "reason": "no complete seven-beta group in this subset"}
    ranked = []
    for key, indices in groups.items():
        row = dataset.rows[indices[0]]
        bundle = dataset.bundle(row.split, row.patch_id)
        risks = []
        for index in indices:
            sample = dataset.rows[index]
            risks.append((sample.beta, float(bundle.metrics["resampled_risk"][sample.pair_index, sample.beta_index])))
        risks.sort()
        ranked.append((risks[0][1] - risks[-1][1], key, indices))
    ranked.sort(reverse=True)
    _reduction, key, indices = ranked[0]
    indices = sorted(indices, key=lambda index: dataset.rows[index].beta)
    row = dataset.rows[indices[0]]
    bundle = dataset.bundle(row.split, row.patch_id)
    base_noise = None
    if objective != "residual_regression":
        base_noise = initial_noise(
            1,
            model.waypoints,
            model.sigma,
            pair_noise_seed(int(seed), str(row.patch_id), str(row.pair_id)),
            device,
            torch.float32,
            prior=getattr(model, "prior", "independent"),
            controls=int(getattr(model, "prior_controls", 16)),
        )
    panels_risk = []
    panels_ortho = []
    series = {
        "A* discrete": {"beta": [], "length_m": [], "risk": [], "color": "#222222"},
        "Resampled expert": {"beta": [], "length_m": [], "risk": [], "color": "#4c78a8"},
        "Generated": {"beta": [], "length_m": [], "risk": [], "color": "#e45756"},
        "Straight line": {"beta": [], "length_m": [], "risk": [], "color": "#9e9ac8"},
    }
    stored = []
    flow_frames = None
    flow_item = None
    summary_rows = []
    for index in indices:
        curve, frames, item = generate_index(
            model, dataset, index, device, seed, steps, method, objective, shared_noise=base_noise
        )
        scored = _score_curve(curve, item, bundle)
        beta = float(item["beta"])
        raw = reconstruct_raw_path(bundle.raw_rc, bundle.raw_offsets, flat_sample_index(int(item["pair_index"]), int(item["beta_index"]), 7))
        expert_xy = project_normalized(item["expert_trajectory"].numpy(), bundle.transform)
        generated_xy = project_normalized(curve, bundle.transform)
        raw_xy = project_rc(raw, bundle.transform) if raw.shape[0] else np.zeros((0, 2))
        line = straight_line(item["start"].numpy(), item["goal"].numpy(), curve.shape[0])
        line_xy = project_normalized(line, bundle.transform)
        polylines = [
            {"xy": raw_xy, "color": "#222222", "linewidth": 1.3, "linestyle": "--", "label": "A*"},
            {"xy": expert_xy, "color": "#4c78a8", "linewidth": 1.5, "label": "Expert"},
            {"xy": generated_xy, "color": beta_color(beta), "linewidth": 2.1, "label": "Generated"},
        ]
        title = f"beta {beta:g}"
        if not scored["collision_free"]:
            title += " (invalid)"
        marker_start, marker_goal = endpoint_markers(item["start"].numpy(), item["goal"].numpy(), bundle.transform)
        panel = {"title": title, "polylines": polylines, "start_xy": marker_start, "goal_xy": marker_goal}
        panels_risk.append(panel)
        panels_ortho.append(dict(panel))
        series["A* discrete"]["beta"].append(beta)
        series["A* discrete"]["length_m"].append(float(item["discrete_length_m"]))
        series["A* discrete"]["risk"].append(float(item["discrete_risk"]))
        series["Resampled expert"]["beta"].append(beta)
        series["Resampled expert"]["length_m"].append(float(item["resampled_length_m"]))
        series["Resampled expert"]["risk"].append(float(item["resampled_risk"]))
        series["Generated"]["beta"].append(beta)
        series["Generated"]["length_m"].append(scored["length_m"])
        series["Generated"]["risk"].append(scored["accumulated_risk"])
        straight_scored = _score_curve(line, item, bundle)
        series["Straight line"]["beta"].append(beta)
        series["Straight line"]["length_m"].append(straight_scored["length_m"])
        series["Straight line"]["risk"].append(straight_scored["accumulated_risk"])
        summary_rows.append({"beta": beta, "patch_id": item["patch_id"], "pair_id": item["pair_id"], **scored})
        stored.append(curve)
        if flow_frames is None and abs(beta - 10.0) < 1e-6:
            flow_frames = frames
            flow_item = (item, raw_xy, expert_xy)
        if flow_frames is None and abs(beta - 5.0) < 1e-6:
            flow_frames = frames
            flow_item = (item, raw_xy, expert_xy)
    item0 = dataset[indices[0]]
    start_xy, goal_xy = endpoint_markers(item0["start"].numpy(), item0["goal"].numpy(), bundle.transform)
    extent = _extent(bundle)
    label = f"{caption} | {row.patch_id} {row.pair_id}"
    save_map_grid(
        output_dir / "beta_risk.png",
        bundle.risk,
        extent,
        panels_risk,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Risk",
        title=f"Risk and paths: {label}",
        start_xy=start_xy,
        goal_xy=goal_xy,
    )
    finite_ortho = bundle.ortho[np.isfinite(bundle.ortho)]
    if finite_ortho.size:
        low, high = np.percentile(finite_ortho, [2, 98])
    else:
        low, high = 0.0, 1.0
    save_map_grid(
        output_dir / "beta_ortho.png",
        bundle.ortho,
        extent,
        panels_ortho,
        cmap="gray",
        vmin=float(low),
        vmax=float(high),
        colorbar_label="ORTHO DN",
        title=f"ORTHO and paths: {label}",
        start_xy=start_xy,
        goal_xy=goal_xy,
    )
    save_preference_plot(
        output_dir / "preference_curves.png",
        [{"name": name, **values} for name, values in series.items()],
        f"Preference response: {label}",
    )
    if flow_frames and flow_item is not None:
        strip = []
        for time, frame in zip((0.0, 0.25, 0.5, 0.75, 1.0), flow_frames):
            strip.append({"t": time, "xy": project_normalized(frame, bundle.transform)})
        save_flow_strip(
            output_dir / "flow_evolution.png",
            bundle.risk,
            extent,
            strip,
            f"{caption} | ODE states, beta {float(flow_item[0]['beta']):g}. t is interpolation time, not rover time.",
            start_xy,
            goal_xy,
        )
    overlay = []
    if panels_risk:
        first_lines = panels_risk[0]["polylines"]
        overlay.extend(first_lines[:2])
        for panel in panels_risk:
            generated = panel["polylines"][-1]
            overlay.append({**generated, "label": panel["title"]})
        save_map_grid(
            output_dir / "beta_overlay.png",
            bundle.risk,
            extent,
            [{"title": f"{row.patch_id} {row.pair_id}", "polylines": overlay, "start_xy": start_xy, "goal_xy": goal_xy}],
            cmap="magma",
            vmin=0.0,
            vmax=1.0,
            colorbar_label="Risk",
            title=f"All betas, shared noise: {label}",
            start_xy=start_xy,
            goal_xy=goal_xy,
        )
    extras = _scan_outcomes(
        model, dataset, device, seed, steps, method, objective, exclude=set(indices), scan_limit=int(scan_limit)
    )
    _save_outcomes(output_dir, bundle, extras, start_xy, goal_xy, caption)
    np.savez_compressed(
        output_dir / "figure_trajectories.npz",
        trajectories=np.stack(stored, axis=0),
        beta=np.array([row["beta"] for row in summary_rows], dtype=np.float64),
    )
    (output_dir / "figure_cases.json").write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
    source = {
        "checkpoint": checkpoint_path,
        "epoch": None if epoch is None else int(epoch),
        "run_name": run_name or note,
        "prior": prior,
        "prior_controls": controls,
        "method": method,
        "steps": int(steps),
        "seed": int(seed),
        "objective": objective,
        "caption": caption,
        "patch_id": row.patch_id,
        "pair_id": row.pair_id,
    }
    (output_dir / "figure_source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    return {
        "figures": True,
        "patch_id": row.patch_id,
        "pair_id": row.pair_id,
        "seed": int(seed),
        "method": method,
        "steps": int(steps),
        "epoch": None if epoch is None else int(epoch),
        "run_name": run_name or note,
        "caption": caption,
        "cases": summary_rows,
        "scan": extras["summary"],
    }


def _scan_outcomes(
    model, dataset, device, seed, steps, method, objective, exclude: set[int], scan_limit: int = 24
) -> dict[str, Any]:
    best = None
    worst = None
    collision = None
    seen = 0
    for index in range(len(dataset)):
        if index in exclude:
            continue
        if seen >= int(scan_limit):
            break
        seen += 1
        curve, _frames, item = generate_index(model, dataset, index, device, seed, steps, method, objective)
        bundle = dataset.bundle(item["split"], item["patch_id"])
        scored = _score_curve(curve, item, bundle)
        record = {"index": index, "curve": curve, "item": item, "bundle": bundle, "scored": scored}
        if collision is None and not scored["collision_free"]:
            collision = record
        if best is None or scored["distance_to_expert_m"] < best["scored"]["distance_to_expert_m"]:
            if scored["collision_free"]:
                best = record
        if worst is None or scored["distance_to_expert_m"] > worst["scored"]["distance_to_expert_m"]:
            worst = record
    return {
        "best": best,
        "worst": worst,
        "collision": collision,
        "summary": {
            "scanned": seen,
            "found_invalid": collision is not None,
            "best_distance_m": None if best is None else best["scored"]["distance_to_expert_m"],
            "worst_distance_m": None if worst is None else worst["scored"]["distance_to_expert_m"],
        },
    }


def _save_outcomes(
    output_dir: Path,
    fallback_bundle: Any,
    extras: dict[str, Any],
    fallback_start: np.ndarray,
    fallback_goal: np.ndarray,
    caption: str = "",
) -> None:
    panels = []
    image = None
    extent = None
    start_xy = fallback_start
    goal_xy = fallback_goal
    for name, record in (("Closest to expert", extras["best"]), ("Largest expert distance" if extras["collision"] is None else "Invalid generation", extras["collision"] or extras["worst"])):
        if record is None:
            continue
        bundle = record["bundle"]
        item = record["item"]
        image = bundle.risk
        extent = _extent(bundle)
        start_xy, goal_xy = endpoint_markers(item["start"].numpy(), item["goal"].numpy(), bundle.transform)
        raw = reconstruct_raw_path(
            bundle.raw_rc,
            bundle.raw_offsets,
            flat_sample_index(int(item["pair_index"]), int(item["beta_index"]), 7),
        )
        status = "collision-free" if record["scored"]["collision_free"] else ",".join(record["scored"]["reasons"]) or "invalid"
        panels.append(
            {
                "title": f"{name}: {item['patch_id']} {item['pair_id']} beta {float(item['beta']):g} ({status})",
                "start_xy": start_xy,
                "goal_xy": goal_xy,
                "polylines": [
                    {"xy": project_rc(raw, bundle.transform), "color": "#222222", "linestyle": "--", "linewidth": 1.3},
                    {"xy": project_normalized(item["expert_trajectory"].numpy(), bundle.transform), "color": "#4c78a8", "linewidth": 1.5},
                    {"xy": project_normalized(record["curve"], bundle.transform), "color": "#e45756", "linewidth": 2.0},
                ],
            }
        )
    if not panels or image is None or extent is None:
        return
    if len(panels) == 1:
        panels = panels
    # The two outcomes can lie on different patches. Draw them separately when they do.
    if len({id(panel) for panel in panels}) and extras["best"] and (extras["collision"] or extras["worst"]):
        left = extras["best"]
        right = extras["collision"] or extras["worst"]
        if left["item"]["patch_id"] != right["item"]["patch_id"]:
            for record, filename in ((left, "success_example.png"), (right, "failure_example.png")):
                bundle = record["bundle"]
                item = record["item"]
                raw = reconstruct_raw_path(
                    bundle.raw_rc,
                    bundle.raw_offsets,
                    flat_sample_index(int(item["pair_index"]), int(item["beta_index"]), 7),
                )
                status = "collision-free" if record["scored"]["collision_free"] else ",".join(record["scored"]["reasons"]) or "invalid"
                suptitle = "Closest collision-free path" if filename.startswith("success") else (
                    "Invalid generated path" if not record["scored"]["collision_free"] else "Largest distance to the expert"
                )
                marker_start, marker_goal = endpoint_markers(item["start"].numpy(), item["goal"].numpy(), bundle.transform)
                save_map_grid(
                    output_dir / filename,
                    bundle.risk,
                    _extent(bundle),
                    [{
                        "title": f"{item['patch_id']} {item['pair_id']} beta {float(item['beta']):g} ({status})",
                        "polylines": [
                            {"xy": project_rc(raw, bundle.transform), "color": "#222222", "linestyle": "--", "linewidth": 1.3},
                            {"xy": project_normalized(item["expert_trajectory"].numpy(), bundle.transform), "color": "#4c78a8", "linewidth": 1.5},
                            {"xy": project_normalized(record["curve"], bundle.transform), "color": "#e45756", "linewidth": 2.0},
                        ],
                        "start_xy": marker_start,
                        "goal_xy": marker_goal,
                    }],
                    cmap="magma",
                    vmin=0.0,
                    vmax=1.0,
                    colorbar_label="Risk",
                    title=f"{suptitle}. {caption}".strip(),
                    start_xy=marker_start,
                    goal_xy=marker_goal,
                )
            return
    save_map_grid(
        output_dir / "success_failure.png",
        image,
        extent,
        panels,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        colorbar_label="Risk",
        title=(
            "Success and unsuccessful examples. " if extras["collision"] is not None else "Closest and farthest generated paths on the scanned subset. "
        ) + caption,
        start_xy=start_xy,
        goal_xy=goal_xy,
    )
