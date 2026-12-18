"""Poster figures for real flow-matching outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

BETA_COLORS = {
    0.0: "#1b9e77",
    0.5: "#66c2a5",
    1.0: "#d95f02",
    1.5: "#fc8d62",
    2.5: "#7570b3",
    3.5: "#8da0cb",
    5.0: "#e7298a",
    7.5: "#e78ac3",
    10.0: "#66a61e",
    15.0: "#a6d854",
    20.0: "#e6ab02",
    25.0: "#ffd92f",
    30.0: "#a6761d",
}


def beta_color(beta: float) -> str:
    for key, color in BETA_COLORS.items():
        if abs(float(key) - float(beta)) < 1e-6:
            return color
    return "#333333"


def _pyplot():
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".mplconfig").resolve()))
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _zoom(ax: Any, extent: list[float], points: list[np.ndarray]) -> None:
    if not points:
        return
    stacked = np.concatenate(points, axis=0)
    pad = 40.0
    left, right, bottom, top = extent
    xmin = max(min(left, right), float(np.min(stacked[:, 0])) - pad)
    xmax = min(max(left, right), float(np.max(stacked[:, 0])) + pad)
    ymin = max(min(bottom, top), float(np.min(stacked[:, 1])) - pad)
    ymax = min(max(bottom, top), float(np.max(stacked[:, 1])) + pad)
    ax.set_xlim(xmin, xmax)
    if ax.get_ylim()[0] > ax.get_ylim()[1]:
        ax.set_ylim(ymax, ymin)
    else:
        ax.set_ylim(ymin, ymax)


def _draw(ax: Any, image: np.ndarray, extent: list[float], polylines: list[dict[str, Any]], cmap: str, vmin: Optional[float], vmax: Optional[float]):
    shown = np.ma.masked_invalid(np.asarray(image, dtype=np.float64))
    handle = ax.imshow(shown, origin="upper", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    drawn = []
    for line in polylines:
        xy = np.asarray(line["xy"], dtype=np.float64)
        if xy.size == 0:
            continue
        ax.plot(
            xy[:, 0],
            xy[:, 1],
            color=line.get("color", "#222222"),
            linewidth=line.get("linewidth", 1.6),
            linestyle=line.get("linestyle", "-"),
            label=line.get("label"),
            zorder=line.get("zorder", 3),
        )
        drawn.append(xy)
    if polylines and "start_xy" in polylines[0]:
        pass
    _zoom(ax, extent, drawn)
    ax.set_aspect("equal")
    ax.ticklabel_format(axis="both", useOffset=False, style="plain")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    return handle


def save_map_grid(
    path: Path,
    image: np.ndarray,
    extent: list[float],
    panels: list[dict[str, Any]],
    *,
    cmap: str,
    vmin: Optional[float],
    vmax: Optional[float],
    colorbar_label: str,
    title: str,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> None:
    plt = _pyplot()
    columns = len(panels)
    fig, axes = plt.subplots(1, columns, figsize=(4.1 * columns, 4.6), constrained_layout=True)
    if columns == 1:
        axes = [axes]
    for ax, panel in zip(axes, panels):
        handle = _draw(ax, image, extent, panel["polylines"], cmap, vmin, vmax)
        panel_start = np.asarray(panel.get("start_xy", start_xy), dtype=np.float64).reshape(-1)
        panel_goal = np.asarray(panel.get("goal_xy", goal_xy), dtype=np.float64).reshape(-1)
        ax.scatter(panel_start[0], panel_start[1], s=36, c="white", edgecolors="black", marker="o", zorder=6)
        ax.scatter(panel_goal[0], panel_goal[1], s=42, c="black", marker="X", zorder=6)
        ax.set_title(panel["title"], fontsize=10)
    fig.colorbar(handle, ax=axes, fraction=0.046, pad=0.02, label=colorbar_label)
    handles, labels = axes[0].get_legend_handles_labels()
    deduped = dict(zip(labels, handles))
    if deduped:
        fig.legend(deduped.values(), deduped.keys(), loc="outside lower center", ncol=min(4, len(deduped)), fontsize=8)
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_loss_curves(path: Path, history: list[dict[str, Any]], title: str = "") -> None:
    plt = _pyplot()
    steps = [row["step"] for row in history if "train_loss" in row]
    losses = [row["train_loss"] for row in history if "train_loss" in row]
    val_steps = [row["step"] for row in history if "val_l2" in row]
    val_l2 = [row["val_l2"] for row in history if "val_l2" in row]
    free = [(row["step"], row["collision_free_rate"]) for row in history if "collision_free_rate" in row]
    columns = 3 if free else 2
    fig, axes = plt.subplots(1, columns, figsize=(5.2 * columns, 4.2), constrained_layout=True)
    axes[0].plot(steps, losses, color="#1f4e79", linewidth=1.2)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Training MSE")
    axes[0].set_title("Velocity loss")
    if val_steps:
        axes[1].plot(val_steps, val_l2, color="#b85c38", marker="o", linewidth=1.2)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Mean waypoint L2 (normalized)")
    axes[1].set_title("Validation distance to expert")
    if free:
        axes[2].plot([item[0] for item in free], [item[1] for item in free], color="#2a6f4e", marker="o", linewidth=1.2)
        axes[2].set_xlabel("Step")
        axes[2].set_ylabel("Collision-free rate")
        axes[2].set_ylim(0.0, 1.0)
        axes[2].set_title("Validation feasibility")
    if title:
        fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_preference_plot(path: Path, series: list[dict[str, Any]], title: str) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), constrained_layout=True)
    for item in series:
        axes[0].plot(item["beta"], item["length_m"], color=item.get("color", "#333333"), marker="o", label=item["name"])
        axes[1].plot(item["beta"], item["risk"], color=item.get("color", "#333333"), marker="o", label=item["name"])
    axes[0].set_xlabel("beta")
    axes[0].set_ylabel("Path length (m)")
    axes[0].set_title("Length")
    axes[1].set_xlabel("beta")
    axes[1].set_ylabel("Accumulated risk (m)")
    axes[1].set_title("Accumulated risk")
    axes[1].legend(fontsize=8, loc="best")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def save_flow_strip(
    path: Path,
    image: np.ndarray,
    extent: list[float],
    frames: list[dict[str, Any]],
    title: str,
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
) -> None:
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(frames), figsize=(3.5 * len(frames), 4.2), constrained_layout=True)
    handle = None
    for ax, frame in zip(axes, frames):
        handle = _draw(
            ax,
            image,
            extent,
            [{"xy": frame["xy"], "color": "#f4e04d", "linewidth": 2.0, "label": "state"}],
            "magma",
            0.0,
            1.0,
        )
        ax.scatter(start_xy[0], start_xy[1], s=28, c="white", edgecolors="black", marker="o", zorder=6)
        ax.scatter(goal_xy[0], goal_xy[1], s=32, c="black", marker="X", zorder=6)
        ax.set_title(f"t = {frame['t']:.2f}")
    if handle is not None:
        fig.colorbar(handle, ax=axes, fraction=0.046, pad=0.02, label="Risk")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
