"""Path metrics for generated trajectories.

Continuous costs use the same supercover integrator as the expert dataset.
A lower continuous cost than discrete A* is not evidence of a better optimum:
the generated curve is not restricted to grid-center polylines.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from planning.trajectory_processing import assess_polyline, denormalize_xy


def straight_line(start: np.ndarray, goal: np.ndarray, waypoints: int = 256) -> np.ndarray:
    positions = np.linspace(0.0, 1.0, int(waypoints), dtype=np.float64)
    start64 = np.asarray(start, dtype=np.float64)
    goal64 = np.asarray(goal, dtype=np.float64)
    return (1.0 - positions)[:, None] * start64 + positions[:, None] * goal64


def mean_waypoint_distance_m(
    generated: np.ndarray,
    expert: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    height: int = 256,
    width: int = 256,
) -> float:
    generated_row, generated_col = denormalize_xy(generated, height, width)
    expert_row, expert_col = denormalize_xy(expert, height, width)
    distance = np.hypot((generated_row - expert_row) * spacing_y_m, (generated_col - expert_col) * spacing_x_m)
    return float(np.mean(distance))


def max_waypoint_error_m(
    generated: np.ndarray,
    expert: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    height: int = 256,
    width: int = 256,
) -> float:
    """Largest single-waypoint distance between a generated curve and the expert, in metres."""
    generated_row, generated_col = denormalize_xy(generated, height, width)
    expert_row, expert_col = denormalize_xy(expert, height, width)
    distance = np.hypot((generated_row - expert_row) * spacing_y_m, (generated_col - expert_col) * spacing_x_m)
    return float(np.max(distance))


def assess_normalized_path(
    generated: np.ndarray,
    start_rc: tuple[int, int] | np.ndarray,
    goal_rc: tuple[int, int] | np.ndarray,
    risk: np.ndarray,
    obstacle: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    beta: float,
    height: int = 256,
    width: int = 256,
) -> dict[str, Any]:
    """Score one generated curve. Endpoints are not snapped or clamped."""
    curve = np.asarray(generated, dtype=np.float64)
    rows, cols = denormalize_xy(curve, height, width)
    points = np.column_stack([rows, cols])
    start = np.asarray(start_rc, dtype=np.float64)
    goal = np.asarray(goal_rc, dtype=np.float64)
    start_error = math.hypot((points[0, 0] - start[0]) * spacing_y_m, (points[0, 1] - start[1]) * spacing_x_m)
    goal_error = math.hypot((points[-1, 0] - goal[0]) * spacing_y_m, (points[-1, 1] - goal[1]) * spacing_x_m)
    assessed = assess_polyline(points, np.asarray(obstacle) == 0, spacing_x_m, spacing_y_m, risk)
    reasons = list(assessed["reasons"])
    length = float(assessed["length_m"])
    accumulated = float(assessed["accumulated_risk"])
    objective = length + float(beta) * accumulated if math.isfinite(length) and math.isfinite(accumulated) else math.nan
    outside = int(np.count_nonzero(np.any(np.abs(curve) > 1.0 + 1e-5, axis=1)))
    return {
        "collision_free": bool(assessed["ok"]),
        "collision": "collision" in reasons,
        "out_of_bounds": "out_of_bounds" in reasons,
        "reasons": reasons,
        "length_m": length,
        "accumulated_risk": accumulated,
        "objective": objective,
        "endpoint_error_m": float(max(start_error, goal_error)),
        "waypoints_outside_normalized_square": outside,
    }


def relative_cost(generated_objective: float, reference_objective: float) -> float:
    if not math.isfinite(generated_objective) or not math.isfinite(reference_objective) or reference_objective == 0.0:
        return math.nan
    return float((generated_objective - reference_objective) / reference_objective)


def finite_mean(values: list[float]) -> float:
    usable = [float(value) for value in values if math.isfinite(float(value))]
    if not usable:
        return math.nan
    return float(np.mean(usable))


def finite_median(values: list[float]) -> float:
    usable = [float(value) for value in values if math.isfinite(float(value))]
    if not usable:
        return math.nan
    return float(np.median(usable))
