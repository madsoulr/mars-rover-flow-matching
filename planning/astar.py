"""Deterministic 8-connected A* on a terrain patch.

The search state is integer (row, column). The objective is the
preference-conditioned edge cost in planning.cost_function. With a consistent
heuristic, the first time the goal is dequeued its path is optimal for that
grid objective, within floating-point accumulation. This is discrete grid
optimality. It is not continuous-space optimality and it is not
rover-kinematic optimality.

The heuristic is the empty-grid 8-connected distance. It is the octile
distance when pixel spacing is square. Because beta >= 0 and traversable risk
is >= 0, every edge costs at least its movement distance, so the distance
heuristic is admissible and consistent. It is not multiplied by a factor
greater than one.

Dijkstra mode uses the same graph and edge costs with a zero heuristic.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import heapq

import numpy as np

from planning.cost_function import (
    NEIGHBOR_STEPS,
    costs_agree,
    minimum_move_distance,
    require_beta,
    require_spacing,
    step_distance,
)


@dataclass
class PlanResult:
    status: str
    success: bool
    path: np.ndarray
    objective_cost: float
    path_length_m: float
    accumulated_risk: float
    search_cost: float
    expanded: int
    runtime_s: float
    heuristic: str
    beta: float


def _empty_path() -> np.ndarray:
    return np.zeros((0, 2), dtype=np.int32)


def _failure(
    status: str,
    beta: float,
    heuristic: str,
    expanded: int,
    runtime_s: float,
) -> PlanResult:
    return PlanResult(
        status=status,
        success=False,
        path=_empty_path(),
        objective_cost=math.nan,
        path_length_m=math.nan,
        accumulated_risk=math.nan,
        search_cost=math.nan,
        expanded=expanded,
        runtime_s=runtime_s,
        heuristic=heuristic,
        beta=beta,
    )


def _walk_objective(
    path: np.ndarray,
    risk: np.ndarray,
    spacing_x: float,
    spacing_y: float,
    beta: float,
) -> tuple[float, float, float]:
    length = 0.0
    accumulated = 0.0
    for index in range(path.shape[0] - 1):
        row_i = int(path[index, 0])
        col_i = int(path[index, 1])
        row_j = int(path[index + 1, 0])
        col_j = int(path[index + 1, 1])
        distance = step_distance(row_j - row_i, col_j - col_i, spacing_x, spacing_y)
        length += distance
        accumulated += distance * 0.5 * (float(risk[row_i, col_i]) + float(risk[row_j, col_j]))
    return length, accumulated, length + beta * accumulated


def plan_path(
    traversable: np.ndarray,
    risk: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    spacing_x_m: float,
    spacing_y_m: float,
    beta: float,
    heuristic: str = "octile",
) -> PlanResult:
    """Plan one optimal grid path. heuristic is 'octile' or 'dijkstra'."""
    if heuristic not in {"octile", "dijkstra"}:
        raise ValueError("heuristic must be 'octile' or 'dijkstra'")
    weight = require_beta(beta)
    spacing_x, spacing_y = require_spacing(spacing_x_m, spacing_y_m)
    grid = np.asarray(traversable, dtype=bool)
    risk64 = np.asarray(risk, dtype=np.float64)
    if grid.shape != risk64.shape or grid.ndim != 2:
        raise ValueError("traversable and risk must be 2-D arrays of the same shape")
    if np.any(grid & ~np.isfinite(risk64)):
        raise ValueError("every traversable cell must have a finite risk value")
    if np.any(grid & (risk64 < 0.0)):
        raise ValueError("traversable risk must be non-negative so the distance heuristic stays admissible")

    height, width = grid.shape
    start_row, start_col = int(start[0]), int(start[1])
    goal_row, goal_col = int(goal[0]), int(goal[1])
    started = time.perf_counter()

    def inside(row: int, col: int) -> bool:
        return 0 <= row < height and 0 <= col < width

    if not inside(start_row, start_col) or not bool(grid[start_row, start_col]):
        return _failure("invalid_start", weight, heuristic, 0, time.perf_counter() - started)
    if not inside(goal_row, goal_col) or not bool(grid[goal_row, goal_col]):
        return _failure("invalid_goal", weight, heuristic, 0, time.perf_counter() - started)

    use_heuristic = heuristic == "octile"
    step_lengths = np.array(
        [step_distance(int(dr), int(dc), spacing_x, spacing_y) for dr, dc in NEIGHBOR_STEPS],
        dtype=np.float64,
    )
    node_count = height * width
    start_index = start_row * width + start_col
    goal_index = goal_row * width + goal_col
    g_score = np.full(node_count, np.inf, dtype=np.float64)
    parent = np.full(node_count, -1, dtype=np.int32)
    closed = np.zeros(node_count, dtype=np.uint8)
    traversable_flat = grid.ravel()
    risk_flat = risk64.ravel()
    g_score[start_index] = 0.0

    def heuristic_distance(row: int, col: int) -> float:
        if not use_heuristic:
            return 0.0
        return minimum_move_distance(goal_row - row, goal_col - col, spacing_x, spacing_y)

    # (f, insertion order, node). Insertion order is the deterministic tie break.
    heap: list[tuple[float, int, int]] = [(heuristic_distance(start_row, start_col), 0, start_index)]
    tie = 1
    expanded = 0
    reached = False
    search_started = time.perf_counter()
    while heap:
        _, _, node = heapq.heappop(heap)
        if closed[node]:
            continue
        closed[node] = 1
        expanded += 1
        if node == goal_index:
            reached = True
            break
        row = node // width
        col = node - row * width
        risk_here = float(risk_flat[node])
        g_here = float(g_score[node])
        for neighbor_index, (row_step, col_step) in enumerate(NEIGHBOR_STEPS):
            next_row = row + row_step
            next_col = col + col_step
            if next_row < 0 or next_col < 0 or next_row >= height or next_col >= width:
                continue
            nxt = next_row * width + next_col
            if not traversable_flat[nxt]:
                continue
            if row_step != 0 and col_step != 0:
                side_row = (row + row_step) * width + col
                side_col = row * width + (col + col_step)
                if not traversable_flat[side_row] or not traversable_flat[side_col]:
                    continue
            distance = float(step_lengths[neighbor_index])
            multiplier = 1.0 + weight * 0.5 * (risk_here + float(risk_flat[nxt]))
            tentative = g_here + distance * multiplier
            if tentative < g_score[nxt]:
                g_score[nxt] = tentative
                parent[nxt] = node
                next_h = heuristic_distance(next_row, next_col)
                heapq.heappush(heap, (tentative + next_h, tie, nxt))
                tie += 1
    runtime = time.perf_counter() - search_started
    if not reached:
        return _failure("unreachable", weight, heuristic, expanded, runtime)

    nodes: list[int] = []
    node = goal_index
    guard = 0
    while node != -1 and guard <= node_count:
        nodes.append(node)
        node = int(parent[node])
        guard += 1
    if guard > node_count or not nodes or nodes[-1] != start_index:
        return _failure("invalid_parent", weight, heuristic, expanded, runtime)
    nodes.reverse()
    path = np.empty((len(nodes), 2), dtype=np.int32)
    for index, node in enumerate(nodes):
        path[index, 0] = node // width
        path[index, 1] = node - path[index, 0] * width
    length, accumulated, objective = _walk_objective(path, risk64, spacing_x, spacing_y, weight)
    search_cost = float(g_score[goal_index])
    if not costs_agree(objective, search_cost):
        return PlanResult(
            status="cost_mismatch",
            success=False,
            path=path,
            objective_cost=objective,
            path_length_m=length,
            accumulated_risk=accumulated,
            search_cost=search_cost,
            expanded=expanded,
            runtime_s=runtime,
            heuristic=heuristic,
            beta=weight,
        )
    return PlanResult(
        status="success",
        success=True,
        path=path,
        objective_cost=objective,
        path_length_m=length,
        accumulated_risk=accumulated,
        search_cost=search_cost,
        expanded=expanded,
        runtime_s=runtime,
        heuristic=heuristic,
        beta=weight,
    )
