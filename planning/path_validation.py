"""Independent checks for a planned grid path.

Invalid or incomplete paths return ok=False and a list of reasons. They are
not rewritten into a passing result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from planning.cost_function import NEIGHBOR_STEPS, costs_agree, is_legal_step, step_distance
from planning.path_metrics import edge_cost_sum


@dataclass
class ValidationResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    path_length_m: float = float("nan")
    accumulated_risk: float = float("nan")
    objective_cost: float = float("nan")


def validate_path(
    path: np.ndarray,
    traversable: np.ndarray,
    risk: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    spacing_x_m: float,
    spacing_y_m: float,
    beta: float,
    reported_cost: float,
    *,
    success: bool,
) -> ValidationResult:
    reasons: list[str] = []
    if not success:
        reasons.append("planner_reported_failure")
    if path.ndim != 2 or path.shape[1] != 2 or path.shape[0] == 0:
        reasons.append("missing_path")
        return ValidationResult(False, reasons)
    height, width = traversable.shape
    start_row, start_col = int(start[0]), int(start[1])
    goal_row, goal_col = int(goal[0]), int(goal[1])
    if int(path[0, 0]) != start_row or int(path[0, 1]) != start_col:
        reasons.append("wrong_start")
    if int(path[-1, 0]) != goal_row or int(path[-1, 1]) != goal_col:
        reasons.append("wrong_goal")
    allowed = set(NEIGHBOR_STEPS)
    for index in range(path.shape[0]):
        row = int(path[index, 0])
        col = int(path[index, 1])
        if row < 0 or col < 0 or row >= height or col >= width:
            reasons.append("out_of_bounds")
            break
        if not bool(traversable[row, col]):
            reasons.append("blocked_cell")
            break
        if not np.isfinite(risk[row, col]):
            reasons.append("non_finite_risk")
            break
        if index == 0:
            continue
        previous_row = int(path[index - 1, 0])
        previous_col = int(path[index - 1, 1])
        row_step = row - previous_row
        col_step = col - previous_col
        if (row_step, col_step) not in allowed:
            reasons.append("illegal_step")
            break
        if not is_legal_step(traversable, previous_row, previous_col, row_step, col_step):
            reasons.append("corner_cut_or_blocked_step")
            break
    if reasons:
        return ValidationResult(False, reasons)
    length = 0.0
    accumulated = 0.0
    for index in range(path.shape[0] - 1):
        row_i, col_i = int(path[index, 0]), int(path[index, 1])
        row_j, col_j = int(path[index + 1, 0]), int(path[index + 1, 1])
        distance = step_distance(row_j - row_i, col_j - col_i, spacing_x_m, spacing_y_m)
        length += distance
        accumulated += distance * 0.5 * (float(risk[row_i, col_i]) + float(risk[row_j, col_j]))
    objective = length + float(beta) * accumulated
    walked = edge_cost_sum(path, risk, spacing_x_m, spacing_y_m, beta)
    if not costs_agree(objective, walked):
        reasons.append("metric_cost_mismatch")
    if not costs_agree(objective, float(reported_cost)):
        reasons.append("reported_cost_mismatch")
    return ValidationResult(not reasons, reasons, length, accumulated, objective)
