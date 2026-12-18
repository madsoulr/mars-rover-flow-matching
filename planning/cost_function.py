"""Preference-conditioned edge costs on the 8-connected terrain grid.

Path length L is the sum of projected movement distances. Accumulated terrain
risk R is the sum of edge_distance times the mean of the two endpoint risk
values. The scalarized objective is

    J(beta) = L + beta * R

which gives the edge cost

    distance_ij * (1 + beta * (risk_i + risk_j) / 2).

Risk is the frozen geometric proxy from Terrain Preprocessing v1.0. R is a
distance-integrated geometric risk, not a probability of rover failure.
beta = 0 is the shortest-path baseline. Larger beta is more risk-averse.
Those labels are not claims of physical travel time or provable safety.

Array indices used by the search are (row, column). Row 0 is the northern
edge and column 0 is the western edge. Projected Cartesian coordinates are
(x, y) = (easting, northing) in metres. Movement distances use the absolute
pixel spacing, not the signed affine terms.
"""

from __future__ import annotations

import math

import numpy as np

# Fixed neighbor order: N, NE, E, SE, S, SW, W, NW. Rows increase south.
NEIGHBOR_STEPS = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)

# Objective agreement between the search accumulation and a path walk.
COST_ABSOLUTE_TOLERANCE = 1e-8
COST_RELATIVE_TOLERANCE = 1e-9


def require_beta(beta: float) -> float:
    """Return beta when it is finite and non-negative."""
    value = float(beta)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"beta must be finite and non-negative, got {beta}")
    return value


def require_spacing(spacing_x_m: float, spacing_y_m: float) -> tuple[float, float]:
    spacing_x = float(spacing_x_m)
    spacing_y = float(spacing_y_m)
    if spacing_x <= 0.0 or spacing_y <= 0.0 or not math.isfinite(spacing_x) or not math.isfinite(spacing_y):
        raise ValueError("pixel spacing must be finite and positive")
    return spacing_x, spacing_y


def step_distance(row_step: int, col_step: int, spacing_x_m: float, spacing_y_m: float) -> float:
    """Projected length of one grid step. Row steps use the Y spacing."""
    if row_step == 0 and col_step == 0:
        raise ValueError("a movement step cannot be zero")
    if abs(row_step) > 1 or abs(col_step) > 1:
        raise ValueError("only orthogonal and diagonal neighbor steps are legal")
    spacing_x, spacing_y = require_spacing(spacing_x_m, spacing_y_m)
    return float(math.hypot(row_step * spacing_y, col_step * spacing_x))


def diagonal_distance(spacing_x_m: float, spacing_y_m: float) -> float:
    spacing_x, spacing_y = require_spacing(spacing_x_m, spacing_y_m)
    return float(math.hypot(spacing_x, spacing_y))


def minimum_move_distance(
    row_steps: int,
    col_steps: int,
    spacing_x_m: float,
    spacing_y_m: float,
) -> float:
    """Shortest 8-connected path length on an empty grid.

    When the X and Y spacings are equal this is the octile distance. When
    they differ it is the same empty-grid optimum: as many diagonal steps as
    the smaller axis count, then orthogonal steps on the remaining axis.
    Diagonal cost is the Euclidean length of one diagonal step, which is
    always cheaper than the two orthogonal steps it replaces.
    """
    spacing_x, spacing_y = require_spacing(spacing_x_m, spacing_y_m)
    dr = abs(int(row_steps))
    dc = abs(int(col_steps))
    diagonal = math.hypot(spacing_x, spacing_y)
    if dr >= dc:
        return dc * diagonal + (dr - dc) * spacing_y
    return dr * diagonal + (dc - dr) * spacing_x


def edge_cost(distance_m: float, risk_i: float, risk_j: float, beta: float) -> float:
    """Positive cost of one legal edge. Risk values are not modified."""
    distance = float(distance_m)
    if distance <= 0.0 or not math.isfinite(distance):
        raise ValueError("edge distance must be finite and positive")
    weight = require_beta(beta)
    mean_risk = 0.5 * (float(risk_i) + float(risk_j))
    multiplier = 1.0 + weight * mean_risk
    if not math.isfinite(multiplier) or multiplier <= 0.0:
        raise ValueError("edge cost multiplier must be finite and positive")
    return distance * multiplier


def cell_cost_multiplier(risk: float, beta: float) -> float:
    """1 + beta * risk. At beta = 5 this is the frozen base_cost multiplier."""
    return 1.0 + require_beta(beta) * float(risk)


def edge_cost_from_endpoint_multipliers(
    distance_m: float,
    multiplier_i: float,
    multiplier_j: float,
) -> float:
    """Distance times the average of the two endpoint cell multipliers."""
    distance = float(distance_m)
    average = 0.5 * (float(multiplier_i) + float(multiplier_j))
    if distance <= 0.0 or average <= 0.0 or not math.isfinite(distance * average):
        raise ValueError("endpoint-multiplier edge cost must be finite and positive")
    return distance * average


def costs_agree(left: float, right: float, atol: float = COST_ABSOLUTE_TOLERANCE, rtol: float = COST_RELATIVE_TOLERANCE) -> bool:
    if not math.isfinite(left) or not math.isfinite(right):
        return False
    return abs(left - right) <= atol + rtol * max(abs(left), abs(right))


def is_legal_step(traversable: np.ndarray, row: int, col: int, row_step: int, col_step: int) -> bool:
    """True when the step stays in bounds, enters a free cell, and does not cut a corner.

    A diagonal step is legal only when both adjacent orthogonal cells are
    traversable. That is the corner-cutting restriction.
    """
    if row_step == 0 and col_step == 0:
        return False
    if abs(row_step) > 1 or abs(col_step) > 1:
        return False
    height, width = traversable.shape
    next_row = row + row_step
    next_col = col + col_step
    if next_row < 0 or next_col < 0 or next_row >= height or next_col >= width:
        return False
    if not bool(traversable[next_row, next_col]):
        return False
    if row_step != 0 and col_step != 0:
        if not bool(traversable[row + row_step, col]) or not bool(traversable[row, col + col_step]):
            return False
    return True
