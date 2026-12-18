"""Path metrics for one grid path.

Waypoint order is the sequence of grid cells. It is not a timestamp and it
is not a time parameterization.

Units:
- path_length_m: projected metres, sum of edge movement distances.
- accumulated_risk: metre-risk, sum of edge_distance * mean(endpoint risks).
  Risk itself is dimensionless. This integral is a geometric proxy.
- distance_weighted_mean_risk: accumulated_risk / path_length_m, dimensionless.
- max_risk: maximum node risk, dimensionless.
- mean_slope_deg, max_slope_deg: unweighted over visited nodes, degrees.
- mean_roughness_m, max_roughness_m: unweighted over visited nodes, metres.
- ascent_m, descent_m: sum of positive and negative elevation steps, metres.
- objective_cost: path_length_m + beta * accumulated_risk, in metres when
  beta is dimensionless.
- n_nodes: number of grid cells, including start and goal.
- runtime_s: search time in seconds.
- expanded: nodes dequeued for expansion, including the goal.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from planning.cost_function import edge_cost, step_distance


def _nan_metrics(beta: float, runtime_s: float, expanded: int, success: bool, valid: bool, status: str) -> dict[str, Any]:
    nan = math.nan
    return {
        "path_length_m": nan,
        "accumulated_risk": nan,
        "distance_weighted_mean_risk": nan,
        "max_risk": nan,
        "mean_slope_deg": nan,
        "max_slope_deg": nan,
        "mean_roughness_m": nan,
        "max_roughness_m": nan,
        "ascent_m": nan,
        "descent_m": nan,
        "objective_cost": nan,
        "n_nodes": 0,
        "runtime_s": float(runtime_s),
        "expanded": int(expanded),
        "success": bool(success),
        "valid": bool(valid),
        "status": status,
        "beta": float(beta),
    }


def metrics_from_path(
    path: np.ndarray,
    *,
    risk: np.ndarray,
    elevation: np.ndarray,
    slope: np.ndarray,
    roughness: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    beta: float,
    runtime_s: float,
    expanded: int,
    success: bool,
    valid: bool,
    status: str,
) -> dict[str, Any]:
    if not success or path.shape[0] == 0:
        return _nan_metrics(beta, runtime_s, expanded, success, valid, status)
    risks = []
    slopes = []
    roughs = []
    length = 0.0
    accumulated = 0.0
    ascent = 0.0
    descent = 0.0
    for index in range(path.shape[0]):
        row = int(path[index, 0])
        col = int(path[index, 1])
        risks.append(float(risk[row, col]))
        slopes.append(float(slope[row, col]))
        roughs.append(float(roughness[row, col]))
        if index == 0:
            continue
        previous_row = int(path[index - 1, 0])
        previous_col = int(path[index - 1, 1])
        distance = step_distance(row - previous_row, col - previous_col, spacing_x_m, spacing_y_m)
        length += distance
        accumulated += distance * 0.5 * (float(risk[previous_row, previous_col]) + float(risk[row, col]))
        drop = float(elevation[row, col]) - float(elevation[previous_row, previous_col])
        if drop > 0.0:
            ascent += drop
        elif drop < 0.0:
            descent += -drop
    weighted = accumulated / length if length > 0.0 else float(risks[0])
    return {
        "path_length_m": length,
        "accumulated_risk": accumulated,
        "distance_weighted_mean_risk": weighted,
        "max_risk": max(risks),
        "mean_slope_deg": float(np.mean(slopes)),
        "max_slope_deg": max(slopes),
        "mean_roughness_m": float(np.mean(roughs)),
        "max_roughness_m": max(roughs),
        "ascent_m": ascent,
        "descent_m": descent,
        "objective_cost": length + float(beta) * accumulated,
        "n_nodes": int(path.shape[0]),
        "runtime_s": float(runtime_s),
        "expanded": int(expanded),
        "success": True,
        "valid": bool(valid),
        "status": status,
        "beta": float(beta),
    }


def path_token(path: np.ndarray) -> bytes:
    return np.ascontiguousarray(path, dtype=np.int32).tobytes()


def edge_cost_sum(path: np.ndarray, risk: np.ndarray, spacing_x_m: float, spacing_y_m: float, beta: float) -> float:
    total = 0.0
    for index in range(path.shape[0] - 1):
        row_i, col_i = int(path[index, 0]), int(path[index, 1])
        row_j, col_j = int(path[index + 1, 0]), int(path[index + 1, 1])
        distance = step_distance(row_j - row_i, col_j - col_i, spacing_x_m, spacing_y_m)
        total += edge_cost(distance, float(risk[row_i, col_i]), float(risk[row_j, col_j]), beta)
    return total


def preference_record(
    rows: list[dict[str, Any]],
    *,
    length_atol: float = 1e-6,
    risk_atol: float = 1e-6,
    material_relative_change: float = 0.01,
    material_length_floor_m: float = 0.05,
    material_risk_floor: float = 0.05,
) -> dict[str, Any]:
    """Compare optimal paths of one start-goal pair across increasing beta.

    Exact optima of L + beta * R on a fixed graph have non-increasing R and
    non-decreasing L as beta increases. Tiny disagreements are recorded as
    numeric tolerance. Path-identity changes are counted separately from
    changes in length and accumulated risk.
    """
    ordered = sorted(rows, key=lambda item: float(item["beta"]))
    usable = [item for item in ordered if item.get("success") and item.get("valid")]
    tokens = [item["path_token"] for item in usable]
    unique_paths = len(set(tokens))
    outcome_keys = set()
    for item in usable:
        outcome_keys.add((round(float(item["path_length_m"]) / length_atol), round(float(item["accumulated_risk"]) / risk_atol)))
    risk_violation = 0.0
    length_violation = 0.0
    for earlier, later in zip(usable, usable[1:]):
        risk_delta = float(later["accumulated_risk"]) - float(earlier["accumulated_risk"])
        length_delta = float(earlier["path_length_m"]) - float(later["path_length_m"])
        risk_violation = max(risk_violation, risk_delta)
        length_violation = max(length_violation, length_delta)
    risk_monotone = risk_violation <= risk_atol
    length_monotone = length_violation <= length_atol
    adjacent_same = 0
    adjacent_total = 0
    for earlier, later in zip(usable, usable[1:]):
        adjacent_total += 1
        if earlier["path_token"] == later["path_token"]:
            adjacent_same += 1
    baseline = next((item for item in usable if float(item["beta"]) == 0.0), None)
    richest = usable[-1] if usable else None
    relative_risk = math.nan
    relative_length = math.nan
    material = False
    if baseline is not None and richest is not None and float(baseline["beta"]) == 0.0:
        base_length = float(baseline["path_length_m"])
        base_risk = float(baseline["accumulated_risk"])
        last_length = float(richest["path_length_m"])
        last_risk = float(richest["accumulated_risk"])
        if base_length > 0.0:
            relative_length = (last_length - base_length) / base_length
        if base_risk > risk_atol:
            relative_risk = (base_risk - last_risk) / base_risk
        length_change = last_length - base_length
        risk_change = base_risk - last_risk
        material = (
            (math.isfinite(relative_length) and relative_length >= material_relative_change and length_change >= material_length_floor_m)
            or (math.isfinite(relative_risk) and relative_risk >= material_relative_change and risk_change >= material_risk_floor)
        )
    saturated_beta = math.nan
    if usable:
        saturated_beta = float(usable[-1]["beta"])
        for index, item in enumerate(usable):
            later = usable[index:]
            if all(
                abs(float(other["accumulated_risk"]) - float(item["accumulated_risk"])) <= risk_atol
                and abs(float(other["path_length_m"]) - float(item["path_length_m"])) <= length_atol
                for other in later
            ):
                saturated_beta = float(item["beta"])
                break
    return {
        "n_success": len(usable),
        "n_requested": len(ordered),
        "n_unique_paths": unique_paths,
        "n_unique_metric_outcomes": len(outcome_keys),
        "risk_monotone": risk_monotone,
        "length_monotone": length_monotone,
        "risk_violation": risk_violation,
        "length_violation": length_violation,
        "adjacent_repeat_fraction": (adjacent_same / adjacent_total) if adjacent_total else math.nan,
        "relative_risk_reduction": relative_risk,
        "relative_length_increase": relative_length,
        "material_difference": material,
        "saturation_beta": saturated_beta,
        "complete": len(usable) == len(ordered) and len(ordered) > 0,
    }
