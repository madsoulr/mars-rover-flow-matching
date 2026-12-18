"""Expert-path representation: preferences, resampling, and continuous checks.

Raw A* paths stay the authoritative grid solutions. Arc-length resampling
places a fixed number of waypoints along that polyline. It is uniform in
projected distance, not in physical time, and it does not preserve discrete
A* optimality.

Normalized coordinates use the patch grid, not each trajectory's bounding box.
For width W and height H:

    x = 2 * col / (W - 1) - 1
    y = 1 - 2 * row / (H - 1)

Corner-pixel centers map to the boundary of [-1, 1], and positive y is north.

Preference labels use one global reference beta, not a per-pair rescaling:

    p_linear = beta / beta_reference
    p_log = log1p(beta) / log1p(beta_reference)

    beta = p_linear * beta_reference
    beta = expm1(p_log * log1p(beta_reference))
"""

from __future__ import annotations

import hashlib
import math
from typing import Optional

import numpy as np

BETA_REFERENCE = 30.0
RISK_RELATIVE_FLOOR = 1e-3


def linear_preference(beta: float, reference: float = BETA_REFERENCE) -> float:
    value = float(beta)
    limit = float(reference)
    if not math.isfinite(value) or value < 0.0 or value > limit:
        raise ValueError(f"beta {beta} is outside [0, {reference}]")
    return value / limit


def beta_from_linear(preference: float, reference: float = BETA_REFERENCE) -> float:
    value = float(preference)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("linear preference must lie in [0, 1]")
    return value * float(reference)


def log_preference(beta: float, reference: float = BETA_REFERENCE) -> float:
    value = float(beta)
    limit = float(reference)
    if not math.isfinite(value) or value < 0.0 or value > limit:
        raise ValueError(f"beta {beta} is outside [0, {reference}]")
    return math.log1p(value) / math.log1p(limit)


def beta_from_log(preference: float, reference: float = BETA_REFERENCE) -> float:
    value = float(preference)
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        raise ValueError("logarithmic preference must lie in [0, 1]")
    return math.expm1(value * math.log1p(float(reference)))


def normalize_rc(rows: np.ndarray, cols: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return float64 (..., 2) array of normalized (x, y)."""
    if height < 2 or width < 2:
        raise ValueError("normalization needs at least 2 rows and 2 columns")
    y = 1.0 - 2.0 * np.asarray(rows, dtype=np.float64) / float(height - 1)
    x = 2.0 * np.asarray(cols, dtype=np.float64) / float(width - 1) - 1.0
    return np.stack([x, y], axis=-1)


def denormalize_xy(normalized: np.ndarray, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of normalize_rc. Returns row, col."""
    xy = np.asarray(normalized, dtype=np.float64)
    cols = (xy[..., 0] + 1.0) * float(width - 1) / 2.0
    rows = (1.0 - xy[..., 1]) * float(height - 1) / 2.0
    return rows, cols


def path_identity(path_rc: np.ndarray) -> bytes:
    """SHA-256 of the little-endian int32 row/column polyline."""
    packed = np.ascontiguousarray(np.rint(path_rc), dtype=np.int32).tobytes()
    return hashlib.sha256(packed).digest()


def _segment_lengths(points: np.ndarray, spacing_x_m: float, spacing_y_m: float) -> np.ndarray:
    delta = np.diff(np.asarray(points, dtype=np.float64), axis=0)
    return np.hypot(delta[:, 0] * float(spacing_y_m), delta[:, 1] * float(spacing_x_m))


def resample_polyline(
    points_rc: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    n_waypoints: int,
) -> tuple[np.ndarray, float, bool]:
    """Uniform arc-length samples on a piecewise-linear path.

    The first and last samples are the original endpoints. Zero-length
    segments do not advance the cumulative distance. A path with no positive
    length is marked degenerate and repeated, not replaced by zeros.
    """
    if n_waypoints < 2:
        raise ValueError("n_waypoints must be at least 2")
    points = np.asarray(points_rc, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError("a path needs shape (N, 2)")
    if points.shape[0] == 1:
        return np.repeat(points, n_waypoints, axis=0), 0.0, True
    lengths = _segment_lengths(points, spacing_x_m, spacing_y_m)
    cumulative = np.concatenate([np.zeros(1), np.cumsum(lengths)])
    total = float(cumulative[-1])
    if total <= 0.0 or not math.isfinite(total):
        return np.repeat(points[:1], n_waypoints, axis=0), 0.0, True
    targets = np.linspace(0.0, total, n_waypoints)
    index = np.searchsorted(cumulative, targets, side="right") - 1
    index = np.clip(index, 0, lengths.shape[0] - 1)
    # A target that lands on a vertex after zero-length segments still has a
    # non-negative alpha. Zero denominators are vertices, so alpha stays 0.
    denom = lengths[index]
    alpha = np.zeros(n_waypoints, dtype=np.float64)
    positive = denom > 0.0
    alpha[positive] = (targets[positive] - cumulative[index[positive]]) / denom[positive]
    alpha = np.clip(alpha, 0.0, 1.0)
    delta = np.diff(points, axis=0)
    sampled = points[index] + alpha[:, None] * delta[index]
    sampled[0] = points[0]
    sampled[-1] = points[-1]
    return sampled, total, False


def _crossing_times(origin: float, delta: float, eps: float) -> list[float]:
    if abs(delta) <= eps:
        return []
    lo = min(origin, origin + delta)
    hi = max(origin, origin + delta)
    start = math.ceil(lo - eps)
    stop = math.floor(hi + eps)
    times = []
    for line in range(start, stop + 1):
        time = (line - origin) / delta
        if -eps <= time <= 1.0 + eps:
            times.append(min(1.0, max(0.0, time)))
    return times


def supercover_cells(row0: float, col0: float, row1: float, col1: float, eps: float = 1e-9) -> list[tuple[int, int]]:
    """Grid cells touched by the closed segment, including corner contacts.

    Cell (row, col) covers row in [row-0.5, row+0.5) and col in [col-0.5, col+0.5).
    A segment that passes through a grid corner also includes the side cells,
    which is the continuous form of the planner's no-corner-cutting rule.
    """
    x0 = float(col0) + 0.5
    y0 = float(row0) + 0.5
    x1 = float(col1) + 0.5
    y1 = float(row1) + 0.5
    dx = x1 - x0
    dy = y1 - y0
    times = [0.0, 1.0]
    times.extend(_crossing_times(x0, dx, eps))
    times.extend(_crossing_times(y0, dy, eps))
    times = sorted(times)
    unique = [times[0]]
    for time in times[1:]:
        if time - unique[-1] > eps:
            unique.append(time)
    cells: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    def add(col_index: int, row_index: int) -> None:
        key = (row_index, col_index)
        if key not in seen:
            seen.add(key)
            cells.append(key)

    def add_point(x_value: float, y_value: float) -> None:
        x_on = abs(x_value - round(x_value)) <= 1e-8
        y_on = abs(y_value - round(y_value)) <= 1e-8
        if x_on and y_on:
            ix = int(round(x_value))
            iy = int(round(y_value))
            add(ix - 1, iy - 1)
            add(ix, iy - 1)
            add(ix - 1, iy)
            add(ix, iy)
            return
        if x_on:
            ix = int(round(x_value))
            iy = math.floor(y_value)
            add(ix - 1, iy)
            add(ix, iy)
            return
        if y_on:
            iy = int(round(y_value))
            ix = math.floor(x_value)
            add(ix, iy - 1)
            add(ix, iy)
            return
        add(math.floor(x_value), math.floor(y_value))

    for left, right in zip(unique, unique[1:]):
        mid = 0.5 * (left + right)
        add_point(x0 + mid * dx, y0 + mid * dy)
    for time in unique:
        add_point(x0 + time * dx, y0 + time * dy)
    if abs(dx) <= eps and abs(x0 - round(x0)) <= 1e-8:
        ix = int(round(x0))
        y_lo, y_hi = sorted((y0, y1))
        for iy in range(math.floor(y_lo), math.floor(y_hi) + 1):
            add(ix - 1, iy)
            add(ix, iy)
    if abs(dy) <= eps and abs(y0 - round(y0)) <= 1e-8:
        iy = int(round(y0))
        x_lo, x_hi = sorted((x0, x1))
        for ix in range(math.floor(x_lo), math.floor(x_hi) + 1):
            add(ix, iy - 1)
            add(ix, iy)
    return cells


def assess_polyline(
    points_rc: np.ndarray,
    traversable: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    risk: Optional[np.ndarray] = None,
) -> dict[str, object]:
    """Feasibility and continuous length/risk of one polyline.

    Risk is the sum of traversed length inside each supercover cell times that
    cell's risk. Corner-only contacts add the cell to the collision test and
    add no length. This matches the discrete endpoint-average risk on a
    center-to-center grid step, and it never reads a cell the segment does
    not touch.
    """
    points = np.asarray(points_rc, dtype=np.float64)
    grid = np.asarray(traversable, dtype=bool)
    height, width = grid.shape
    reasons: list[str] = []
    if points.shape[0] == 0:
        return {
            "ok": False,
            "reasons": ["empty_path"],
            "length_m": math.nan,
            "accumulated_risk": math.nan,
            "cells": [],
        }
    length = 0.0
    accumulated = 0.0
    risk_defined = risk is not None
    touched: list[tuple[int, int]] = []
    for index in range(points.shape[0] - 1):
        row0, col0 = float(points[index, 0]), float(points[index, 1])
        row1, col1 = float(points[index + 1, 0]), float(points[index + 1, 1])
        segment = math.hypot((row1 - row0) * spacing_y_m, (col1 - col0) * spacing_x_m)
        cells = supercover_cells(row0, col0, row1, col1)
        touched.extend(cells)
        if segment == 0.0:
            continue
        x0, y0 = col0 + 0.5, row0 + 0.5
        dx, dy = (col1 - col0), (row1 - row0)
        times = [0.0, 1.0]
        times.extend(_crossing_times(x0, dx, 1e-9))
        times.extend(_crossing_times(y0, dy, 1e-9))
        unique = sorted(times)
        compact = [unique[0]]
        for time in unique[1:]:
            if time - compact[-1] > 1e-9:
                compact.append(time)
        for left, right in zip(compact, compact[1:]):
            mid = 0.5 * (left + right)
            cell_col = math.floor(x0 + mid * dx)
            cell_row = math.floor(y0 + mid * dy)
            piece = (right - left) * segment
            length += piece
            if risk_defined and 0 <= cell_row < height and 0 <= cell_col < width and np.isfinite(risk[cell_row, cell_col]):
                accumulated += piece * float(risk[cell_row, cell_col])
            elif risk_defined:
                accumulated = math.nan
    # Endpoints and corner contacts.
    if points.shape[0] == 1:
        touched.extend(supercover_cells(float(points[0, 0]), float(points[0, 1]), float(points[0, 0]), float(points[0, 1])))
    out_of_bounds = False
    collision = False
    for row, col in touched:
        if row < 0 or col < 0 or row >= height or col >= width:
            out_of_bounds = True
        elif not bool(grid[row, col]):
            collision = True
    if out_of_bounds:
        reasons.append("out_of_bounds")
    if collision:
        reasons.append("collision")
    if risk_defined and not math.isfinite(accumulated) and not reasons:
        reasons.append("non_finite_risk")
    return {
        "ok": not reasons,
        "reasons": reasons,
        "length_m": length,
        "accumulated_risk": accumulated if risk_defined else math.nan,
        "cells": touched,
    }


def point_to_polyline_distance(
    row: float,
    col: float,
    polyline: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
) -> float:
    """Distance in projected metres from one point to a piecewise-linear path."""
    points = np.asarray(polyline, dtype=np.float64)
    if points.shape[0] == 1:
        return float(math.hypot((points[0, 0] - row) * spacing_y_m, (points[0, 1] - col) * spacing_x_m))
    best = math.inf
    px = col * spacing_x_m
    py = row * spacing_y_m
    for index in range(points.shape[0] - 1):
        ax = points[index, 1] * spacing_x_m
        ay = points[index, 0] * spacing_y_m
        bx = points[index + 1, 1] * spacing_x_m
        by = points[index + 1, 0] * spacing_y_m
        vx = bx - ax
        vy = by - ay
        denom = vx * vx + vy * vy
        if denom <= 0.0:
            distance = math.hypot(px - ax, py - ay)
        else:
            weight = ((px - ax) * vx + (py - ay) * vy) / denom
            weight = min(1.0, max(0.0, weight))
            distance = math.hypot(px - (ax + weight * vx), py - (ay + weight * vy))
        if distance < best:
            best = distance
    return float(best)


def chord_deviation_m(
    raw_rc: np.ndarray,
    resampled_rc: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
) -> float:
    """Max distance from raw vertices to the resampled polyline, in metres."""
    return max(
        point_to_polyline_distance(float(point[0]), float(point[1]), resampled_rc, spacing_x_m, spacing_y_m)
        for point in np.asarray(raw_rc, dtype=np.float64)
    )


def relative_change(new: float, reference: float, floor: float = RISK_RELATIVE_FLOOR) -> float:
    if not math.isfinite(new) or not math.isfinite(reference) or abs(reference) < floor:
        return math.nan
    return (new - reference) / reference


def percentile_summary(values: list[float]) -> dict[str, float]:
    array = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "median": math.nan, "p95": math.nan, "p99": math.nan, "min": math.nan, "max": math.nan}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }
