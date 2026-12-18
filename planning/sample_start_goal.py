"""Reproducible start-goal sampling on one terrain patch.

Endpoints are free cells inside a boundary margin and inside the same
4-connected free component. With the planner's corner-cutting rule, a
diagonal step is legal only when both orthogonal side cells are free, so
those diagonals do not add connectivity beyond the 4-connected free grid.
Distance bins use the Euclidean distance between pixel centers. An infeasible
bin is reported and its distance limits are left unchanged.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

# 4-connected structure. Center and orthogonal neighbors, not diagonals.
CONNECTIVITY_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)


@dataclass(frozen=True)
class DistanceBin:
    name: str
    min_m: float
    max_m: float
    count: int
    max_inclusive: bool = False


@dataclass(frozen=True)
class EndpointPair:
    pair_id: str
    start: tuple[int, int]
    goal: tuple[int, int]
    euclidean_m: float
    category: str
    component: int


@dataclass
class SamplingResult:
    pairs: list[EndpointPair]
    attempts: dict[str, int]
    obtained: dict[str, int]
    requested: dict[str, int]
    failures: list[str]


def patch_sampling_seed(master_seed: int, patch_id: str) -> int:
    """Stable per-patch seed. Independent of dict order and process hash salt."""
    digest = hashlib.sha256(f"{int(master_seed)}:{patch_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def euclidean_meters(
    start: tuple[int, int],
    goal: tuple[int, int],
    spacing_x_m: float,
    spacing_y_m: float,
) -> float:
    row_delta = (goal[0] - start[0]) * float(spacing_y_m)
    col_delta = (goal[1] - start[1]) * float(spacing_x_m)
    return float(np.hypot(row_delta, col_delta))


def _in_bin(distance_m: float, spec: DistanceBin) -> bool:
    if distance_m < spec.min_m:
        return False
    if spec.max_inclusive:
        return distance_m <= spec.max_m
    return distance_m < spec.max_m


def sample_start_goal(
    traversable: np.ndarray,
    spacing_x_m: float,
    spacing_y_m: float,
    bins: list[DistanceBin],
    *,
    margin_pixels: int = 5,
    master_seed: int = 42,
    patch_id: str = "patch",
    max_attempts: int = 20000,
) -> SamplingResult:
    """Sample endpoint pairs. Does not prefer high risk-contrast cells."""
    if margin_pixels < 0:
        raise ValueError("margin_pixels must be non-negative")
    grid = np.asarray(traversable, dtype=bool)
    height, width = grid.shape
    if margin_pixels * 2 >= height or margin_pixels * 2 >= width:
        raise ValueError("margin leaves no interior cells")
    labels, _n = ndimage.label(grid, structure=CONNECTIVITY_4)
    interior = np.zeros(grid.shape, dtype=bool)
    interior[margin_pixels : height - margin_pixels, margin_pixels : width - margin_pixels] = True
    candidate_rows, candidate_cols = np.nonzero(grid & interior)
    pairs: list[EndpointPair] = []
    attempts = {spec.name: 0 for spec in bins}
    obtained = {spec.name: 0 for spec in bins}
    requested = {spec.name: spec.count for spec in bins}
    failures: list[str] = []
    if candidate_rows.size < 2:
        for spec in bins:
            failures.append(
                f"{spec.name}: obtained 0 of {spec.count}; the margin interior has fewer than 2 free cells. "
                "The distance limits were not changed."
            )
        return SamplingResult(pairs, attempts, obtained, requested, failures)

    component_ids = labels[candidate_rows, candidate_cols]
    groups: dict[int, np.ndarray] = {}
    for component in np.unique(component_ids):
        groups[int(component)] = np.flatnonzero(component_ids == component)

    rng = np.random.default_rng(patch_sampling_seed(master_seed, patch_id))
    used: set[tuple[int, int, int, int]] = set()
    pair_index = 0
    for spec in bins:
        got = 0
        tries = 0
        while got < spec.count and tries < max_attempts:
            tries += 1
            start_index = int(rng.integers(0, candidate_rows.size))
            component = int(component_ids[start_index])
            members = groups[component]
            if members.size < 2:
                continue
            goal_index = int(members[int(rng.integers(0, members.size))])
            if goal_index == start_index:
                continue
            start = (int(candidate_rows[start_index]), int(candidate_cols[start_index]))
            goal = (int(candidate_rows[goal_index]), int(candidate_cols[goal_index]))
            distance = euclidean_meters(start, goal, spacing_x_m, spacing_y_m)
            if not _in_bin(distance, spec):
                continue
            ordered = (start[0], start[1], goal[0], goal[1])
            reverse = (goal[0], goal[1], start[0], start[1])
            key = ordered if ordered <= reverse else reverse
            if key in used:
                continue
            used.add(key)
            pairs.append(
                EndpointPair(
                    pair_id=f"p{pair_index:02d}",
                    start=start,
                    goal=goal,
                    euclidean_m=distance,
                    category=spec.name,
                    component=component,
                )
            )
            pair_index += 1
            got += 1
        attempts[spec.name] = tries
        obtained[spec.name] = got
        if got < spec.count:
            failures.append(
                f"{spec.name}: obtained {got} of {spec.count} after {tries} attempts "
                f"for Euclidean distances [{spec.min_m:g}, {spec.max_m:g}"
                f"{']' if spec.max_inclusive else ')' } m. The distance limits were not changed."
            )
    return SamplingResult(pairs, attempts, obtained, requested, failures)
