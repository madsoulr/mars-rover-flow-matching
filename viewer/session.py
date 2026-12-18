"""Checkpoint, terrain, and live inference for the viewer.

The mesh and the camera stay outside this module. Generating a path calls
MarsPathGenerator and does not read an expert trajectory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from viewer.presets import PRESET_SPECS
from evaluation.metrics import assess_normalized_path
from inference.generate_path import MarsPathGenerator
from planning.distance_field import signed_distance
from planning.patch_loader import load_index, pixel_center_coordinates
from planning.trajectory_processing import denormalize_xy, normalize_rc, supercover_cells
from training.dataset import PatchBundle

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "outputs" / "geometry_aware" / "best.pt"
TERRAIN_ROOT = ROOT / "data" / "patches" / "v1"
TRAJECTORY_ROOT = ROOT / "data" / "trajectories" / "v1"
INFERENCE_STEPS = 20
INFERENCE_METHOD = "euler"
COMPARE_BETAS = (0.0, 5.0, 10.0, 20.0, 30.0)
PATH_LIFT_M = 1.5

COMPARE_COLORS = {
    0.0: "#7eb6ff",
    5.0: "#ffd60a",
    10.0: "#ff9f1c",
    20.0: "#ff6b35",
    30.0: "#ff4d6d",
}


@dataclass
class Endpoint:
    row: int
    col: int
    east: float
    north: float
    elevation: float

    @property
    def rc(self) -> tuple[int, int]:
        return (self.row, self.col)


@dataclass
class PathResult:
    trajectory: np.ndarray
    frames: list[np.ndarray]
    beta: float
    seed: int
    runtime_s: float
    length_m: float
    accumulated_risk: float
    mean_risk: float
    objective: float
    min_clearance_m: float
    collision_free: bool
    reasons: list[str]
    invalid_segments: np.ndarray


def _finite(value: float) -> float:
    number = float(value)
    return number if np.isfinite(number) else float("nan")


def world_to_row_col(east: float, north: float, transform: list[float]) -> tuple[float, float]:
    """Inverse of pixel-center georeferencing. Returns continuous row, column."""
    a, b, c, d, e, f = (float(value) for value in transform)
    determinant = a * e - b * d
    if abs(determinant) < 1e-12:
        raise ValueError("terrain transform is singular")
    dx = float(east) - c
    dy = float(north) - f
    column_center = (e * dx - b * dy) / determinant
    row_center = (-d * dx + a * dy) / determinant
    return row_center - 0.5, column_center - 0.5


def sample_elevation(elevation: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear DTM sample. Out-of-range coordinates clamp to the patch edge."""
    height, width = elevation.shape
    row = np.clip(np.asarray(rows, dtype=np.float64), 0.0, height - 1)
    col = np.clip(np.asarray(cols, dtype=np.float64), 0.0, width - 1)
    row0 = np.floor(row).astype(np.int32)
    col0 = np.floor(col).astype(np.int32)
    row1 = np.clip(row0 + 1, 0, height - 1)
    col1 = np.clip(col0 + 1, 0, width - 1)
    row_weight = row - row0
    col_weight = col - col0
    values = np.asarray(elevation, dtype=np.float64)
    return (
        values[row0, col0] * (1.0 - row_weight) * (1.0 - col_weight)
        + values[row0, col1] * (1.0 - row_weight) * col_weight
        + values[row1, col0] * row_weight * (1.0 - col_weight)
        + values[row1, col1] * row_weight * col_weight
    )


def fortran_order(values: np.ndarray) -> np.ndarray:
    """Point order used by a PyVista StructuredGrid built from (row, column) arrays."""
    return np.ascontiguousarray(np.asarray(values).ravel(order="F"))


class TerrainPatch:
    """One frozen patch, kept on CPU."""

    def __init__(self, record: dict[str, Any], stats: dict[str, Any]) -> None:
        split = str(record["split"])
        patch_id = str(record["patch_id"])
        self.record = record
        self.patch_id = patch_id
        self.split = split
        self.difficulty = str(record.get("difficulty_class", ""))
        self.bundle = PatchBundle(
            TERRAIN_ROOT / split / f"{patch_id}.npz",
            TRAJECTORY_ROOT / split / f"{patch_id}.npz",
            stats,
        )
        with np.load(TERRAIN_ROOT / split / f"{patch_id}.npz", allow_pickle=False) as archive:
            self.elevation = np.asarray(archive["elevation"], dtype=np.float64)
            self.slope = np.asarray(archive["slope"], dtype=np.float64)
            self.roughness = np.asarray(archive["roughness"], dtype=np.float64)
            self.risk = np.asarray(archive["risk"], dtype=np.float64)
            self.obstacle = np.asarray(archive["obstacle_mask"])
            self.feature_valid = np.asarray(archive["feature_valid_mask"])
            self.ortho = np.asarray(archive["ortho"], dtype=np.float64)
            metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
        self.metadata = metadata
        self.transform = [float(value) for value in metadata["georeference"]["transform"]]
        self.height, self.width = self.elevation.shape
        self.z_min = float(np.nanmin(self.elevation))
        self.z_max = float(np.nanmax(self.elevation))
        blocked = (self.obstacle > 0) | (self.feature_valid < 1)
        self.clearance_field = signed_distance(blocked, float(self.bundle.spacing_x_m)).astype(np.float32)

    def label(self) -> str:
        return f"{self.patch_id}  ·  {self.split}  ·  {self.difficulty.replace('_', ' ')}"

    def cell_status(self, row: int, col: int) -> str:
        if row < 0 or col < 0 or row >= self.height or col >= self.width:
            return "outside the patch"
        if int(self.feature_valid[row, col]) < 1:
            return "feature-invalid cell"
        if int(self.obstacle[row, col]) > 0:
            return "blocked by an obstacle"
        if not np.isfinite(self.elevation[row, col]):
            return "missing elevation"
        return ""

    def endpoint_from_cell(self, row: int, col: int) -> Endpoint:
        east, north = pixel_center_coordinates(np.array([row]), np.array([col]), self.transform)
        return Endpoint(int(row), int(col), float(east[0]), float(north[0]), float(self.elevation[row, col]))

    def endpoint_from_world(self, east: float, north: float) -> tuple[Endpoint | None, str]:
        row_f, col_f = world_to_row_col(east, north, self.transform)
        row = int(np.rint(row_f))
        col = int(np.rint(col_f))
        reason = self.cell_status(row, col)
        if reason:
            return None, reason
        return self.endpoint_from_cell(row, col), ""

    def grid_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = np.arange(self.height, dtype=np.float64)
        cols = np.arange(self.width, dtype=np.float64)
        column_grid, row_grid = np.meshgrid(cols, rows)
        east, north = pixel_center_coordinates(row_grid, column_grid, self.transform)
        return east, north, np.asarray(self.elevation, dtype=np.float64)

    def display_elevation(self, elevation: np.ndarray, exaggeration: float) -> np.ndarray:
        scale = max(float(exaggeration), 0.1)
        return self.z_min + (np.asarray(elevation, dtype=np.float64) - self.z_min) * scale

    def normalized_xy(self, row: int, col: int) -> np.ndarray:
        return normalize_rc(np.array([row]), np.array([col]), self.height, self.width)[0].astype(np.float32)

    def path_xyz(self, trajectory: np.ndarray, exaggeration: float) -> np.ndarray:
        rows, cols = denormalize_xy(np.asarray(trajectory, dtype=np.float64), self.height, self.width)
        east, north = pixel_center_coordinates(rows, cols, self.transform)
        elevation = sample_elevation(self.elevation, rows, cols) + PATH_LIFT_M
        displayed = self.display_elevation(elevation, exaggeration)
        return np.column_stack([east, north, displayed]).astype(np.float64)

    def invalid_segments(self, trajectory: np.ndarray) -> np.ndarray:
        """Segments whose supercover cells fail the continuous collision checker."""
        rows, cols = denormalize_xy(np.asarray(trajectory, dtype=np.float64), self.height, self.width)
        traversable = np.asarray(self.obstacle) == 0
        flags = np.zeros(max(len(rows) - 1, 0), dtype=bool)
        height, width = traversable.shape
        for index in range(flags.size):
            for cell_row, cell_col in supercover_cells(float(rows[index]), float(cols[index]), float(rows[index + 1]), float(cols[index + 1])):
                if cell_row < 0 or cell_col < 0 or cell_row >= height or cell_col >= width or not bool(traversable[cell_row, cell_col]):
                    flags[index] = True
                    break
        return flags


class ViewerSession:
    def __init__(self, checkpoint: Path = CHECKPOINT) -> None:
        if not checkpoint.is_file():
            raise FileNotFoundError(f"trained checkpoint is missing: {checkpoint}")
        self.generator = MarsPathGenerator(checkpoint, TERRAIN_ROOT)
        self.device_name = str(self.generator.device)
        self.records = [
            record for record in load_index(TERRAIN_ROOT) if str(record.get("split")) != "test"
        ]
        self.records.sort(key=lambda record: (str(record.get("split")) != "val", str(record["patch_id"])))
        self.by_id = {str(record["patch_id"]): record for record in self.records}
        self.presets = self._load_presets()
        self.patch: TerrainPatch | None = None
        self.start: Endpoint | None = None
        self.goal: Endpoint | None = None
        self.beta = 10.0
        self.seed = 42
        self.exaggeration = 3.0
        self.layer = "ortho"
        self.result: PathResult | None = None
        self.compare: list[PathResult] = []
        self.flow_index = 0

    def _load_presets(self) -> list[dict[str, Any]]:
        presets = []
        for title, patch_id, pair_id in PRESET_SPECS:
            record = self.by_id.get(patch_id)
            if record is None:
                continue
            path = TRAJECTORY_ROOT / str(record["split"]) / f"{patch_id}.npz"
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
            match = next((pair for pair in metadata["pairs"] if pair["pair_id"] == pair_id), None)
            if match is None:
                continue
            presets.append(
                {
                    "label": f"{title} — {patch_id} / {pair_id}",
                    "patch_id": patch_id,
                    "pair_id": pair_id,
                    "start_rc": (int(match["start_row"]), int(match["start_col"])),
                    "goal_rc": (int(match["goal_row"]), int(match["goal_col"])),
                }
            )
        return presets

    def load_patch(self, patch_id: str, keep_endpoints: bool = False) -> TerrainPatch:
        record = self.by_id.get(patch_id)
        if record is None:
            raise KeyError(f"patch {patch_id} is not available in this viewer")
        same = self.patch is not None and self.patch.patch_id == patch_id
        if not same:
            self.patch = TerrainPatch(record, self.generator.stats)
            if not keep_endpoints:
                self.start = None
                self.goal = None
            self.result = None
            self.compare = []
            self.flow_index = 0
        return self.patch

    def apply_preset(self, index: int) -> dict[str, Any]:
        preset = self.presets[int(index)]
        self.load_patch(preset["patch_id"])
        assert self.patch is not None
        self.start = self.patch.endpoint_from_cell(*preset["start_rc"])
        self.goal = self.patch.endpoint_from_cell(*preset["goal_rc"])
        self.result = None
        self.compare = []
        return preset

    def set_endpoint(self, which: str, east: float, north: float) -> str:
        if self.patch is None:
            return "Load a terrain patch first."
        endpoint, reason = self.patch.endpoint_from_world(east, north)
        if endpoint is None:
            kind = "Start" if which == "start" else "Goal"
            return f"{kind} rejected: {reason}."
        if which == "start":
            self.start = endpoint
        else:
            self.goal = endpoint
        if self.start and self.goal and self.start.rc == self.goal.rc:
            if which == "start":
                self.start = None
            else:
                self.goal = None
            return "Start and goal must be different cells."
        self.result = None
        self.compare = []
        kind = "Start" if which == "start" else "Goal"
        return f"{kind} set at row {endpoint.row}, column {endpoint.col}."

    def _score(self, generated: dict[str, Any]) -> PathResult:
        assert self.patch is not None and self.start is not None and self.goal is not None
        trajectory = np.asarray(generated["trajectory"], dtype=np.float64)
        scored = assess_normalized_path(
            trajectory,
            self.start.rc,
            self.goal.rc,
            self.patch.bundle.risk,
            self.patch.bundle.obstacle,
            self.patch.bundle.spacing_x_m,
            self.patch.bundle.spacing_y_m,
            float(generated["beta"]),
            height=self.patch.height,
            width=self.patch.width,
        )
        from models.flow_matching import segment_samples
        from models.terrain_encoder import sample_local_features
        import torch

        path = torch.from_numpy(np.ascontiguousarray(trajectory, dtype=np.float32)).view(1, -1, 2)
        raster = torch.from_numpy(self.patch.clearance_field).view(1, 1, *self.patch.clearance_field.shape)
        sampled, inside = sample_local_features(raster, segment_samples(path))
        usable = inside > 0.5
        clearance = float(sampled[usable].min()) if bool(usable.any()) else float("nan")
        length = _finite(scored["length_m"])
        accumulated = _finite(scored["accumulated_risk"])
        mean_risk = accumulated / length if np.isfinite(length) and length > 0 and np.isfinite(accumulated) else float("nan")
        frames = [np.asarray(frame, dtype=np.float64) for frame in generated.get("frames", [])]
        if not frames:
            frames = [trajectory]
        return PathResult(
            trajectory=trajectory,
            frames=frames,
            beta=float(generated["beta"]),
            seed=int(generated["seed"]),
            runtime_s=float(generated["runtime_s"]),
            length_m=length,
            accumulated_risk=accumulated,
            mean_risk=mean_risk,
            objective=_finite(scored["objective"]),
            min_clearance_m=clearance,
            collision_free=bool(scored["collision_free"]),
            reasons=list(scored["reasons"]),
            invalid_segments=self.patch.invalid_segments(trajectory),
        )

    def _require_ready(self) -> str:
        if self.patch is None:
            return "Select a terrain patch."
        if self.start is None or self.goal is None:
            return "Select a start and a goal on the terrain."
        return ""

    def generate(self) -> str:
        reason = self._require_ready()
        if reason:
            return reason
        assert self.patch is not None and self.start is not None and self.goal is not None
        self.compare = []
        generated = self.generator.generate_path(
            self.patch.bundle.terrain,
            self.patch.normalized_xy(self.start.row, self.start.col),
            self.patch.normalized_xy(self.goal.row, self.goal.col),
            float(self.beta),
            seed=int(self.seed),
            num_steps=INFERENCE_STEPS,
            method=INFERENCE_METHOD,
        )
        self.result = self._score(generated)
        self.flow_index = len(self.result.frames) - 1
        return ""

    def compare_preferences(self) -> str:
        reason = self._require_ready()
        if reason:
            return reason
        assert self.patch is not None and self.start is not None and self.goal is not None
        start = self.patch.normalized_xy(self.start.row, self.start.col)
        goal = self.patch.normalized_xy(self.goal.row, self.goal.col)
        results = []
        for beta in COMPARE_BETAS:
            generated = self.generator.generate_path(
                self.patch.bundle.terrain,
                start,
                goal,
                float(beta),
                seed=int(self.seed),
                num_steps=INFERENCE_STEPS,
                method=INFERENCE_METHOD,
            )
            results.append(self._score(generated))
        self.compare = results
        self.result = next((item for item in results if abs(item.beta - float(self.beta)) < 1e-6), results[-1])
        self.flow_index = len(self.result.frames) - 1
        return ""

    def metrics_text(self) -> dict[str, str]:
        result = self.result
        if result is None:
            empty = "—"
            return {
                "length": empty,
                "accumulated": empty,
                "mean_risk": empty,
                "objective": empty,
                "clearance": empty,
                "status": "No path yet",
                "runtime": empty,
                "beta": f"{self.beta:.1f}",
                "seed": str(int(self.seed)),
                "detail": "Generate a path to score the live model output.",
            }
        status = "Collision-free" if result.collision_free else "Invalid"
        detail = "The continuous checker accepted this path."
        if result.reasons:
            detail = "Checker: " + ", ".join(result.reasons).replace("_", " ")
        return {
            "length": _format_number(result.length_m, "m"),
            "accumulated": _format_number(result.accumulated_risk, ""),
            "mean_risk": _format_number(result.mean_risk, ""),
            "objective": _format_number(result.objective, ""),
            "clearance": _format_number(result.min_clearance_m, "m"),
            "status": status,
            "runtime": f"{result.runtime_s * 1000:.0f} ms",
            "beta": f"{result.beta:.1f}",
            "seed": str(result.seed),
            "detail": detail,
        }

    def compare_rows(self) -> list[dict[str, str]]:
        rows = []
        for item in self.compare:
            rows.append(
                {
                    "beta": f"{item.beta:.0f}",
                    "length": _format_number(item.length_m, "m"),
                    "risk": _format_number(item.accumulated_risk, ""),
                    "cost": _format_number(item.objective, ""),
                    "clearance": _format_number(item.min_clearance_m, "m"),
                    "status": "free" if item.collision_free else "invalid",
                    "color": COMPARE_COLORS.get(float(item.beta), "#ffd60a"),
                }
            )
        return rows


def _format_number(value: float, unit: str) -> str:
    if not np.isfinite(value):
        return "n/a"
    text = f"{value:.2f}"
    return f"{text} {unit}".strip()
