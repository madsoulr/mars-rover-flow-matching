"""Load frozen Mars Terrain Patch Dataset v1.0 archives.

NPZ files are opened with allow_pickle=False. Array names and dtypes come
from the dataset manifest schema. The planner does not resample, normalize,
or rewrite those arrays.

Indexing convention:
- Array index (row, column). Row 0 is the northern edge. Column 0 is the
  western edge. A* uses these integers.
- Cartesian (x, y) is projected easting and northing in metres.
- A pixel-center coordinate is half a pixel from the cell edges, using the
  stored affine [a, b, c, d, e, f].

obstacle_mask is the authority for blocked cells: 1 is blocked and 0 is free.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

# Semantic layers required for planning and path metrics. These names are the
# keys in data/patches/v1/manifest.json array_schema. Every schema layer is
# still loaded and checked; this tuple only names the ones planning reads.
SEMANTIC_LAYERS = ("elevation", "slope", "roughness", "risk", "obstacle_mask")


@dataclass
class TerrainPatch:
    patch_id: str
    split: str
    difficulty_class: str
    arrays: dict[str, np.ndarray]
    metadata: dict[str, Any]
    spacing_x_m: float
    spacing_y_m: float
    traversable: np.ndarray

    @property
    def risk(self) -> np.ndarray:
        return self.arrays["risk"]

    @property
    def obstacle_mask(self) -> np.ndarray:
        return self.arrays["obstacle_mask"]

    @property
    def elevation(self) -> np.ndarray:
        return self.arrays["elevation"]

    @property
    def slope(self) -> np.ndarray:
        return self.arrays["slope"]

    @property
    def roughness(self) -> np.ndarray:
        return self.arrays["roughness"]

    @property
    def transform(self) -> list[float]:
        return list(self.metadata["georeference"]["transform"])


def load_manifest(dataset_dir: Path) -> dict[str, Any]:
    path = Path(dataset_dir) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"dataset manifest is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_index(dataset_dir: Path) -> list[dict[str, Any]]:
    path = Path(dataset_dir) / "index.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"dataset index is missing: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def filter_index(
    records: Iterable[dict[str, Any]],
    *,
    split: Optional[str] = None,
    patch_id: Optional[str] = None,
    difficulty_class: Optional[str] = None,
) -> list[dict[str, Any]]:
    selected = []
    for record in records:
        if split is not None and record.get("split") != split:
            continue
        if patch_id is not None and record.get("patch_id") != patch_id:
            continue
        if difficulty_class is not None and record.get("difficulty_class") != difficulty_class:
            continue
        selected.append(record)
    return selected


def pixel_center_coordinates(
    rows: np.ndarray,
    cols: np.ndarray,
    transform: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Projected easting and northing of pixel centers.

    transform is [a, b, c, d, e, f] in rasterio order. Row and column may be
    vectors. The result is not a cell corner and not a timestamp.
    """
    a, b, c, d, e, f = (float(value) for value in transform)
    row64 = np.asarray(rows, dtype=np.float64)
    col64 = np.asarray(cols, dtype=np.float64)
    easting = c + a * (col64 + 0.5) + b * (row64 + 0.5)
    northing = f + d * (col64 + 0.5) + e * (row64 + 0.5)
    return easting, northing


def _check_array(name: str, values: np.ndarray, spec: dict[str, Any]) -> None:
    expected_shape = tuple(int(item) for item in spec["shape"])
    expected_dtype = np.dtype(spec["dtype"])
    if values.shape != expected_shape:
        raise ValueError(f"{name} shape {values.shape} does not match schema {expected_shape}")
    if values.dtype != expected_dtype:
        raise ValueError(f"{name} dtype {values.dtype} does not match schema {expected_dtype}")


def traversable_from_obstacle(obstacle_mask: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """Free cells are obstacle_mask == 0. Those cells must have finite risk >= 0."""
    if obstacle_mask.shape != risk.shape:
        raise ValueError("obstacle_mask and risk shapes differ")
    blocked = np.asarray(obstacle_mask)
    if blocked.dtype != np.uint8:
        raise ValueError("obstacle_mask must be uint8")
    unique = set(np.unique(blocked).tolist())
    if not unique.issubset({0, 1}):
        raise ValueError(f"obstacle_mask values must be 0 or 1, found {sorted(unique)}")
    free = blocked == 0
    risk64 = np.asarray(risk, dtype=np.float64)
    invalid_free = free & (~np.isfinite(risk64) | (risk64 < 0.0))
    if np.any(invalid_free):
        raise ValueError(
            f"{int(invalid_free.sum())} free cells lack a finite non-negative risk value"
        )
    return free


def load_patch(path: Path, schema: dict[str, Any]) -> TerrainPatch:
    """Load one archive. schema is the manifest array_schema mapping."""
    missing = [name for name in SEMANTIC_LAYERS if name not in schema]
    if missing:
        raise ValueError(f"manifest schema is missing planning layers: {missing}")
    with np.load(path, allow_pickle=False) as archive:
        if "metadata_json" not in archive.files:
            raise ValueError(f"{path} has no metadata_json array")
        arrays = {}
        for name, spec in schema.items():
            if name not in archive.files:
                raise ValueError(f"{path} is missing schema layer {name}")
            values = np.array(archive[name], copy=True)
            _check_array(name, values, spec)
            arrays[name] = values
        metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
    georef = metadata.get("georeference") or {}
    transform = georef.get("transform")
    if not isinstance(transform, list) or len(transform) != 6:
        raise ValueError(f"{path} metadata has no 6-parameter affine transform")
    height, width = arrays["risk"].shape
    if int(georef.get("height", height)) != height or int(georef.get("width", width)) != width:
        raise ValueError(f"{path} georeference size does not match the arrays")
    a, b, _c, d, e, _f = (float(value) for value in transform)
    if abs(b) > 1e-9 or abs(d) > 1e-9:
        raise ValueError(f"{path} transform is not axis-aligned")
    spacing_x = abs(a)
    spacing_y = abs(e)
    if spacing_x <= 0.0 or spacing_y <= 0.0:
        raise ValueError(f"{path} pixel spacing is not positive")
    for layer in ("elevation", "slope", "roughness"):
        free = arrays["obstacle_mask"] == 0
        if np.any(free & ~np.isfinite(arrays[layer])):
            raise ValueError(f"{path} has non-finite {layer} on a free cell")
    return TerrainPatch(
        patch_id=str(metadata.get("patch_id")),
        split=str(metadata.get("split")),
        difficulty_class=str(metadata.get("difficulty_class")),
        arrays=arrays,
        metadata=metadata,
        spacing_x_m=spacing_x,
        spacing_y_m=spacing_y,
        traversable=traversable_from_obstacle(arrays["obstacle_mask"], arrays["risk"]),
    )


def load_catalog_patch(dataset_dir: Path, record: dict[str, Any], schema: dict[str, Any]) -> TerrainPatch:
    path = Path(dataset_dir) / record["archive"]
    patch = load_patch(path, schema)
    if patch.patch_id != record["patch_id"]:
        raise ValueError(f"{path} patch_id {patch.patch_id} does not match the index")
    if patch.split != record["split"]:
        raise ValueError(f"{path} split {patch.split} does not match the index")
    return patch
