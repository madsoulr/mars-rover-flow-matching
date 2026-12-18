#!/usr/bin/env python3
"""Crop a spatially separated patch dataset from Terrain Preprocessing v1.0.

The frozen rasters are read and window-cropped. Nothing in this module
recomputes elevation, slope, roughness, risk, or the obstacle mask, and
nothing resamples those rasters.

Examples
--------
python preprocessing/generate_patches.py --config configs/patches.yaml --mode dry-run
python preprocessing/generate_patches.py --config configs/patches.yaml --mode write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import rasterio
from rasterio.windows import Window
import yaml
from scipy import ndimage

logger = logging.getLogger("generate_patches")

TERRAIN_VERSION = "1.0"
SPLIT_NAMES = ("train", "val", "test")
# Layers cropped together. Statistics use the first group; the archive writes all.
STAT_LAYERS = (
    "elevation.tif",
    "slope.tif",
    "roughness.tif",
    "risk.tif",
    "valid_mask.tif",
    "feature_valid_mask.tif",
    "obstacle_mask.tif",
)
PATCH_LAYERS = STAT_LAYERS + (
    "ortho_aligned.tif",
    "ortho_valid_mask.tif",
    "hillshade.tif",
    "traversability.tif",
    "base_cost.tif",
)
# NumPy names stored in each compressed archive. Metadata is UTF-8 JSON bytes,
# not a pickled object, so np.load(..., allow_pickle=False) can read it.
ARRAY_SCHEMA = {
    "elevation": {"file": "elevation.tif", "dtype": "float32", "unit": "m", "nodata": "NaN"},
    "slope": {"file": "slope.tif", "dtype": "float32", "unit": "degree", "nodata": "NaN"},
    "roughness": {"file": "roughness.tif", "dtype": "float32", "unit": "m", "nodata": "NaN"},
    "risk": {"file": "risk.tif", "dtype": "float32", "unit": "1", "nodata": "NaN"},
    "traversability": {"file": "traversability.tif", "dtype": "float32", "unit": "1", "nodata": "none; blocked cells are 0"},
    "base_cost": {"file": "base_cost.tif", "dtype": "float32", "unit": "1", "nodata": "NaN"},
    "hillshade": {"file": "hillshade.tif", "dtype": "float32", "unit": "1", "nodata": "NaN"},
    "ortho": {"file": "ortho_aligned.tif", "dtype": "float32", "unit": "DN", "nodata": "NaN"},
    "valid_mask": {"file": "valid_mask.tif", "dtype": "uint8", "unit": "1 valid, 0 invalid", "nodata": "none"},
    "feature_valid_mask": {"file": "feature_valid_mask.tif", "dtype": "uint8", "unit": "1 valid, 0 invalid", "nodata": "none"},
    "ortho_valid_mask": {"file": "ortho_valid_mask.tif", "dtype": "uint8", "unit": "1 valid, 0 invalid", "nodata": "none"},
    "obstacle_mask": {"file": "obstacle_mask.tif", "dtype": "uint8", "unit": "1 blocked, 0 free", "nodata": "none"},
}
APPROVED_ARCHIVE = {
    "dataset_version": "1.0",
    "candidate_windows": 4200,
    "quality_rejected": 1091,
    "spatially_excluded": 959,
    "accepted": 2150,
    "split_counts": {"train": 1596, "val": 316, "test": 238},
    "risk_contrast_low_below": 0.16921571580072245,
    "risk_contrast_high_above": 0.21932699251919982,
    "pit_patches": 4,
}
LAYER_ITEMSIZE = {
    "elevation.tif": 4,
    "slope.tif": 4,
    "roughness.tif": 4,
    "risk.tif": 4,
    "traversability.tif": 4,
    "base_cost.tif": 4,
    "hillshade.tif": 4,
    "ortho_aligned.tif": 4,
    "valid_mask.tif": 1,
    "feature_valid_mask.tif": 1,
    "ortho_valid_mask.tif": 1,
    "obstacle_mask.tif": 1,
}
CONNECTIVITY_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


@dataclass(frozen=True)
class PatchConfig:
    terrain_version: str
    processed_dir: Path
    terrain_config: Path
    terrain_metadata: Path
    patch_size: int
    stride: int
    stated_candidate_windows: int
    minimum_elevation_valid_ratio: float
    minimum_feature_valid_ratio: float
    minimum_free_space_ratio: float
    minimum_largest_component_ratio: float
    connectivity: int
    seed: int
    buffer_pixels: int
    bands: tuple[dict[str, Any], ...]
    pit_row: int
    pit_cols: tuple[int, ...]
    reports_dir: Path
    figures_dir: Path
    dataset_dir: Path
    limitations: tuple[str, ...]

    @property
    def overlap_pixels(self) -> int:
        return self.patch_size - self.stride


def load_config(path: Path) -> PatchConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = path.parent.parent if path.parent.name == "configs" else path.parent
    if not (root / "preprocessing").is_dir():
        root = Path.cwd()

    def resolve(value: str) -> Path:
        candidate = Path(value)
        return candidate if candidate.is_absolute() else root / candidate

    terrain = raw["terrain"]
    patches = raw["patches"]
    split = raw["spatial_split"]
    pit = raw["extreme_pit"]
    outputs = raw["outputs"]
    if int(patches["size"]) % 2:
        raise ValueError("Patch size must be even so a 50% stride is an integer")
    if int(patches["stride"]) <= 0 or int(patches["stride"]) >= int(patches["size"]):
        raise ValueError("Stride must be positive and smaller than the patch size")
    if int(patches["connectivity"]) != 4:
        raise ValueError("Only 4-connected free space is implemented")
    for key in (
        "minimum_elevation_valid_ratio",
        "minimum_feature_valid_ratio",
        "minimum_free_space_ratio",
        "minimum_largest_component_ratio",
    ):
        value = float(patches[key])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be inside [0, 1]")
    bands = tuple(dict(band) for band in split["bands"])
    cfg = PatchConfig(
        terrain_version=str(terrain["version"]),
        processed_dir=resolve(terrain["processed_dir"]),
        terrain_config=resolve(terrain["config"]),
        terrain_metadata=resolve(terrain["metadata"]),
        patch_size=int(patches["size"]),
        stride=int(patches["stride"]),
        stated_candidate_windows=int(patches["stated_candidate_windows"]),
        minimum_elevation_valid_ratio=float(patches["minimum_elevation_valid_ratio"]),
        minimum_feature_valid_ratio=float(patches["minimum_feature_valid_ratio"]),
        minimum_free_space_ratio=float(patches["minimum_free_space_ratio"]),
        minimum_largest_component_ratio=float(patches["minimum_largest_component_ratio"]),
        connectivity=int(patches["connectivity"]),
        seed=int(patches["seed"]),
        buffer_pixels=int(split["buffer_pixels"]),
        bands=bands,
        pit_row=int(pit["row"]),
        pit_cols=tuple(int(col) for col in pit["cols"]),
        reports_dir=resolve(outputs["reports_dir"]),
        figures_dir=resolve(outputs["figures_dir"]),
        dataset_dir=resolve(outputs["dataset_dir"]),
        limitations=tuple(raw.get("limitations") or ()),
    )
    if cfg.terrain_version != TERRAIN_VERSION:
        raise ValueError(f"This extractor expects terrain version {TERRAIN_VERSION}")
    return cfg


def candidate_origins(length: int, patch: int, stride: int) -> list[int]:
    """Origins whose patch lies inside the raster.

    The stride grid is kept, and one extra origin is appended when the far
    edge would otherwise never appear in a patch. No samples are invented
    outside the raster.
    """
    if patch < 1 or stride < 1:
        raise ValueError("Patch size and stride must be positive")
    if patch > length:
        return []
    starts = list(range(0, length - patch + 1, stride))
    last = length - patch
    if not starts or starts[-1] != last:
        starts.append(last)
    return starts


def iter_windows(height: int, width: int, patch: int, stride: int) -> list[tuple[int, int]]:
    rows = candidate_origins(height, patch, stride)
    cols = candidate_origins(width, patch, stride)
    return [(row, col) for row in rows for col in cols]


def validate_bands(bands: Sequence[dict[str, Any]], height: int, buffer_pixels: int) -> None:
    ordered = sorted(bands, key=lambda band: int(band["row_start"]))
    if not ordered:
        raise ValueError("The spatial split needs at least one band")
    if int(ordered[0]["row_start"]) != 0 or int(ordered[-1]["row_end"]) != height:
        raise ValueError("Split bands must cover every raster row exactly once")
    cursor = 0
    content: list[dict[str, Any]] = []
    for band in ordered:
        start = int(band["row_start"])
        end = int(band["row_end"])
        name = str(band["split"])
        if start != cursor or end <= start:
            raise ValueError(f"Split bands must be contiguous and non-empty, failed at {band}")
        if name not in SPLIT_NAMES and name != "buffer":
            raise ValueError(f"Unknown split name {name}")
        if name != "buffer":
            content.append(band)
        cursor = end
    for left in content:
        for right in content:
            if left is right or left["split"] == right["split"]:
                continue
            gap = _row_gap(left, right)
            if gap < buffer_pixels:
                raise ValueError(
                    f"Splits {left['split']} and {right['split']} are separated by "
                    f"{gap} rows, below the {buffer_pixels}-pixel buffer"
                )


def _row_gap(left: dict[str, Any], right: dict[str, Any]) -> int:
    if int(left["row_end"]) <= int(right["row_start"]):
        return int(right["row_start"]) - int(left["row_end"])
    if int(right["row_end"]) <= int(left["row_start"]):
        return int(left["row_start"]) - int(right["row_end"])
    return -1


def assign_split(row: int, patch: int, bands: Sequence[dict[str, Any]]) -> Optional[str]:
    """Return the split only when the whole patch sits inside one content band."""
    end = row + patch
    for band in bands:
        if str(band["split"]) == "buffer":
            continue
        if row >= int(band["row_start"]) and end <= int(band["row_end"]):
            return str(band["split"])
    return None


def contains_pit(row: int, col: int, patch: int, pit_row: int, pit_cols: Sequence[int]) -> bool:
    if not (row <= pit_row < row + patch):
        return False
    return any(col <= pit_col < col + patch for pit_col in pit_cols)


def free_component_stats(free: np.ndarray) -> tuple[float, int, int]:
    """Largest 4-connected free component, as a fraction of free pixels.

    Returns the ratio, the number of free components, and the largest size.
    A patch with no free pixel has ratio 0.
    """
    mask = np.asarray(free, dtype=bool)
    free_count = int(mask.sum())
    if free_count == 0:
        return 0.0, 0, 0
    labeled, n_components = ndimage.label(mask, structure=CONNECTIVITY_4)
    sizes = np.bincount(labeled.ravel())
    largest = int(sizes[1:].max()) if n_components else 0
    return largest / free_count, int(n_components), largest


def _finite_stats(values: np.ndarray) -> dict[str, Optional[float]]:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return {"count": 0, "mean": None, "std": None, "p5": None, "p95": None, "minimum": None, "maximum": None}
    p5, p95 = np.percentile(data, [5, 95])
    return {
        "count": int(data.size),
        "mean": float(data.mean()),
        "std": float(data.std(ddof=0)),
        "p5": float(p5),
        "p95": float(p95),
        "minimum": float(data.min()),
        "maximum": float(data.max()),
    }


def measure_window(
    layers: dict[str, np.ndarray],
    cfg: PatchConfig,
    row: int,
    col: int,
) -> dict[str, Any]:
    """Describe one crop. Rejection uses ratios only, never obstacle count."""
    valid = layers["valid_mask.tif"] == 1
    feature = layers["feature_valid_mask.tif"] == 1
    free = layers["obstacle_mask.tif"] == 0
    area = int(valid.size)
    elevation = _finite_stats(layers["elevation.tif"][valid])
    slope = _finite_stats(layers["slope.tif"][feature])
    roughness = _finite_stats(layers["roughness.tif"][feature])
    risk = _finite_stats(layers["risk.tif"][feature])
    component_ratio, n_components, largest = free_component_stats(free)
    elev_ratio = float(valid.mean())
    feature_ratio = float(feature.mean())
    free_ratio = float(free.mean())
    reasons: list[str] = []
    if elev_ratio < cfg.minimum_elevation_valid_ratio:
        reasons.append("elevation_valid_ratio")
    if feature_ratio < cfg.minimum_feature_valid_ratio:
        reasons.append("feature_valid_ratio")
    if free_ratio < cfg.minimum_free_space_ratio:
        reasons.append("free_space_ratio")
    if component_ratio < cfg.minimum_largest_component_ratio:
        reasons.append("largest_component_ratio")
    contrast = None
    if risk["p95"] is not None and risk["p5"] is not None:
        contrast = float(risk["p95"] - risk["p5"])
    elev_range = None
    if elevation["maximum"] is not None and elevation["minimum"] is not None:
        elev_range = float(elevation["maximum"] - elevation["minimum"])
    return {
        "row": row,
        "col": col,
        "patch_id": f"r{row:05d}_c{col:05d}",
        "elevation_valid_ratio": elev_ratio,
        "feature_valid_ratio": feature_ratio,
        "free_space_ratio": free_ratio,
        "largest_component_ratio": component_ratio,
        "n_free_components": n_components,
        "largest_free_component_pixels": largest,
        "free_pixels": int(free.sum()),
        "blocked_pixels": int((~free).sum()),
        "patch_pixels": area,
        "slope_mean_deg": slope["mean"],
        "slope_std_deg": slope["std"],
        "slope_p95_deg": slope["p95"],
        "roughness_mean_m": roughness["mean"],
        "roughness_std_m": roughness["std"],
        "roughness_p95_m": roughness["p95"],
        "elevation_range_m": elev_range,
        "elevation_std_m": elevation["std"],
        "elevation_mean_m": elevation["mean"],
        "risk_mean": risk["mean"],
        "risk_std": risk["std"],
        "risk_p5": risk["p5"],
        "risk_p95": risk["p95"],
        "risk_contrast": contrast,
        "contains_extreme_pit": contains_pit(row, col, cfg.patch_size, cfg.pit_row, cfg.pit_cols),
        "quality_pass": not reasons,
        "rejection_reasons": reasons,
    }


def apply_split(records: list[dict[str, Any]], cfg: PatchConfig) -> None:
    for record in records:
        record["split"] = (
            assign_split(record["row"], cfg.patch_size, cfg.bands) if record["quality_pass"] else None
        )
        record["accepted"] = bool(record["quality_pass"] and record["split"] in SPLIT_NAMES)


def difficulty_thresholds(records: Sequence[dict[str, Any]]) -> dict[str, Optional[float]]:
    """Tertiles of training-split risk contrast. Validation and test do not move them."""
    values = [
        float(record["risk_contrast"])
        for record in records
        if record.get("accepted") and record.get("split") == "train" and record.get("risk_contrast") is not None
    ]
    if len(values) < 3:
        return {"low_below": None, "high_above": None, "train_count": len(values)}
    low, high = np.quantile(np.asarray(values, dtype=np.float64), [1.0 / 3.0, 2.0 / 3.0])
    return {"low_below": float(low), "high_above": float(high), "train_count": len(values)}


def apply_difficulty(records: Sequence[dict[str, Any]], thresholds: dict[str, Optional[float]]) -> None:
    low = thresholds.get("low_below")
    high = thresholds.get("high_above")
    for record in records:
        contrast = record.get("risk_contrast")
        if not record.get("accepted") or contrast is None or low is None or high is None:
            record["difficulty_class"] = None
            continue
        if float(contrast) < float(low):
            record["difficulty_class"] = "low_contrast"
        elif float(contrast) <= float(high):
            record["difficulty_class"] = "moderate_contrast"
        else:
            record["difficulty_class"] = "high_contrast"


def shared_pixels_across_splits(records: Sequence[dict[str, Any]], patch: int) -> int:
    """Count accepted patch pairs from different splits whose rectangles intersect.

    The scan is by row overlap, which is enough because the split itself is a
    row partition. It returns the number of violating pairs.
    """
    accepted = [record for record in records if record.get("accepted")]
    violations = 0
    for i, left in enumerate(accepted):
        left_end = left["row"] + patch
        for right in accepted[i + 1 :]:
            if left["split"] == right["split"]:
                continue
            if left_end <= right["row"] or right["row"] + patch <= left["row"]:
                continue
            if left["col"] + patch <= right["col"] or right["col"] + patch <= left["col"]:
                continue
            violations += 1
    return violations


def uncompressed_patch_bytes(patch: int, layers: Sequence[str] = PATCH_LAYERS) -> int:
    return patch * patch * sum(LAYER_ITEMSIZE[name] for name in layers)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def terrain_fingerprint(cfg: PatchConfig) -> dict[str, Any]:
    metadata = json.loads(cfg.terrain_metadata.read_text(encoding="utf-8"))
    sources = {}
    for name, source in metadata.get("sources", {}).items():
        sources[name] = {
            "product_id": source.get("product_id"),
            "sha256": source.get("sha256"),
            "bytes": source.get("bytes"),
        }
    raster_sizes = {
        name: (cfg.processed_dir / name).stat().st_size
        for name in PATCH_LAYERS
        if (cfg.processed_dir / name).is_file()
    }
    return {
        "terrain_preprocessing_version": TERRAIN_VERSION,
        "frozen": True,
        "terrain_config_sha256": sha256_file(cfg.terrain_config),
        "terrain_metadata_sha256": sha256_file(cfg.terrain_metadata),
        "feature_signature": metadata.get("feature_signature"),
        "cost_signature": metadata.get("cost_signature"),
        "sources": sources,
        "processed_raster_bytes": raster_sizes,
        "grid": {
            "width": metadata["grid"]["width"],
            "height": metadata["grid"]["height"],
            "transform": metadata["grid"]["transform"],
            "pixel_size_x_m": metadata["grid"]["pixel_size_x_m"],
            "pixel_size_y_m": metadata["grid"]["pixel_size_y_m"],
        },
        "note": (
            "Patch extraction crops these frozen rasters. It does not smooth, "
            "interpolate, or recompute terrain features."
        ),
    }


def assert_output_is_not_processed_terrain(path: Path, processed_dir: Path) -> None:
    resolved = path.resolve()
    processed = processed_dir.resolve()
    if resolved == processed or processed in resolved.parents:
        raise ValueError(f"Refusing to write patch products into the frozen terrain directory {processed}")


def _open_layers(processed_dir: Path, names: Sequence[str]) -> dict[str, rasterio.DatasetReader]:
    datasets = {}
    for name in names:
        path = processed_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen terrain raster {path}")
        datasets[name] = rasterio.open(path)
    reference = datasets[names[0]]
    for name, dataset in datasets.items():
        if dataset.width != reference.width or dataset.height != reference.height:
            raise RuntimeError(f"{name} shape does not match {names[0]}")
        if dataset.transform != reference.transform or dataset.crs != reference.crs:
            raise RuntimeError(f"{name} grid does not match {names[0]}")
    return datasets


def _read_strip(datasets: dict[str, rasterio.DatasetReader], row: int, patch: int) -> dict[str, np.ndarray]:
    window = Window(0, row, datasets["elevation.tif"].width, patch)
    strips = {}
    for name, dataset in datasets.items():
        data = dataset.read(1, window=window)
        if data.shape != (patch, dataset.width):
            raise RuntimeError(
                f"{name} strip at row {row} was read as {data.shape}, not {(patch, dataset.width)}. "
                "An overview or resample would violate the patch contract."
            )
        strips[name] = data
    return strips


def scan_candidates(cfg: PatchConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    validate_bands(cfg.bands, json.loads(cfg.terrain_metadata.read_text())["grid"]["height"], cfg.buffer_pixels)
    datasets = _open_layers(cfg.processed_dir, STAT_LAYERS)
    reference = datasets["elevation.tif"]
    try:
        height, width = reference.height, reference.width
        rows = candidate_origins(height, cfg.patch_size, cfg.stride)
        cols = candidate_origins(width, cfg.patch_size, cfg.stride)
        windows = [(row, col) for row in rows for col in cols]
        logger.info(
            "Candidate windows %d (%d row origins x %d column origins). Stated expectation %d.",
            len(windows),
            len(rows),
            len(cols),
            cfg.stated_candidate_windows,
        )
        records: list[dict[str, Any]] = []
        strips: Optional[dict[str, np.ndarray]] = None
        strip_row = -1
        for index, (row, col) in enumerate(windows, start=1):
            if row != strip_row:
                strips = _read_strip(datasets, row, cfg.patch_size)
                strip_row = row
            assert strips is not None
            cropped = {name: values[:, col : col + cfg.patch_size] for name, values in strips.items()}
            if any(values.shape != (cfg.patch_size, cfg.patch_size) for values in cropped.values()):
                raise RuntimeError(f"Crop at row {row} col {col} is not {cfg.patch_size} square")
            records.append(measure_window(cropped, cfg, row, col))
            if index % 500 == 0 or index == len(windows):
                logger.info("Measured %d/%d candidate windows", index, len(windows))
        apply_split(records, cfg)
        thresholds = difficulty_thresholds(records)
        apply_difficulty(records, thresholds)
        violations = shared_pixels_across_splits(records, cfg.patch_size)
        if violations:
            raise RuntimeError(f"{violations} accepted patch pairs from different splits share pixels")
        geometry = {
            "width": width,
            "height": height,
            "crs_wkt": reference.crs.to_wkt() if reference.crs else None,
            "transform": [reference.transform.a, reference.transform.b, reference.transform.c,
                          reference.transform.d, reference.transform.e, reference.transform.f],
            "row_origins": rows,
            "column_origins": cols,
        }
        return records, {"geometry": geometry, "difficulty_thresholds": thresholds, "split_pixel_violations": violations}
    finally:
        for dataset in datasets.values():
            dataset.close()


def summarize(records: Sequence[dict[str, Any]], cfg: PatchConfig, extra: dict[str, Any]) -> dict[str, Any]:
    candidates = len(records)
    quality_pass = [record for record in records if record["quality_pass"]]
    accepted = [record for record in records if record["accepted"]]
    unassigned = [record for record in quality_pass if not record["accepted"]]
    reason_counts = {name: 0 for name in (
        "elevation_valid_ratio",
        "feature_valid_ratio",
        "free_space_ratio",
        "largest_component_ratio",
    )}
    for record in records:
        for reason in record["rejection_reasons"]:
            reason_counts[reason] += 1
    split_counts = {name: sum(record["split"] == name for record in accepted) for name in SPLIT_NAMES}
    accepted_count = len(accepted)

    def proportion(count: int) -> Optional[float]:
        return None if accepted_count == 0 else count / accepted_count

    distributions = {name: _distribution(accepted, name) for name in SPLIT_NAMES}
    difficulty = {}
    for split in SPLIT_NAMES:
        pool = [record for record in accepted if record["split"] == split]
        difficulty[split] = {
            label: sum(record.get("difficulty_class") == label for record in pool)
            for label in ("low_contrast", "moderate_contrast", "high_contrast")
        }
    pit_patches = [record["patch_id"] for record in records if record["contains_extreme_pit"]]
    bytes_one = uncompressed_patch_bytes(cfg.patch_size)
    return {
        "terrain_preprocessing_version": TERRAIN_VERSION,
        "candidate_windows": candidates,
        "stated_candidate_windows": cfg.stated_candidate_windows,
        "candidate_count_note": (
            "Origins are range(0, length - patch + 1, stride), plus the terminal "
            "origin length - patch when that edge is not already on the stride. "
            f"The stated count {cfg.stated_candidate_windows} equals 50 column origins "
            "times 83 row origins. The measured grid keeps both terminal origins."
        ),
        "row_origins": len(extra["geometry"]["row_origins"]),
        "column_origins": len(extra["geometry"]["column_origins"]),
        "quality_pass": len(quality_pass),
        "quality_rejected": candidates - len(quality_pass),
        "rejection_reason_counts": reason_counts,
        "quality_pass_outside_splits": len(unassigned),
        "accepted": accepted_count,
        "split_counts": split_counts,
        "split_proportions": {name: proportion(split_counts[name]) for name in SPLIT_NAMES},
        "split_pixel_violations": extra["split_pixel_violations"],
        "difficulty_thresholds_from_train": extra["difficulty_thresholds"],
        "difficulty_counts": difficulty,
        "distributions": distributions,
        "extreme_pit_candidate_ids": pit_patches,
        "uncompressed_bytes_per_patch": bytes_one,
        "uncompressed_bytes_accepted": bytes_one * accepted_count,
        "generalization": (
            "Train, validation, and test are disjoint regions of one HiRISE scene "
            "at the Spirit landing site. Metrics on these splits describe within-site "
            "spatial generalization. They do not describe generalization to a different Mars site."
        ),
        "limitations": list(cfg.limitations),
        "geometry": {
            "width": extra["geometry"]["width"],
            "height": extra["geometry"]["height"],
            "transform": extra["geometry"]["transform"],
            "crs_wkt": extra["geometry"]["crs_wkt"],
        },
    }


def _distribution(records: Sequence[dict[str, Any]], split: str) -> dict[str, Any]:
    pool = [record for record in records if record.get("split") == split]
    keys = (
        "slope_mean_deg",
        "slope_p95_deg",
        "roughness_mean_m",
        "roughness_p95_m",
        "elevation_std_m",
        "elevation_range_m",
        "risk_mean",
        "risk_contrast",
        "free_space_ratio",
        "n_free_components",
    )
    summary = {"count": len(pool)}
    for key in keys:
        values = np.asarray([record[key] for record in pool if record.get(key) is not None], dtype=np.float64)
        if values.size == 0:
            summary[key] = None
            continue
        p50, p95 = np.percentile(values, [50, 95])
        summary[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "p50": float(p50),
            "p95": float(p95),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
        }
    return summary


class JsonEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, (np.floating,)):
            if not np.isfinite(o):
                return None
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, cls=JsonEncoder, indent=2) + "\n", encoding="utf-8")


def write_index(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, cls=JsonEncoder, sort_keys=True) + "\n")


def format_report(summary: dict[str, Any], fingerprint: dict[str, Any]) -> str:
    lines = [
        "TERRAIN PATCH DRY RUN",
        f"terrain preprocessing v{summary['terrain_preprocessing_version']}",
        "",
        f"candidate windows: {summary['candidate_windows']}",
        f"stated expectation: {summary['stated_candidate_windows']}",
        summary["candidate_count_note"],
        f"row origins: {summary['row_origins']}",
        f"column origins: {summary['column_origins']}",
        f"quality pass: {summary['quality_pass']}",
        f"quality rejected: {summary['quality_rejected']}",
        f"quality pass outside a split: {summary['quality_pass_outside_splits']}",
        f"accepted: {summary['accepted']}",
        f"split counts: {summary['split_counts']}",
        f"split proportions: {summary['split_proportions']}",
        f"shared pixels across splits: {summary['split_pixel_violations']}",
        f"rejection reasons (a patch may be counted under more than one): {summary['rejection_reason_counts']}",
        f"difficulty thresholds from train: {summary['difficulty_thresholds_from_train']}",
        f"difficulty counts: {summary['difficulty_counts']}",
        f"extreme pit candidates: {summary['extreme_pit_candidate_ids']}",
        (
            "uncompressed storage for accepted patches: "
            f"{summary['uncompressed_bytes_accepted'] / (1024 ** 3):.2f} GiB "
            f"({summary['uncompressed_bytes_per_patch']} bytes each)"
        ),
        "",
        summary["generalization"],
        "",
        "Frozen terrain fingerprint",
        f"  config sha256: {fingerprint['terrain_config_sha256']}",
        f"  metadata sha256: {fingerprint['terrain_metadata_sha256']}",
        f"  cost signature: {fingerprint['cost_signature']}",
        "",
        "Preserved limitations",
    ]
    lines.extend(f"  - {item}" for item in summary["limitations"])
    lines.extend(["", "Split distributions"])
    for split, block in summary["distributions"].items():
        lines.append(f"  {split}: n={block['count']}")
        for key in ("slope_mean_deg", "roughness_mean_m", "risk_mean", "risk_contrast", "elevation_std_m"):
            stats = block.get(key)
            if not stats:
                continue
            lines.append(
                f"    {key}: mean={stats['mean']:.6g} std={stats['std']:.6g} "
                f"p50={stats['p50']:.6g} p95={stats['p95']:.6g}"
            )
    return "\n".join(lines) + "\n"


def _import_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def render_dry_run_figures(
    cfg: PatchConfig,
    records: Sequence[dict[str, Any]],
    geometry: dict[str, Any],
) -> list[str]:
    plt = _import_pyplot()
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    height = geometry["height"]
    width = geometry["width"]
    canvas = np.zeros((height, width), dtype=np.uint8)
    codes = {"rejected": 1, "buffer": 2, "train": 3, "val": 4, "test": 5}

    def paint(code: int, subset: Sequence[dict[str, Any]]) -> None:
        for record in subset:
            canvas[
                record["row"] : record["row"] + cfg.patch_size,
                record["col"] : record["col"] + cfg.patch_size,
            ] = code

    paint(codes["rejected"], [record for record in records if not record["quality_pass"]])
    paint(codes["buffer"], [record for record in records if record["quality_pass"] and not record["accepted"]])
    for split in SPLIT_NAMES:
        paint(codes[split], [record for record in records if record.get("split") == split and record["accepted"]])
    step = max(1, math.ceil(max(height, width) / 1400))
    preview = canvas[::step, ::step]
    colors = ["#f7f7f7", "#fcbba1", "#bdbdbd", "#3182bd", "#fe9929", "#31a354"]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5], cmap.N)
    written = []
    for name, title in (
        ("patch_coverage.png", "Patch coverage"),
        ("spatial_split.png", "Spatial split"),
    ):
        fig, ax = plt.subplots(figsize=(7.2, 10.5), constrained_layout=True)
        ax.imshow(preview, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
        ax.set_title(title)
        ax.set_xlabel("Column / downsampling step")
        ax.set_ylabel("Row / downsampling step")
        ax.legend(
            handles=[
                Patch(facecolor=colors[1], label="Rejected"),
                Patch(facecolor=colors[2], label="Buffer or unassigned"),
                Patch(facecolor=colors[3], label="Train"),
                Patch(facecolor=colors[4], label="Validation"),
                Patch(facecolor=colors[5], label="Test"),
            ],
            loc="lower right",
            fontsize=8,
            framealpha=0.92,
        )
        path = cfg.figures_dir / name
        fig.savefig(path, dpi=140)
        plt.close(fig)
        written.append(path.name)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), constrained_layout=True)
    metrics = (
        ("slope_mean_deg", "Mean slope (degrees)"),
        ("roughness_mean_m", "Mean roughness (m)"),
        ("risk_contrast", "Risk contrast (P95 - P5)"),
        ("elevation_std_m", "Elevation standard deviation (m)"),
    )
    colors_split = {"train": "#3182bd", "val": "#fe9929", "test": "#31a354"}
    for ax, (key, label) in zip(axes.ravel(), metrics):
        for split in SPLIT_NAMES:
            values = [
                record[key]
                for record in records
                if record.get("accepted") and record["split"] == split and record.get(key) is not None
            ]
            if not values:
                continue
            ax.hist(values, bins=30, histtype="step", density=True, linewidth=1.4,
                    color=colors_split[split], label=split)
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
        ax.legend(framealpha=0.92, fontsize=8)
    fig.suptitle("Accepted-patch terrain diversity by spatial split")
    path = cfg.figures_dir / "terrain_diversity.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path.name)
    return written


def run_dry_run(cfg: PatchConfig) -> dict[str, Any]:
    assert_output_is_not_processed_terrain(cfg.reports_dir, cfg.processed_dir)
    assert_output_is_not_processed_terrain(cfg.figures_dir, cfg.processed_dir)
    fingerprint = terrain_fingerprint(cfg)
    records, extra = scan_candidates(cfg)
    summary = summarize(records, cfg, extra)
    summary["fingerprint"] = fingerprint
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    write_index(cfg.reports_dir / "candidates.jsonl", records)
    write_json(cfg.reports_dir / "dry_run_summary.json", summary)
    text = format_report(summary, fingerprint)
    (cfg.reports_dir / "dry_run.txt").write_text(text, encoding="utf-8")
    figures = render_dry_run_figures(cfg, records, extra["geometry"])
    logger.info("Wrote dry-run figures: %s", ", ".join(figures))
    logger.info("\n%s", text)
    return summary


def load_candidate_index(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Approved dry-run index is missing: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def terminal_origin_gaps(records: Sequence[dict[str, Any]], patch: int, stride: int) -> dict[str, Any]:
    """Describe stride exceptions already present in the approved index."""
    rows = sorted({int(record["row"]) for record in records})
    cols = sorted({int(record["col"]) for record in records})

    def describe(origins: list[int], axis: str) -> list[dict[str, int]]:
        gaps = []
        for previous, current in zip(origins, origins[1:]):
            gap = current - previous
            if gap != stride:
                gaps.append({
                    "axis": axis,
                    "previous_origin": previous,
                    "origin": current,
                    "gap_pixels": gap,
                    "overlap_pixels": patch - gap,
                })
        return gaps

    return {
        "nominal_stride_pixels": stride,
        "nominal_overlap_pixels": patch - stride,
        "exceptions": describe(rows, "row") + describe(cols, "column"),
        "note": (
            "Terminal-edge windows are part of the approved 4200-window grid. "
            "Their gap to the previous origin can be smaller than the nominal "
            "stride, so their overlap is larger than 50%."
        ),
    }


def assert_approved_index(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept only the frozen dry-run membership. Do not recompute the split."""
    if len(records) != APPROVED_ARCHIVE["candidate_windows"]:
        raise RuntimeError(
            f"Index has {len(records)} windows, not the approved {APPROVED_ARCHIVE['candidate_windows']}"
        )
    accepted = [record for record in records if record.get("accepted")]
    rejected = sum(not record.get("quality_pass") for record in records)
    excluded = sum(record.get("quality_pass") and not record.get("accepted") for record in records)
    if len(accepted) != APPROVED_ARCHIVE["accepted"] or rejected != APPROVED_ARCHIVE["quality_rejected"]:
        raise RuntimeError("Quality counts do not match the approved dry run")
    if excluded != APPROVED_ARCHIVE["spatially_excluded"]:
        raise RuntimeError("Spatially excluded count does not match the approved dry run")
    counts = {name: sum(record.get("split") == name for record in accepted) for name in SPLIT_NAMES}
    if counts != APPROVED_ARCHIVE["split_counts"]:
        raise RuntimeError(f"Split counts {counts} do not match the approved dry run")
    ids = [record["patch_id"] for record in accepted]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Accepted patch IDs are not unique")
    pits = [record for record in accepted if record.get("contains_extreme_pit")]
    if len(pits) != APPROVED_ARCHIVE["pit_patches"] or any(record["split"] != "test" for record in pits):
        raise RuntimeError("The four pit patches must remain flagged accepted test patches")
    low = APPROVED_ARCHIVE["risk_contrast_low_below"]
    high = APPROVED_ARCHIVE["risk_contrast_high_above"]
    for record in accepted:
        contrast = record.get("risk_contrast")
        if contrast is None:
            raise RuntimeError(f"{record['patch_id']} is accepted without a risk contrast")
        if float(contrast) < low:
            expected = "low_contrast"
        elif float(contrast) <= high:
            expected = "moderate_contrast"
        else:
            expected = "high_contrast"
        if record.get("difficulty_class") != expected:
            raise RuntimeError(f"{record['patch_id']} difficulty class does not match the frozen tertiles")
    if shared_pixels_across_splits(accepted, 256) != 0:
        raise RuntimeError("Approved index shares source pixels across splits")
    return accepted


def arrays_identical(actual: np.ndarray, expected: np.ndarray) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if np.issubdtype(actual.dtype, np.floating):
        same_missing = np.array_equal(np.isnan(actual), np.isnan(expected))
        same_values = np.array_equal(np.nan_to_num(actual, nan=0.0), np.nan_to_num(expected, nan=0.0))
        return bool(same_missing and same_values)
    return bool(np.array_equal(actual, expected))


def pack_patch_npz(path: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> None:
    payload = {name: np.ascontiguousarray(values) for name, values in arrays.items()}
    encoded = json.dumps(metadata, cls=JsonEncoder, separators=(",", ":")).encode("utf-8")
    payload["metadata_json"] = np.frombuffer(encoded, dtype=np.uint8).copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_patch_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {
            key: np.array(archive[key], copy=True)
            for key in archive.files
            if key != "metadata_json"
        }
        metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
    return arrays, metadata


def _window_georeference(dataset: rasterio.DatasetReader, row: int, col: int, patch: int) -> dict[str, Any]:
    window = Window(col, row, patch, patch)
    transform = rasterio.windows.transform(window, dataset.transform)
    bounds = rasterio.windows.bounds(window, dataset.transform)
    return {
        "transform": [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f],
        "bounds": {"left": bounds[0], "bottom": bounds[1], "right": bounds[2], "top": bounds[3]},
        "crs_wkt": dataset.crs.to_wkt() if dataset.crs else None,
        "width": patch,
        "height": patch,
        "row_off": row,
        "col_off": col,
    }


def refuse_completed_archive(dataset_dir: Path) -> None:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = existing.get("dataset_version")
    if version != APPROVED_ARCHIVE["dataset_version"] or existing.get("status") == "complete":
        raise FileExistsError(
            f"{manifest_path} already records dataset version {version}. "
            "Refusing to overwrite or mix it with another archive."
        )


def write_archive(cfg: PatchConfig, index_path: Path) -> dict[str, Any]:
    assert_output_is_not_processed_terrain(cfg.dataset_dir, cfg.processed_dir)
    refuse_completed_archive(cfg.dataset_dir)
    if cfg.patch_size != 256 or cfg.stride != 128:
        raise RuntimeError("The approved archive uses 256-pixel patches and a nominal stride of 128")
    records = load_candidate_index(index_path)
    accepted = assert_approved_index(records)
    fingerprint = terrain_fingerprint(cfg)
    summary_path = cfg.reports_dir / "dry_run_summary.json"
    if summary_path.is_file():
        previous = json.loads(summary_path.read_text(encoding="utf-8")).get("fingerprint", {})
        for key in ("terrain_config_sha256", "terrain_metadata_sha256"):
            if previous.get(key) and previous[key] != fingerprint[key]:
                raise RuntimeError(f"Frozen terrain {key} changed after the approved dry run")
    gaps = terminal_origin_gaps(records, cfg.patch_size, cfg.stride)
    datasets = _open_layers(cfg.processed_dir, PATCH_LAYERS)
    reference = datasets["elevation.tif"]
    georef_template = _window_georeference(reference, 0, 0, cfg.patch_size)
    written: list[dict[str, Any]] = []
    try:
        by_row: dict[int, list[dict[str, Any]]] = {}
        for record in accepted:
            by_row.setdefault(int(record["row"]), []).append(record)
        done = 0
        for row in sorted(by_row):
            strips = _read_strip(datasets, row, cfg.patch_size)
            for record in sorted(by_row[row], key=lambda item: int(item["col"])):
                col = int(record["col"])
                arrays = {}
                for name, spec in ARRAY_SCHEMA.items():
                    values = strips[spec["file"]][:, col : col + cfg.patch_size]
                    if values.shape != (cfg.patch_size, cfg.patch_size) or values.dtype.name != spec["dtype"]:
                        raise RuntimeError(f"{record['patch_id']} {name} is {values.shape} {values.dtype}")
                    arrays[name] = values
                if not set(np.unique(arrays["obstacle_mask"])).issubset({0, 1}):
                    raise RuntimeError(f"{record['patch_id']} obstacle mask uses a value other than 0 or 1")
                georef = _window_georeference(reference, row, col, cfg.patch_size)
                metadata = {
                    "dataset_version": APPROVED_ARCHIVE["dataset_version"],
                    "patch_id": record["patch_id"],
                    "split": record["split"],
                    "row": row,
                    "col": col,
                    "georeference": georef,
                    "statistics": {
                        key: record.get(key)
                        for key in (
                            "elevation_valid_ratio", "feature_valid_ratio", "free_space_ratio",
                            "largest_component_ratio", "n_free_components", "slope_mean_deg",
                            "slope_std_deg", "slope_p95_deg", "roughness_mean_m", "roughness_std_m",
                            "roughness_p95_m", "elevation_range_m", "elevation_std_m", "risk_mean",
                            "risk_std", "risk_p5", "risk_p95", "risk_contrast",
                        )
                    },
                    "difficulty_class": record.get("difficulty_class"),
                    "contains_extreme_pit": bool(record.get("contains_extreme_pit")),
                    "terrain_preprocessing_version": TERRAIN_VERSION,
                    "terrain_config_sha256": fingerprint["terrain_config_sha256"],
                    "terrain_metadata_sha256": fingerprint["terrain_metadata_sha256"],
                    "cost_signature": fingerprint["cost_signature"],
                }
                relative = Path(record["split"]) / f"{record['patch_id']}.npz"
                destination = cfg.dataset_dir / relative
                pack_patch_npz(destination, arrays, metadata)
                with np.load(destination, allow_pickle=False) as stored:
                    for name, values in arrays.items():
                        if not arrays_identical(stored[name], values):
                            raise RuntimeError(f"{record['patch_id']} stored {name} does not match the source window")
                    stored_meta = json.loads(bytes(stored["metadata_json"]).decode("utf-8"))
                if stored_meta["georeference"]["transform"] != georef["transform"]:
                    raise RuntimeError(f"{record['patch_id']} lost its affine transform")
                written.append({
                    "patch_id": record["patch_id"],
                    "split": record["split"],
                    "path": relative.as_posix(),
                    "bytes": destination.stat().st_size,
                    "contains_extreme_pit": bool(record.get("contains_extreme_pit")),
                })
                done += 1
                if done % 100 == 0 or done == len(accepted):
                    logger.info("Wrote %d/%d patch archives", done, len(accepted))
    finally:
        for dataset in datasets.values():
            dataset.close()
    inventory = _inventory_archive(cfg.dataset_dir, written, accepted)
    compressed = sum(item["bytes"] for item in written)
    manifest = {
        "dataset_version": APPROVED_ARCHIVE["dataset_version"],
        "status": "complete",
        "source_products": fingerprint["sources"],
        "source_preprocessing_fingerprint": {
            "terrain_preprocessing_version": TERRAIN_VERSION,
            "terrain_config_sha256": fingerprint["terrain_config_sha256"],
            "terrain_metadata_sha256": fingerprint["terrain_metadata_sha256"],
            "feature_signature": fingerprint["feature_signature"],
            "cost_signature": fingerprint["cost_signature"],
        },
        "patch_generation": {
            "patch_size": cfg.patch_size,
            "nominal_stride": cfg.stride,
            "terminal_edge_windows": True,
            "candidate_windows": APPROVED_ARCHIVE["candidate_windows"],
            "quality_rejected": APPROVED_ARCHIVE["quality_rejected"],
            "spatially_excluded": APPROVED_ARCHIVE["spatially_excluded"],
            "index_sha256": sha256_file(index_path),
            "index_path": str(index_path),
            "terminal_edges": gaps,
            "bands": list(cfg.bands),
            "buffer_pixels": cfg.buffer_pixels,
            "quality_thresholds": {
                "minimum_elevation_valid_ratio": cfg.minimum_elevation_valid_ratio,
                "minimum_feature_valid_ratio": cfg.minimum_feature_valid_ratio,
                "minimum_free_space_ratio": cfg.minimum_free_space_ratio,
                "minimum_largest_component_ratio": cfg.minimum_largest_component_ratio,
            },
        },
        "counts": {
            "accepted": len(accepted),
            "train": APPROVED_ARCHIVE["split_counts"]["train"],
            "val": APPROVED_ARCHIVE["split_counts"]["val"],
            "test": APPROVED_ARCHIVE["split_counts"]["test"],
        },
        "risk_contrast_thresholds": {
            "source": "training split of the approved dry run",
            "low_below": APPROVED_ARCHIVE["risk_contrast_low_below"],
            "high_above": APPROVED_ARCHIVE["risk_contrast_high_above"],
            "classes": ["low_contrast", "moderate_contrast", "high_contrast"],
        },
        "array_schema": {
            name: {"dtype": spec["dtype"], "shape": [cfg.patch_size, cfg.patch_size], "unit": spec["unit"], "nodata": spec["nodata"]}
            for name, spec in ARRAY_SCHEMA.items()
        },
        "nodata_conventions": {name: spec["nodata"] for name, spec in ARRAY_SCHEMA.items()},
        "crs_wkt": georef_template["crs_wkt"],
        "files": written,
        "storage": {
            "compressed_bytes": compressed,
            "uncompressed_bytes": uncompressed_patch_bytes(cfg.patch_size) * len(accepted),
            "bytes_per_patch_uncompressed": uncompressed_patch_bytes(cfg.patch_size),
        },
        "validation": inventory,
        "limitations": list(cfg.limitations) + [
            "These splits measure within-site spatial generalization at the Spirit landing site, not generalization to another Mars site.",
            "Test patches have higher average slope and risk contrast than training patches.",
            "Patches inside one split overlap, so samples from the same split are spatially correlated.",
            "Four accepted test patches contain the same suspected DTM pit.",
            "Terminal-edge windows can overlap their predecessor by more than the nominal 128 pixels.",
        ],
        "generalization": (
            "Train, validation, and test are disjoint regions of one HiRISE scene. "
            "They do not represent other Mars terrain sites."
        ),
    }
    digest_lines = [
        manifest["patch_generation"]["index_sha256"],
        *[f"{item['patch_id']} {item['bytes']} {item['path']}" for item in written],
    ]
    manifest["dataset_fingerprint"] = hashlib.sha256("\n".join(digest_lines).encode("utf-8")).hexdigest()
    write_json(cfg.dataset_dir / "manifest.json", manifest)
    index_copy = cfg.dataset_dir / "index.jsonl"
    with index_copy.open("w", encoding="utf-8") as handle:
        lookup = {item["patch_id"]: item["path"] for item in written}
        for record in accepted:
            row = dict(record)
            row["archive"] = lookup[record["patch_id"]]
            handle.write(json.dumps(row, cls=JsonEncoder, sort_keys=True) + "\n")
    report_copy = cfg.reports_dir / "dataset_manifest.json"
    write_json(report_copy, {key: value for key, value in manifest.items() if key != "files"})
    logger.info(
        "Dataset v1.0 fingerprint %s, compressed %.2f GiB",
        manifest["dataset_fingerprint"],
        compressed / (1024 ** 3),
    )
    return manifest


def _inventory_archive(
    dataset_dir: Path,
    written: Sequence[dict[str, Any]],
    accepted: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    archives = sorted(path.relative_to(dataset_dir).as_posix() for path in dataset_dir.glob("*/*.npz"))
    expected = sorted(item["path"] for item in written)
    return {
        "archive_count": len(archives),
        "expected_count": len(accepted),
        "archive_count_matches_index": archives == expected,
        "unique_patch_ids": len({item["patch_id"] for item in written}) == len(written),
        "every_index_entry_has_a_file": all((dataset_dir / item["path"]).is_file() for item in written),
        "no_extra_archives": archives == expected,
        "pit_flags": sum(bool(item["contains_extreme_pit"]) for item in written),
        "split_pixel_violations": shared_pixels_across_splits(accepted, 256),
        "source_windows_verified_on_write": len(written),
        "loaded_with_allow_pickle_false": len(written),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Crop terrain patches from frozen v1.0 rasters")
    parser.add_argument("--config", type=Path, default=Path("configs/patches.yaml"))
    parser.add_argument("--mode", choices=("dry-run", "write"), default="dry-run")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    if args.mode == "dry-run":
        run_dry_run(cfg)
    else:
        write_archive(cfg, cfg.reports_dir / "candidates.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
