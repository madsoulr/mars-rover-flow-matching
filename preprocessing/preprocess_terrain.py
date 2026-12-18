#!/usr/bin/env python3
"""Terrain preprocessing for the Spirit / Gusev HiRISE stereo pair.

The native DTM is the master grid. Elevation, slope, plane-fit roughness,
an ORTHO image aligned by nodata-aware area averaging, and the derived
planning layers (risk, obstacle, traversability, base cost) are written on
that grid.

ORTHO georeferencing comes from the detached PDS label, not from the
conflicting CRS embedded in the JPEG2000 file. This stage does not build
trajectories, patches, A* paths, or learning data.

Examples
--------
python preprocessing/preprocess_terrain.py --mode features
python preprocessing/preprocess_terrain.py --mode costs
python preprocessing/preprocess_terrain.py --mode all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.windows import Window

try:
    from inspect_data import (
        _finite_valid_mask,
        decode_pds_missing_constant,
        describe_crs,
        read_detached_pds_label,
        read_embedded_pds_label,
    )
except ImportError:  # running as preprocessing.preprocess_terrain
    from preprocessing.inspect_data import (
        _finite_valid_mask,
        decode_pds_missing_constant,
        describe_crs,
        read_detached_pds_label,
        read_embedded_pds_label,
    )

logger = logging.getLogger("preprocess_terrain")

# Verification targets for this HiRISE product. The pipeline still reads CRS,
# affine, shape, and NoData from the source files; these checks only confirm
# that the files are the product the preprocessing was written for.
REQUIRED_RADIUS_M = 3395580.0
REQUIRED_STANDARD_PARALLEL_DEG = -10.0
REQUIRED_CENTRAL_MERIDIAN_DEG = 175.5
REQUIRED_DATUM = "D_MARS"

FEATURE_FILES = (
    "elevation.tif",
    "valid_mask.tif",
    "ortho_aligned.tif",
    "ortho_valid_mask.tif",
    "slope.tif",
    "roughness.tif",
    "feature_valid_mask.tif",
    "hillshade.tif",
)
COST_FILES = (
    "risk.tif",
    "obstacle_mask.tif",
    "traversability.tif",
    "base_cost.tif",
)
FLOAT_NODATA = float("nan")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TerrainConfig:
    repo_root: Path
    dtm: Path
    ortho: Path
    ortho_label: Path
    inspection_report: Path
    processed_dir: Path
    figures_dir: Path
    reports_dir: Path
    mode: str
    tile_size: int
    expected_valid_elevation_count: Optional[int]
    roughness_window: int
    roughness_tolerance_m2: float
    require_full_neighborhood: bool
    slope_reference_deg: float
    roughness_reference_m: float
    slope_weight: float
    roughness_weight: float
    maximum_slope_deg: float
    maximum_roughness_m: float
    alpha: float
    sample_size: int
    sample_seed: int
    histogram_bins: int
    percentiles: tuple[float, ...]
    hillshade_azimuth_deg: float
    hillshade_altitude_deg: float
    preview_max_dim: int
    ortho_min_valid_fraction: float
    raw: dict[str, Any]

    @property
    def roughness_radius(self) -> int:
        return (self.roughness_window - 1) // 2

    def feature_signature(self) -> dict[str, Any]:
        """Parameters that change elevation, slope, roughness, or the ORTHO grid."""
        return {
            "roughness_window": self.roughness_window,
            "roughness_tolerance_m2": self.roughness_tolerance_m2,
            "require_full_neighborhood": self.require_full_neighborhood,
            "ortho_min_valid_fraction": self.ortho_min_valid_fraction,
            "slope_method": "central_finite_difference",
            "smoothing": False,
        }

    def cost_signature(self) -> dict[str, Any]:
        return {
            "slope_reference_deg": self.slope_reference_deg,
            "roughness_reference_m": self.roughness_reference_m,
            "slope_weight": self.slope_weight,
            "roughness_weight": self.roughness_weight,
            "maximum_slope_deg": self.maximum_slope_deg,
            "maximum_roughness_m": self.maximum_roughness_m,
            "alpha": self.alpha,
        }


def _resolve(path_value: str, repo_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (repo_root / path).resolve()


def load_config(path: Path) -> TerrainConfig:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required. Install requirements.txt.") from exc

    repo_root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")

    def section(name: str) -> dict[str, Any]:
        value = raw.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"Config section {name!r} must be a mapping")
        return value

    inputs = section("inputs")
    outputs = section("outputs")
    processing = section("processing")
    rough = section("roughness")
    risk = section("risk")
    obstacle = section("obstacle")
    cost = section("cost")
    stats = section("statistics")
    shade = section("hillshade")
    visual = section("visualization")
    ortho = section("ortho")
    percentiles = tuple(float(p) for p in stats.get("percentiles", [1, 5, 25, 50, 75, 90, 95, 99]))
    expected = processing.get("expected_valid_elevation_count")
    cfg = TerrainConfig(
        repo_root=repo_root,
        dtm=_resolve(inputs["dtm"], repo_root),
        ortho=_resolve(inputs["ortho"], repo_root),
        ortho_label=_resolve(inputs["ortho_label"], repo_root),
        inspection_report=_resolve(
            inputs.get("inspection_report", "outputs/reports/data_inspection.json"),
            repo_root,
        ),
        processed_dir=_resolve(outputs.get("processed_dir", "data/processed"), repo_root),
        figures_dir=_resolve(outputs.get("figures_dir", "outputs/figures"), repo_root),
        reports_dir=_resolve(outputs.get("reports_dir", "outputs/reports"), repo_root),
        mode=str(processing.get("mode", "features")),
        tile_size=int(processing.get("tile_size", 1024)),
        expected_valid_elevation_count=None if expected is None else int(expected),
        roughness_window=int(rough.get("window_size", 5)),
        roughness_tolerance_m2=float(rough.get("negative_variance_tolerance_m2", 1e-8)),
        require_full_neighborhood=bool(rough.get("require_full_neighborhood", True)),
        slope_reference_deg=float(risk["slope_reference_deg"]),
        roughness_reference_m=float(risk["roughness_reference_m"]),
        slope_weight=float(risk["slope_weight"]),
        roughness_weight=float(risk["roughness_weight"]),
        maximum_slope_deg=float(obstacle["maximum_slope_deg"]),
        maximum_roughness_m=float(obstacle["maximum_roughness_m"]),
        alpha=float(cost["alpha"]),
        sample_size=int(stats.get("sample_size", 2_000_000)),
        sample_seed=int(stats.get("seed", 42)),
        histogram_bins=int(stats.get("histogram_bins", 128)),
        percentiles=percentiles,
        hillshade_azimuth_deg=float(shade.get("azimuth_deg", 315.0)),
        hillshade_altitude_deg=float(shade.get("altitude_deg", 45.0)),
        preview_max_dim=int(visual.get("preview_max_dim", 1400)),
        ortho_min_valid_fraction=float(ortho.get("min_valid_fraction", 0.01)),
        raw=raw,
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: TerrainConfig) -> None:
    errors: list[str] = []
    if cfg.mode not in {"features", "costs", "all"}:
        errors.append(f"mode must be features, costs, or all (got {cfg.mode})")
    if cfg.tile_size < 32:
        errors.append("tile_size must be >= 32")
    if cfg.roughness_window < 3 or cfg.roughness_window % 2 == 0:
        errors.append("roughness window_size must be an odd integer >= 3")
    if not cfg.require_full_neighborhood:
        errors.append(
            "Partial roughness neighborhoods are not implemented. "
            "Set roughness.require_full_neighborhood to true."
        )
    if cfg.roughness_tolerance_m2 < 0:
        errors.append("negative_variance_tolerance_m2 must be >= 0")
    if cfg.slope_reference_deg <= 0 or cfg.roughness_reference_m <= 0:
        errors.append("risk reference values must be > 0")
    if cfg.slope_weight < 0 or cfg.roughness_weight < 0:
        errors.append("risk weights must be >= 0")
    if abs((cfg.slope_weight + cfg.roughness_weight) - 1.0) > 1e-6:
        errors.append(
            "slope_weight + roughness_weight must equal 1 so risk stays in [0, 1] "
            f"(got {cfg.slope_weight + cfg.roughness_weight})"
        )
    if cfg.maximum_slope_deg <= 0 or cfg.maximum_roughness_m <= 0:
        errors.append("obstacle thresholds must be > 0")
    if cfg.alpha < 0:
        errors.append("cost alpha must be >= 0")
    if cfg.sample_size < 1:
        errors.append("statistics.sample_size must be >= 1")
    if cfg.histogram_bins < 2:
        errors.append("histogram_bins must be >= 2")
    if not cfg.percentiles:
        errors.append("at least one percentile is required")
    if not (0.0 <= cfg.hillshade_altitude_deg <= 90.0):
        errors.append("hillshade altitude must be in [0, 90]")
    if not (0.0 <= cfg.ortho_min_valid_fraction < 1.0):
        errors.append("ortho min_valid_fraction must be in [0, 1)")
    if errors:
        raise ValueError("Invalid terrain configuration:\n- " + "\n- ".join(errors))


# ---------------------------------------------------------------------------
# Grid, CRS, provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridSpec:
    """A north-up raster grid. pixel_size_y is signed (negative when north is up)."""

    width: int
    height: int
    transform: Affine
    crs: Any
    crs_wkt: str
    col_off: int = 0
    row_off: int = 0

    @property
    def dx(self) -> float:
        return abs(float(self.transform.a))

    @property
    def dy(self) -> float:
        return abs(float(self.transform.e))

    @property
    def bounds(self) -> dict[str, float]:
        left, bottom, right, top = array_bounds(self.height, self.width, self.transform)
        return {
            "left": float(left),
            "bottom": float(bottom),
            "right": float(right),
            "top": float(top),
        }


def extract_projection_parameters(crs: Any) -> dict[str, Any]:
    """Pull datum, radius, standard parallel, and central meridian from WKT."""
    wkt = crs.to_wkt() if crs is not None else ""
    datum_m = re.search(r'DATUM\["([^"]+)"', wkt)
    radius_m = re.search(r'(?:SPHEROID|ELLIPSOID)\["[^"]+",\s*([0-9.]+)', wkt)
    parallel = re.search(r'PARAMETER\["standard_parallel_1",\s*([-\d.]+)\]', wkt, re.I)
    meridian = re.search(r'PARAMETER\["central_meridian",\s*([-\d.]+)\]', wkt, re.I)
    lat0 = re.search(r'PARAMETER\["latitude_of_origin",\s*([-\d.]+)\]', wkt, re.I)
    return {
        "datum": datum_m.group(1) if datum_m else None,
        "radius_m": float(radius_m.group(1)) if radius_m else None,
        "standard_parallel_deg": float(parallel.group(1)) if parallel else None,
        "central_meridian_deg": float(meridian.group(1)) if meridian else None,
        "latitude_of_origin_deg": float(lat0.group(1)) if lat0 else None,
        "wkt": wkt,
    }


def assert_master_crs(params: dict[str, Any], label: str) -> None:
    problems: list[str] = []
    datum = (params.get("datum") or "").upper()
    if REQUIRED_DATUM not in datum:
        problems.append(f"datum is {params.get('datum')!r}, expected {REQUIRED_DATUM}")
    radius = params.get("radius_m")
    if radius is None or abs(radius - REQUIRED_RADIUS_M) > 0.01:
        problems.append(f"radius is {radius}, expected {REQUIRED_RADIUS_M} m")
    parallel = params.get("standard_parallel_deg")
    if parallel is None or abs(parallel - REQUIRED_STANDARD_PARALLEL_DEG) > 1e-6:
        problems.append(
            f"standard parallel is {parallel}, expected {REQUIRED_STANDARD_PARALLEL_DEG}"
        )
    meridian = params.get("central_meridian_deg")
    if meridian is None or abs(meridian - REQUIRED_CENTRAL_MERIDIAN_DEG) > 1e-6:
        problems.append(
            f"central meridian is {meridian}, expected {REQUIRED_CENTRAL_MERIDIAN_DEG}"
        )
    if problems:
        raise RuntimeError(
            f"{label} does not match the required Mars Equirectangular definition:\n- "
            + "\n- ".join(problems)
        )


def equirectangular_scale_factors(
    latitude_deg: float, standard_parallel_deg: float
) -> dict[str, float]:
    """Map-distance / ground-distance scale factors for equidistant cylindrical.

    Northing is true scale. Easting is true scale only on the standard parallel.
    """
    cos_lat = math.cos(math.radians(latitude_deg))
    cos_parallel = math.cos(math.radians(standard_parallel_deg))
    if abs(cos_lat) < 1e-8:
        raise ValueError("Latitude is too close to a pole for this scale factor")
    easting_map_over_ground = cos_parallel / cos_lat
    return {
        "northing_map_over_ground": 1.0,
        "easting_map_over_ground": easting_map_over_ground,
        "easting_ground_over_map": cos_lat / cos_parallel,
    }


def latitude_from_northing(northing_m: float, radius_m: float) -> float:
    """Planetocentric latitude for y = R * latitude_radians and zero false northing."""
    return math.degrees(northing_m / radius_m)


def distortion_note(latitude_deg: float, standard_parallel_deg: float, radius_m: float) -> dict[str, Any]:
    scales = equirectangular_scale_factors(latitude_deg, standard_parallel_deg)
    stretch = scales["easting_map_over_ground"]
    percent = (stretch - 1.0) * 100.0
    note = (
        "Slope and roughness use the projected easting and northing spacing as the "
        "horizontal distance. On this equirectangular (equidistant cylindrical) sphere "
        f"of radius {radius_m:.0f} m, northing is true scale. Easting is true scale "
        f"only on the standard parallel at {standard_parallel_deg:.1f} deg. At the "
        f"scene center latitude ({latitude_deg:.4f} deg), one projected metre of "
        f"easting covers {scales['easting_ground_over_map']:.6f} m on the ground "
        f"(map/ground = {stretch:.6f}). East-west derivatives computed from projected "
        f"metres are therefore about {percent:.2f}% smaller than derivatives computed "
        "from local ground distance. The slope map keeps the projected-distance "
        "approximation and does not apply this correction."
    )
    return {
        "scene_center_latitude_deg": latitude_deg,
        "standard_parallel_deg": standard_parallel_deg,
        "radius_m": radius_m,
        **scales,
        "easting_gradient_bias_percent": -percent,
        "note": note,
    }


def measure_grid_phase(dtm_transform: Affine, ortho_transform: Affine) -> dict[str, float]:
    dx = float(ortho_transform.c - dtm_transform.c)
    dy = float(ortho_transform.f - dtm_transform.f)
    return {
        "origin_delta_x_m": dx,
        "origin_delta_y_m": dy,
        "origin_delta_dtm_pixels_x": dx / float(dtm_transform.a),
        "origin_delta_dtm_pixels_y": dy / float(dtm_transform.e),
        "resolution_scale_x": abs(float(dtm_transform.a) / float(ortho_transform.a)),
        "resolution_scale_y": abs(float(dtm_transform.e) / float(ortho_transform.e)),
        "ortho_pixel_size_x_m": float(ortho_transform.a),
        "ortho_pixel_size_y_m": float(ortho_transform.e),
    }


def select_ortho_georeferencing(
    pds_crs: Any,
    pds_transform: Affine,
    pds_width: int,
    pds_height: int,
    jp2_crs: Any,
    jp2_transform: Affine,
    jp2_width: int,
    jp2_height: int,
) -> dict[str, Any]:
    """Choose the PDS label CRS and affine. Record and ignore the JP2 CRS."""
    if (pds_width, pds_height) != (jp2_width, jp2_height):
        raise RuntimeError(
            "JP2 pixel dimensions do not match the PDS label "
            f"({jp2_width}x{jp2_height} vs {pds_width}x{pds_height}). "
            "Refusing to apply the PDS transform to a different pixel grid."
        )
    pds_params = extract_projection_parameters(pds_crs)
    jp2_params = extract_projection_parameters(jp2_crs)
    assert_master_crs(pds_params, "ORTHO PDS label CRS")
    _, _, _, pds_warnings, pds_datum, pds_proj, _ = describe_crs(pds_crs)
    _, _, _, jp2_warnings, jp2_datum, jp2_proj, _ = describe_crs(jp2_crs)
    wkt_differ = pds_crs.to_wkt() != jp2_crs.to_wkt()
    decision = {
        "used": "pds_detached_label",
        "ignored": "jp2_embedded_crs" if wkt_differ else None,
        "wkt_differs": wkt_differ,
        "reason": (
            "The JPEG2000 GeoJP2 box does not carry the same Mars radius and "
            "equirectangular parameterization as the PDS label. The PDS label "
            "matches the DTM (D_MARS, radius 3395580 m, standard parallel -10 deg, "
            "central meridian 175.5 deg). Pixel values are read from the JP2, but "
            "the source CRS and affine passed to the resampler are the PDS label "
            "values. The embedded JP2 CRS is not used to reproject."
        ),
        "pds": {
            "driver_expected": "PDS",
            "width": pds_width,
            "height": pds_height,
            "transform": affine_list(pds_transform),
            "datum": pds_datum,
            "projection": pds_proj,
            "warnings": pds_warnings,
            "parameters": {k: v for k, v in pds_params.items() if k != "wkt"},
            "wkt": pds_params["wkt"],
        },
        "jp2_embedded": {
            "width": jp2_width,
            "height": jp2_height,
            "transform": affine_list(jp2_transform),
            "datum": jp2_datum,
            "projection": jp2_proj,
            "warnings": jp2_warnings,
            "parameters": {k: v for k, v in jp2_params.items() if k != "wkt"},
            "wkt": jp2_params["wkt"],
        },
        "epsg_note": (
            "The PDS WKT cites EPSG:9001 (metre) and EPSG:9122 (degree) as unit "
            "codes only. No Earth geographic CRS (EPSG:4326, EPSG:3857, WGS84) is used."
        ),
    }
    return decision


def affine_list(transform: Affine) -> list[float]:
    return [float(transform.a), float(transform.b), float(transform.c),
            float(transform.d), float(transform.e), float(transform.f)]


def resolve_run_dirs(
    cfg: TerrainConfig,
    output_dir_override: Optional[Path],
) -> tuple[Path, Path, Path]:
    """Output locations for a full-grid run."""
    if output_dir_override is None:
        return cfg.processed_dir.resolve(), cfg.figures_dir, cfg.reports_dir
    processed = output_dir_override.resolve()
    return processed, processed / "figures", processed / "reports"


# ---------------------------------------------------------------------------
# Numeric terrain kernels
# ---------------------------------------------------------------------------


def elevations_from_raw(
    raw: np.ndarray,
    nodata_values: Iterable[Optional[float]],
    scale: float,
    offset: float,
    *,
    mask_band: Optional[np.ndarray] = None,
    treat_zero_as_nodata: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Apply scale and offset only after NoData, mask, and non-finite removal.

    Invalid elevation is NaN. Negative elevations are preserved.
    """
    sentinel_valid = _finite_valid_mask(
        raw, nodata_values, treat_zero_as_nodata=treat_zero_as_nodata
    )
    valid = sentinel_valid.copy()
    mask_additional = 0
    mask_ignored = 0
    if mask_band is not None:
        mask_ok = np.asarray(mask_band) > 0
        if not np.any(mask_ok):
            mask_ignored = int(sentinel_valid.sum())
        else:
            extra = sentinel_valid & ~mask_ok
            mask_additional = int(extra.sum())
            valid = sentinel_valid & mask_ok
    elevation = np.full(raw.shape, np.nan, dtype=np.float64)
    if np.any(valid):
        elevation[valid] = raw[valid].astype(np.float64) * float(scale) + float(offset)
        finite = np.isfinite(elevation)
        lost = int(np.count_nonzero(valid & ~finite))
        valid = valid & finite
        elevation[~valid] = np.nan
    else:
        lost = 0
    info = {
        "sentinel_valid": int(sentinel_valid.sum()),
        "valid": int(valid.sum()),
        "mask_additional_invalid": mask_additional,
        "mask_ignored_all_zero": mask_ignored,
        "non_finite_after_scale": lost,
    }
    return elevation, valid, info


def stabilize_residual_variance(
    variance: np.ndarray, tolerance_m2: float
) -> tuple[np.ndarray, int, int]:
    """Clamp only tiny negative variances caused by roundoff.

    Variances below ``-tolerance_m2`` are marked NaN and counted as rejected.
    """
    out = np.array(variance, dtype=np.float64, copy=True)
    finite = np.isfinite(out)
    rejected_mask = finite & (out < -tolerance_m2)
    clamped_mask = finite & (out < 0.0) & ~rejected_mask
    out[clamped_mask] = 0.0
    out[rejected_mask] = np.nan
    return out, int(clamped_mask.sum()), int(rejected_mask.sum())


def central_gradients(
    elevation: np.ndarray, dx: float, dy: float
) -> tuple[np.ndarray, np.ndarray]:
    """Central differences in metres of elevation per metre of projected distance.

    ``zx`` is positive toward the east. ``zy`` is positive toward the north.
    A pixel is finite only when it and its four edge neighbors are finite.
    Raster borders and incomplete neighborhoods are NaN. NoData is never
    replaced by zero before the difference.
    """
    z = np.asarray(elevation, dtype=np.float64)
    zx = np.full(z.shape, np.nan, dtype=np.float64)
    zy = np.full(z.shape, np.nan, dtype=np.float64)
    if z.shape[0] < 3 or z.shape[1] < 3:
        return zx, zy
    if dx <= 0 or dy <= 0:
        raise ValueError("Grid spacing must be positive")
    east = (z[1:-1, 2:] - z[1:-1, :-2]) / (2.0 * dx)
    # Row index increases southward, so the northern neighbor is row-1.
    north = (z[:-2, 1:-1] - z[2:, 1:-1]) / (2.0 * dy)
    ok = (
        np.isfinite(z[1:-1, 1:-1])
        & np.isfinite(z[1:-1, :-2])
        & np.isfinite(z[1:-1, 2:])
        & np.isfinite(z[:-2, 1:-1])
        & np.isfinite(z[2:, 1:-1])
    )
    zx[1:-1, 1:-1] = np.where(ok, east, np.nan)
    zy[1:-1, 1:-1] = np.where(ok, north, np.nan)
    return zx, zy


def slope_degrees_from_gradients(zx: np.ndarray, zy: np.ndarray) -> np.ndarray:
    """Slope = degrees(arctan(sqrt(zx^2 + zy^2))). NaN stays NaN."""
    slope = np.full(zx.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(zx) & np.isfinite(zy)
    slope[ok] = np.degrees(np.arctan(np.hypot(zx[ok], zy[ok])))
    return slope


def hillshade_from_gradients(
    zx: np.ndarray,
    zy: np.ndarray,
    azimuth_deg: float,
    altitude_deg: float,
) -> np.ndarray:
    """Cosine hillshade in [0, 1].

    Azimuth is the direction the illumination comes from, measured clockwise
    from projected north. ``zy`` must be the northward derivative. Flat
    terrain equals sin(altitude). Invalid gradients stay NaN.
    """
    shade = np.full(zx.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(zx) & np.isfinite(zy)
    if not np.any(ok):
        return shade
    slope = np.arctan(np.hypot(zx, zy))
    # Downhill azimuth, clockwise from north: atan2(east, north) of -gradient.
    aspect = np.arctan2(-zx, -zy)
    zenith = math.radians(90.0 - altitude_deg)
    azimuth = math.radians(azimuth_deg)
    value = np.cos(zenith) * np.cos(slope) + np.sin(zenith) * np.sin(slope) * np.cos(
        azimuth - aspect
    )
    shade[ok] = np.clip(value[ok], 0.0, 1.0)
    return shade


def _window_sums(values: np.ndarray, window: int) -> np.ndarray:
    """Sum of every ``window`` by ``window`` block.

    Output[i, j] sums ``values[i:i+window, j:j+window]`` and is aligned with
    the window's top-left corner.
    """
    height, width = values.shape
    integral = np.zeros((height + 1, width + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(values, axis=0), axis=1)
    return (
        integral[window:, window:]
        - integral[:-window, window:]
        - integral[window:, :-window]
        + integral[:-window, :-window]
    )


def _weighted_column_sum(values: np.ndarray, window: int, weights: np.ndarray) -> np.ndarray:
    """Window sum of values * column-weight. Top-left aligned, shape (H-k+1, W-k+1)."""
    height, width = values.shape
    vertical = np.zeros((height + 1, width), dtype=np.float64)
    vertical[1:] = np.cumsum(values, axis=0)
    column_sum = vertical[window:] - vertical[:-window]
    view = np.lib.stride_tricks.sliding_window_view(column_sum, window, axis=1)
    return np.einsum("ijk,k->ij", view, weights, optimize=True)


def _weighted_row_sum(values: np.ndarray, window: int, weights: np.ndarray) -> np.ndarray:
    """Window sum of values * row-weight. Top-left aligned."""
    height, width = values.shape
    horizontal = np.zeros((height, width + 1), dtype=np.float64)
    horizontal[:, 1:] = np.cumsum(values, axis=1)
    row_sum = horizontal[:, window:] - horizontal[:, :-window]
    view = np.lib.stride_tricks.sliding_window_view(row_sum, window, axis=0)
    return np.einsum("ijk,k->ij", view, weights, optimize=True)


def plane_roughness(
    elevation: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    radius: int,
    tolerance_m2: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """RMS residual to a least-squares plane over a full odd window.

    For a complete window with coordinates centered on the pixel, the normal
    matrix is diagonal. With ``n = k*k`` and relative coordinates ``x``, ``y``::

        residual_variance = (
            sum(z^2) - sum(z)^2 / n - sum(x z)^2 / sum(x^2) - sum(y z)^2 / sum(y^2)
        ) / n

    Elevations are centered by a single array constant before the sums so the
    residual of a large vertical offset stays accurate in float64. Only a
    fully valid window produces a value. The returned array has the same
    shape as ``elevation``; incomplete borders are NaN.
    """
    z = np.asarray(elevation, dtype=np.float64)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(z)
    roughness = np.full(z.shape, np.nan, dtype=np.float64)
    stats = {"negative_variance_clamped": 0, "negative_variance_rejected": 0}
    if radius < 1:
        raise ValueError("Roughness radius must be >= 1")
    window = 2 * radius + 1
    if z.shape[0] < window or z.shape[1] < window:
        return roughness, stats

    finite_values = z[mask]
    center = float(finite_values.mean()) if finite_values.size else 0.0
    centered = np.where(mask, z - center, 0.0)
    weight = mask.astype(np.float64)

    # x increases east with column. y increases north, so the top row of the
    # window (small row index) has the positive northing.
    offsets = np.arange(window, dtype=np.float64) - radius
    x_off = offsets * dx
    y_off = -offsets * dy
    sum_x2 = window * float(np.sum(x_off ** 2))
    sum_y2 = window * float(np.sum(y_off ** 2))
    count = window * window
    if sum_x2 <= 0 or sum_y2 <= 0:
        raise ValueError("Plane-fit coordinate energy is zero; check grid spacing")

    sum_z = _window_sums(centered, window)
    sum_z2 = _window_sums(centered * centered, window)
    sum_n = _window_sums(weight, window)
    sum_xz = _weighted_column_sum(centered, window, x_off)
    sum_yz = _weighted_row_sum(centered, window, y_off)
    full = sum_n == count
    variance = np.full(sum_z.shape, np.nan, dtype=np.float64)
    if np.any(full):
        rss = (
            sum_z2
            - (sum_z ** 2) / count
            - (sum_xz ** 2) / sum_x2
            - (sum_yz ** 2) / sum_y2
        )
        variance_full = np.full(sum_z.shape, np.nan, dtype=np.float64)
        variance_full[full] = rss[full] / count
        variance, n_clamp, n_reject = stabilize_residual_variance(
            variance_full, tolerance_m2
        )
        stats["negative_variance_clamped"] = n_clamp
        stats["negative_variance_rejected"] = n_reject
    usable = full & np.isfinite(variance) & (variance >= 0.0)
    placed = np.full(sum_z.shape, np.nan, dtype=np.float64)
    placed[usable] = np.sqrt(variance[usable])
    roughness[radius : radius + placed.shape[0], radius : radius + placed.shape[1]] = placed
    return roughness, stats


def slope_and_roughness(
    elevation: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    radius: int,
    tolerance_m2: float,
    azimuth_deg: float,
    altitude_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Slope (degrees), roughness (metres), and hillshade for one array."""
    zx, zy = central_gradients(elevation, dx, dy)
    slope = slope_degrees_from_gradients(zx, zy)
    shade = hillshade_from_gradients(zx, zy, azimuth_deg, altitude_deg)
    rough, rough_stats = plane_roughness(elevation, valid, dx, dy, radius, tolerance_m2)
    return slope, rough, shade, rough_stats


def iter_core_tiles(height: int, width: int, tile_size: int) -> Iterable[tuple[int, int, int, int]]:
    for row0 in range(0, height, tile_size):
        for col0 in range(0, width, tile_size):
            yield row0, col0, min(tile_size, height - row0), min(tile_size, width - col0)


def slope_roughness_tiled(
    elevation: np.ndarray,
    valid: np.ndarray,
    dx: float,
    dy: float,
    radius: int,
    tolerance_m2: float,
    tile_size: int,
    azimuth_deg: float = 315.0,
    altitude_deg: float = 45.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Tile ``slope_and_roughness`` with real halo pixels and no fill seams."""
    slope = np.full(elevation.shape, np.nan, dtype=np.float64)
    rough = np.full(elevation.shape, np.nan, dtype=np.float64)
    shade = np.full(elevation.shape, np.nan, dtype=np.float64)
    totals = {"negative_variance_clamped": 0, "negative_variance_rejected": 0}
    halo = max(radius, 1)
    height, width = elevation.shape
    for row0, col0, core_h, core_w in iter_core_tiles(height, width, tile_size):
        r0 = max(0, row0 - halo)
        c0 = max(0, col0 - halo)
        r1 = min(height, row0 + core_h + halo)
        c1 = min(width, col0 + core_w + halo)
        s, r, h, info = slope_and_roughness(
            elevation[r0:r1, c0:c1],
            valid[r0:r1, c0:c1],
            dx,
            dy,
            radius,
            tolerance_m2,
            azimuth_deg,
            altitude_deg,
        )
        i0 = row0 - r0
        j0 = col0 - c0
        slope[row0 : row0 + core_h, col0 : col0 + core_w] = s[i0 : i0 + core_h, j0 : j0 + core_w]
        rough[row0 : row0 + core_h, col0 : col0 + core_w] = r[i0 : i0 + core_h, j0 : j0 + core_w]
        shade[row0 : row0 + core_h, col0 : col0 + core_w] = h[i0 : i0 + core_h, j0 : j0 + core_w]
        totals["negative_variance_clamped"] += info["negative_variance_clamped"]
        totals["negative_variance_rejected"] += info["negative_variance_rejected"]
    return slope, rough, shade, totals


def compute_risk(
    slope: np.ndarray,
    roughness: np.ndarray,
    slope_reference_deg: float,
    roughness_reference_m: float,
    slope_weight: float,
    roughness_weight: float,
) -> np.ndarray:
    """Global ratio risk in [0, 1]. Invalid inputs stay NaN.

    Each layer is divided by its own reference and clipped. There is no
    per-window or per-patch min-max normalization.
    """
    risk = np.full(slope.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(slope) & np.isfinite(roughness)
    if not np.any(ok):
        return risk
    s_norm = np.clip(slope[ok] / slope_reference_deg, 0.0, 1.0)
    r_norm = np.clip(roughness[ok] / roughness_reference_m, 0.0, 1.0)
    risk[ok] = slope_weight * s_norm + roughness_weight * r_norm
    return risk


def compute_obstacle(
    elevation_valid: np.ndarray,
    feature_valid: np.ndarray,
    slope: np.ndarray,
    roughness: np.ndarray,
    maximum_slope_deg: float,
    maximum_roughness_m: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """uint8 obstacle mask. 1 = blocked, 0 = free. No NoData code is used."""
    elev_ok = np.asarray(elevation_valid, dtype=bool)
    feat_ok = np.asarray(feature_valid, dtype=bool) & np.isfinite(slope) & np.isfinite(roughness)
    missing = ~elev_ok
    invalid_features = elev_ok & ~feat_ok
    steep = feat_ok & (slope >= maximum_slope_deg)
    rough = feat_ok & (roughness >= maximum_roughness_m)
    both = steep & rough
    geometric = steep | rough
    blocked = missing | invalid_features | geometric
    counts = {
        "missing_elevation": int(missing.sum()),
        "invalid_derived_features": int(invalid_features.sum()),
        "excessive_slope": int(steep.sum()),
        "excessive_roughness": int(rough.sum()),
        "excessive_slope_and_roughness": int(both.sum()),
        "combined_geometric": int(geometric.sum()),
        "blocked_total": int(blocked.sum()),
        "free_total": int((~blocked).sum()),
        "raster_pixels": int(blocked.size),
        "valid_elevation_pixels": int(elev_ok.sum()),
        "feature_valid_pixels": int(feat_ok.sum()),
    }
    return blocked.astype(np.uint8), counts


def compute_traversability(risk: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """1 - risk on free cells. Blocked cells are 0, which is ambiguous with risk = 1."""
    out = np.zeros(risk.shape, dtype=np.float64)
    free = np.asarray(blocked) == 0
    out[free] = 1.0 - risk[free]
    return out


def compute_base_cost(risk: np.ndarray, blocked: np.ndarray, alpha: float) -> np.ndarray:
    """1 + alpha * risk on free cells. Blocked cells are NaN."""
    out = np.full(risk.shape, np.nan, dtype=np.float64)
    free = np.asarray(blocked) == 0
    out[free] = 1.0 + float(alpha) * risk[free]
    return out


def merge_counts(total: dict[str, int], part: dict[str, int]) -> None:
    for key, value in part.items():
        total[key] = total.get(key, 0) + int(value)


def obstacle_percentages(counts: dict[str, int]) -> dict[str, Any]:
    raster = counts["raster_pixels"]
    valid = counts["valid_elevation_pixels"]
    feature = counts["feature_valid_pixels"]
    keys = (
        "missing_elevation",
        "invalid_derived_features",
        "excessive_slope",
        "excessive_roughness",
        "excessive_slope_and_roughness",
        "combined_geometric",
        "blocked_total",
        "free_total",
    )

    def pct(numerator: int, denominator: int) -> Optional[float]:
        if denominator <= 0:
            return None
        return 100.0 * numerator / denominator

    return {
        "definition": {
            "missing_elevation": "Elevation mask is invalid. Negative elevations are not in this class.",
            "invalid_derived_features": (
                "Elevation is valid, but slope or roughness is invalid because the "
                "derivative neighborhood or the roughness window is incomplete."
            ),
            "excessive_slope": (
                "Feature-valid pixels with slope >= maximum_slope_deg. "
                "This count includes pixels that also exceed the roughness threshold."
            ),
            "excessive_roughness": (
                "Feature-valid pixels with roughness >= maximum_roughness_m. "
                "This count includes pixels that also exceed the slope threshold."
            ),
            "combined_geometric": (
                "Feature-valid pixels blocked by slope, roughness, or both."
            ),
            "valid_terrain": "Pixels with a valid elevation (valid_mask = 1).",
            "blocked_on_valid_elevation": (
                "Valid-elevation pixels blocked by an incomplete neighborhood or by "
                "slope/roughness. Missing elevation is excluded from this share."
            ),
            "thresholds": (
                "Experimental geometric constraints for later planning experiments. "
                "They are not a validated model of Spirit rover mobility, and the "
                "rover footprint is not inflated."
            ),
        },
        "percent_of_raster": {key: pct(counts[key], raster) for key in keys},
        # Missing elevation is outside the valid-elevation set, so its share of
        # that set is zero. blocked_total includes those missing pixels and is
        # therefore not a percentage of valid terrain.
        "percent_of_valid_elevation": {
            "missing_elevation": 0.0 if valid else None,
            "invalid_derived_features": pct(counts["invalid_derived_features"], valid),
            "excessive_slope": pct(counts["excessive_slope"], valid),
            "excessive_roughness": pct(counts["excessive_roughness"], valid),
            "excessive_slope_and_roughness": pct(counts["excessive_slope_and_roughness"], valid),
            "combined_geometric": pct(counts["combined_geometric"], valid),
            "blocked_on_valid_elevation": pct(
                counts["invalid_derived_features"] + counts["combined_geometric"],
                valid,
            ),
            "free_total": pct(counts["free_total"], valid),
        },
        "percent_of_feature_valid": {
            key: pct(counts[key], feature)
            for key in (
                "excessive_slope",
                "excessive_roughness",
                "excessive_slope_and_roughness",
                "combined_geometric",
                "free_total",
            )
        },
    }


# ---------------------------------------------------------------------------
# ORTHO area average
# ---------------------------------------------------------------------------


def _same_projected_crs(src_crs: Any, dst_crs: Any) -> bool:
    src = extract_projection_parameters(src_crs)
    dst = extract_projection_parameters(dst_crs)
    for key in ("radius_m", "standard_parallel_deg", "central_meridian_deg"):
        if src.get(key) is None or dst.get(key) is None:
            return False
        if abs(float(src[key]) - float(dst[key])) > 1e-4:
            return False
    return True


def _axis_edges(origin: float, pixel_size: float, count: int) -> tuple[np.ndarray, np.ndarray]:
    starts = origin + np.arange(count, dtype=np.float64) * pixel_size
    ends = starts + pixel_size
    return np.minimum(starts, ends), np.maximum(starts, ends)


def area_average_onto_grid(
    source: np.ndarray,
    source_valid: np.ndarray,
    src_transform: Affine,
    src_crs: Any,
    destination_shape: tuple[int, int],
    dst_transform: Affine,
    dst_crs: Any,
    min_valid_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodata-aware area average onto an explicit destination grid.

    Source and destination CRS must be the same Mars equirectangular
    definition. The average is the exact intersection-area mean of the valid
    source pixels; invalid pixels contribute neither value nor weight.
    Coverage is the fraction of each destination pixel covered by valid
    source area. JPEG2000 overviews cannot participate because the source is
    an in-memory native-resolution window.

    GDAL's ``Resampling.average`` is not used. On a 4:1 grid whose edges
    coincide, that kernel (GDAL 3.12) copies a block average into the
    neighboring destination pixel instead of partitioning the plane. The
    transforms passed in are still the Rasterio affines of the PDS source
    and the DTM destination.
    """
    if source.shape != source_valid.shape:
        raise ValueError("Source values and validity mask shapes differ")
    if source.ndim != 2:
        raise ValueError("Source array must be 2-D")
    if not _same_projected_crs(src_crs, dst_crs):
        raise RuntimeError(
            "Refusing to average the ORTHO onto the DTM because the source and "
            "destination CRS differ. Pass the PDS-label CRS for the ORTHO and "
            "the DTM CRS for the destination; do not pass the embedded JP2 CRS."
        )
    for transform, name in ((src_transform, "source"), (dst_transform, "destination")):
        if transform.b != 0 or transform.d != 0:
            raise ValueError(f"{name} transform is rotated; area averaging expects a north-up grid")

    dst_h, dst_w = destination_shape
    values = np.full((dst_h, dst_w), np.nan, dtype=np.float64)
    valid_mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
    coverage = np.zeros((dst_h, dst_w), dtype=np.float64)
    if dst_h == 0 or dst_w == 0 or source.size == 0:
        return values, valid_mask, coverage

    src_h, src_w = source.shape
    src_x0, src_x1 = _axis_edges(float(src_transform.c), float(src_transform.a), src_w)
    src_y0, src_y1 = _axis_edges(float(src_transform.f), float(src_transform.e), src_h)
    dst_x0, dst_x1 = _axis_edges(float(dst_transform.c), float(dst_transform.a), dst_w)
    dst_y0, dst_y1 = _axis_edges(float(dst_transform.f), float(dst_transform.e), dst_h)
    pixel_area = float((dst_x1[0] - dst_x0[0]) * (dst_y1[0] - dst_y0[0]))
    if pixel_area <= 0:
        raise ValueError("Destination pixel area is not positive")

    filled = np.where(source_valid, source, 0.0).astype(np.float64, copy=False)
    weights = np.asarray(source_valid, dtype=np.float64)
    threshold = max(float(min_valid_fraction), 0.0)
    # Ignore intersections smaller than a micrometre. Exact edge contact is zero.
    touch = 1e-6

    x_overlap_any = np.minimum(src_x1, float(dst_x1.max())) - np.maximum(src_x0, float(dst_x0.min()))
    cols = np.flatnonzero(x_overlap_any > touch)
    if cols.size == 0:
        return values, valid_mask, coverage
    sx0 = src_x0[cols]
    sx1 = src_x1[cols]
    x_overlap = np.minimum(dst_x1[:, None], sx1[None, :]) - np.maximum(dst_x0[:, None], sx0[None, :])
    np.clip(x_overlap, 0.0, None, out=x_overlap)

    for row in range(dst_h):
        y_overlap = np.minimum(src_y1, dst_y1[row]) - np.maximum(src_y0, dst_y0[row])
        rows = np.flatnonzero(y_overlap > touch)
        if rows.size == 0:
            continue
        y_w = y_overlap[rows]
        sub_val = filled[np.ix_(rows, cols)]
        sub_w = weights[np.ix_(rows, cols)]
        weighted_values = (y_w[:, None] * sub_val * sub_w).sum(axis=0)
        weighted_area = (y_w[:, None] * sub_w).sum(axis=0)
        numer = x_overlap @ weighted_values
        denom = x_overlap @ weighted_area
        fraction = denom / pixel_area
        good = fraction > threshold
        values[row, good] = numer[good] / denom[good]
        valid_mask[row, good] = 1
        coverage[row, good] = fraction[good]
    return values, valid_mask, coverage


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


class StreamingStats:
    """Exact running mean/variance plus a seeded reservoir for percentiles."""

    def __init__(self, sample_size: int, seed: int, percentiles: tuple[float, ...]):
        self.sample_size = int(sample_size)
        self.seed = int(seed)
        self.percentiles = tuple(float(p) for p in percentiles)
        self.rng = np.random.default_rng(self.seed)
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0
        self.minimum: Optional[float] = None
        self.maximum: Optional[float] = None
        self._sample = np.empty(self.sample_size, dtype=np.float64)
        self._sample_n = 0

    def add(self, values: np.ndarray) -> None:
        data = np.asarray(values, dtype=np.float64).ravel()
        data = data[np.isfinite(data)]
        count = int(data.size)
        if count == 0:
            return
        batch_min = float(data.min())
        batch_max = float(data.max())
        self.minimum = batch_min if self.minimum is None else min(self.minimum, batch_min)
        self.maximum = batch_max if self.maximum is None else max(self.maximum, batch_max)
        batch_mean = float(data.mean())
        batch_m2 = float(np.sum((data - batch_mean) ** 2))
        total = self.n + count
        if self.n == 0:
            self.mean = batch_mean
            self.m2 = batch_m2
        else:
            delta = batch_mean - self.mean
            self.mean = (self.n * self.mean + count * batch_mean) / total
            self.m2 += batch_m2 + delta * delta * self.n * count / total
        self.n = total
        self._update_reservoir(data)

    def _update_reservoir(self, data: np.ndarray) -> None:
        count = int(data.size)
        if self._sample_n < self.sample_size:
            take = min(count, self.sample_size - self._sample_n)
            chosen = data if take == count else data[self.rng.choice(count, size=take, replace=False)]
            self._sample[self._sample_n : self._sample_n + chosen.size] = chosen
            self._sample_n += int(chosen.size)
            return
        probability = min(self.sample_size / float(self.n), 1.0)
        n_replace = int(self.rng.binomial(count, probability))
        if n_replace:
            src = self.rng.choice(count, size=n_replace, replace=False)
            dst = self.rng.choice(self.sample_size, size=n_replace, replace=False)
            self._sample[dst] = data[src]

    def as_dict(self, *, invalid_count: int, total_pixels: int, units: str) -> dict[str, Any]:
        exact = self._sample_n == self.n
        percentiles: dict[str, float] = {}
        if self._sample_n:
            sample = self._sample[: self._sample_n]
            values = np.percentile(sample, list(self.percentiles))
            for p, value in zip(self.percentiles, values):
                key = f"p{int(p)}" if float(p).is_integer() else f"p{p}"
                percentiles[key] = float(value)
        std = math.sqrt(self.m2 / self.n) if self.n else None
        return {
            "units": units,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "mean": self.mean if self.n else None,
            "std": std,
            "percentiles": percentiles,
            "valid_count": self.n,
            "invalid_count": int(invalid_count),
            "total_pixels": int(total_pixels),
            "percentile_method": {
                "name": "batch reservoir sample",
                "sample_size_cap": self.sample_size,
                "sample_size_used": self._sample_n,
                "population_size": self.n,
                "seed": self.seed,
                "exact": exact,
                "note": (
                    "Percentiles use every valid pixel because the population fits "
                    "in the reservoir."
                    if exact
                    else (
                        "Percentiles are estimated from a seeded batch reservoir "
                        f"of {self._sample_n:,} pixels drawn from {self.n:,} valid pixels. "
                        "Mean, standard deviation, minimum, maximum, and histograms "
                        "are exact streaming results, not sample estimates."
                    )
                ),
            },
        }


def histogram_valid(
    path: Path,
    bins: int,
    vmin: float,
    vmax: float,
    *,
    require_mask: Optional[Path] = None,
    mask_value: int = 1,
) -> dict[str, Any]:
    if not math.isfinite(vmin) or not math.isfinite(vmax) or bins < 2:
        return {"bin_edges": [], "counts": []}
    if vmax <= vmin:
        edges = [vmin, vmin + 1e-6]
        counts = [0]
    else:
        edges_arr = np.linspace(vmin, vmax, bins + 1)
        counts_arr = np.zeros(bins, dtype=np.int64)
        mask_ds = rasterio.open(require_mask) if require_mask else None
        try:
            with rasterio.open(path) as ds:
                for _, window in ds.block_windows(1):
                    data = ds.read(1, window=window).astype(np.float64, copy=False)
                    keep = np.isfinite(data)
                    if mask_ds is not None:
                        keep &= mask_ds.read(1, window=window) == mask_value
                    finite = data[keep]
                    if finite.size:
                        counts_arr += np.histogram(finite, bins=edges_arr)[0]
        finally:
            if mask_ds is not None:
                mask_ds.close()
        edges = [float(v) for v in edges_arr]
        counts = [int(v) for v in counts_arr]
    return {"bin_edges": edges, "counts": counts, "exact": True}


# ---------------------------------------------------------------------------
# GeoTIFF I/O and source metadata
# ---------------------------------------------------------------------------


def file_sha256(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def source_identity(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "name": path.name,
        "bytes": int(stat.st_size),
        "sha256": file_sha256(path),
    }


def geotiff_profile(
    grid: GridSpec,
    dtype: str,
    nodata: Optional[float],
) -> dict[str, Any]:
    block = 256
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "width": grid.width,
        "height": grid.height,
        "count": 1,
        "dtype": dtype,
        "crs": grid.crs,
        "transform": grid.transform,
        "compress": "deflate",
        "bigtiff": "IF_SAFER",
        "tiled": True,
    }
    if grid.width >= 16 and grid.height >= 16:
        profile["blockxsize"] = min(block, grid.width)
        profile["blockysize"] = min(block, grid.height)
        profile["predictor"] = 3 if dtype.startswith("float") else 2
    else:
        profile["tiled"] = False
    if nodata is not None:
        profile["nodata"] = nodata
    return profile


def create_dataset(path: Path, grid: GridSpec, dtype: str, nodata: Optional[float], tags: dict[str, str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = geotiff_profile(grid, dtype, nodata)
    try:
        dataset = rasterio.open(path, "w", **profile)
    except Exception:
        profile.pop("predictor", None)
        if dtype.startswith("float"):
            profile.pop("nodata", None)
        dataset = rasterio.open(path, "w", **profile)
    dataset.update_tags(AREA_OR_POINT="Area", **tags)
    return dataset


def write_array(path: Path, array: np.ndarray, grid: GridSpec, nodata: Optional[float], tags: dict[str, str]) -> None:
    dtype = array.dtype.name
    with create_dataset(path, grid, dtype, nodata, tags) as dataset:
        dataset.write(array, 1)


def collect_dtm_nodata(dataset: Any, pds: dict[str, Any]) -> list[Optional[float]]:
    values: list[Optional[float]] = []
    if dataset.nodata is not None:
        values.append(float(dataset.nodata))
    missing = pds.get("MISSING_CONSTANT")
    decoded = decode_pds_missing_constant(missing) if missing else None
    if decoded is not None:
        values.append(float(decoded))
    unique: list[Optional[float]] = []
    for value in values:
        if value is None:
            continue
        if not any(abs(float(value) - float(other)) < 1e20 for other in unique):
            unique.append(value)
    return unique


def pds_scale_offset(pds: dict[str, Any], dataset: Any) -> tuple[float, float]:
    scale = 1.0
    offset = 0.0
    try:
        if dataset.scales:
            scale = float(dataset.scales[0])
        if dataset.offsets:
            offset = float(dataset.offsets[0])
    except Exception:
        pass
    if "SCALING_FACTOR" in pds:
        scale = float(pds["SCALING_FACTOR"])
    if "OFFSET" in pds:
        offset = float(pds["OFFSET"])
    return scale, offset


def _close_match(a: float, b: float, atol: float) -> bool:
    return abs(float(a) - float(b)) <= atol


def verify_against_pds_and_report(
    dtm_params: dict[str, Any],
    dtm_transform: Affine,
    dtm_shape: tuple[int, int],
    dtm_pds: dict[str, Any],
    ortho_params: dict[str, Any],
    ortho_transform: Affine,
    ortho_shape: tuple[int, int],
    ortho_pds: dict[str, Any],
    report_path: Path,
) -> dict[str, Any]:
    """Cross-check file CRS/transform against PDS keywords and the inspection report."""
    notes: list[str] = []
    radius_km = float(dtm_pds["A_AXIS_RADIUS"])
    if abs(radius_km * 1000.0 - dtm_params["radius_m"]) > 0.01:
        raise RuntimeError("DTM CRS radius does not match PDS A_AXIS_RADIUS")
    if abs(float(dtm_pds["CENTER_LATITUDE"]) - dtm_params["standard_parallel_deg"]) > 1e-6:
        raise RuntimeError("DTM standard parallel does not match PDS CENTER_LATITUDE")
    if abs(float(dtm_pds["CENTER_LONGITUDE"]) - dtm_params["central_meridian_deg"]) > 1e-6:
        raise RuntimeError("DTM central meridian does not match PDS CENTER_LONGITUDE")
    map_scale = float(dtm_pds["MAP_SCALE"])
    if abs(abs(dtm_transform.a) - map_scale) > 1e-9 or abs(abs(dtm_transform.e) - map_scale) > 1e-9:
        raise RuntimeError("DTM affine pixel size does not match PDS MAP_SCALE")
    if dtm_shape != (int(float(dtm_pds["LINE_SAMPLES"])), int(float(dtm_pds["LINES"]))):
        raise RuntimeError("DTM dimensions do not match PDS LINE_SAMPLES / LINES")

    ortho_scale = float(ortho_pds["MAP_SCALE"])
    if abs(abs(ortho_transform.a) - ortho_scale) > 1e-9 or abs(abs(ortho_transform.e) - ortho_scale) > 1e-9:
        raise RuntimeError("ORTHO PDS affine pixel size does not match PDS MAP_SCALE")
    if ortho_shape != (int(float(ortho_pds["LINE_SAMPLES"])), int(float(ortho_pds["LINES"]))):
        raise RuntimeError("ORTHO dimensions do not match the detached PDS label")
    if abs(float(ortho_pds["A_AXIS_RADIUS"]) * 1000.0 - ortho_params["radius_m"]) > 0.01:
        raise RuntimeError("ORTHO PDS CRS radius does not match A_AXIS_RADIUS")

    report_status = "not_found"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        dtm_report = report["dtm"]
        ortho_report = report["ortho"]
        if [dtm_shape[0], dtm_shape[1]] != [dtm_report["width"], dtm_report["height"]]:
            raise RuntimeError("DTM shape disagrees with outputs/reports/data_inspection.json")
        for got, expected in zip(affine_list(dtm_transform), dtm_report["affine_transform"]):
            if not _close_match(got, expected, 1e-4):
                raise RuntimeError(
                    f"DTM affine {got} disagrees with the inspection report value {expected}"
                )
        for got, expected in zip(affine_list(ortho_transform), ortho_report["affine_transform"]):
            if not _close_match(got, expected, 1e-4):
                raise RuntimeError(
                    "ORTHO PDS affine disagrees with the inspection report. "
                    "The report was built from the PDS label and is the reference."
                )
        report_nodata = float(dtm_report["nodata"])
        decoded = decode_pds_missing_constant(dtm_pds.get("MISSING_CONSTANT"))
        if decoded is None or np.float32(decoded) != np.float32(report_nodata):
            raise RuntimeError("DTM MISSING_CONSTANT does not match the inspection report")
        phase = report.get("comparison", {}).get("grid_phase", {})
        measured = measure_grid_phase(dtm_transform, ortho_transform)
        if phase:
            if abs(measured["origin_delta_x_m"] - float(phase["origin_delta_x_m"])) > 1e-4:
                raise RuntimeError("Measured ORTHO X origin offset disagrees with the inspection report")
            if abs(measured["origin_delta_y_m"] - float(phase["origin_delta_y_m"])) > 1e-4:
                raise RuntimeError("Measured ORTHO Y origin offset disagrees with the inspection report")
        report_status = "matched"
        notes.append(
            "CRS, affine, shape, NoData, and ORTHO origin offset match "
            "outputs/reports/data_inspection.json."
        )
    else:
        notes.append(f"Inspection report not found at {report_path}; file and PDS checks still ran.")
    return {"inspection_report": report_status, "notes": notes}


def software_versions() -> dict[str, str]:
    import pyproj

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "rasterio": rasterio.__version__,
        "gdal": rasterio.__gdal_version__,
        "pyproj": pyproj.__version__,
        "proj": pyproj.proj_version_str,
    }


def log_resource_estimate(grid: GridSpec, cfg: TerrainConfig, mode: str, full: GridSpec) -> dict[str, Any]:
    pixels = grid.width * grid.height
    f32 = pixels * 4
    u8 = pixels
    feature_float = 5  # elevation, ortho, slope, roughness, hillshade
    feature_mask = 3
    cost_float = 3
    cost_mask = 1
    n_float = feature_float + (cost_float if mode in {"costs", "all"} else 0)
    n_mask = feature_mask + (cost_mask if mode in {"costs", "all"} else 0)
    if mode == "costs":
        n_float = cost_float
        n_mask = cost_mask
    uncompressed = n_float * f32 + n_mask * u8
    halo = max(cfg.roughness_radius, 1)
    tile = cfg.tile_size + 2 * halo
    # A handful of float64 working arrays plus the ORTHO source window.
    tile_bytes = tile * tile * 8 * 8
    ortho_side = int(math.ceil(cfg.tile_size * 4 + 8))
    ortho_bytes = ortho_side * ortho_side
    estimate = {
        "output_pixels": pixels,
        "full_dtm_pixels": full.width * full.height,
        "uncompressed_output_bytes": uncompressed,
        "uncompressed_output_mib": uncompressed / (1024 ** 2),
        "one_float32_raster_mib": f32 / (1024 ** 2),
        "estimated_peak_tile_ram_mib": (tile_bytes + ortho_bytes) / (1024 ** 2),
        "ortho_source_window_mib": ortho_bytes / (1024 ** 2),
        "note": (
            "The full ORTHO (about 1.13e9 pixels, >1 GB uncompressed) is not loaded. "
            "Each destination tile reads only the source window that intersects it, "
            "at native resolution, and writes the result before the next tile."
        ),
    }
    logger.info(
        "Grid %dx%d (%.2f MiB per float32). Uncompressed outputs ~%.0f MiB. "
        "Peak tile RAM ~%.0f MiB. ORTHO source window ~%.1f MiB.",
        grid.width,
        grid.height,
        estimate["one_float32_raster_mib"],
        estimate["uncompressed_output_mib"],
        estimate["estimated_peak_tile_ram_mib"],
        estimate["ortho_source_window_mib"],
    )
    return estimate


# ---------------------------------------------------------------------------
# Processing
# ---------------------------------------------------------------------------


def _read_dtm_block(
    dataset: Any,
    pds: dict[str, Any],
    nodata_values: list[Optional[float]],
    scale: float,
    offset: float,
    row0: int,
    col0: int,
    row1: int,
    col1: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    window = Window(col0, row0, col1 - col0, row1 - row0)
    raw = dataset.read(1, window=window)
    mask_band = dataset.read_masks(1, window=window)
    return elevations_from_raw(
        raw,
        nodata_values,
        scale,
        offset,
        mask_band=mask_band,
        treat_zero_as_nodata=False,
    )


def run_physical_features(
    cfg: TerrainConfig,
    grid: GridSpec,
    full: GridSpec,
    dtm_ds: Any,
    ortho_pixel_ds: Any,
    pds_transform: Affine,
    pds_crs: Any,
    dtm_pds: dict[str, Any],
    ortho_pds: dict[str, Any],
    processed_dir: Path,
) -> dict[str, Any]:
    processed_dir.mkdir(parents=True, exist_ok=True)
    nodata_values = collect_dtm_nodata(dtm_ds, dtm_pds)
    scale, offset = pds_scale_offset(dtm_pds, dtm_ds)
    radius = cfg.roughness_radius
    halo = max(radius, 1)
    logger.info(
        "Elevation scale=%s offset=%s. NoData sentinels=%s. Roughness window=%d (halo=%d).",
        scale,
        offset,
        nodata_values,
        cfg.roughness_window,
        halo,
    )
    mask_flags = [str(flag) for flag in dtm_ds.mask_flag_enums[0]]
    logger.info("DTM mask flags: %s", mask_flags)

    writers = {
        "elevation": create_dataset(
            processed_dir / "elevation.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {"units": "m", "long_name": "Elevation above the Mars areoid"},
        ),
        "valid_mask": create_dataset(
            processed_dir / "valid_mask.tif",
            grid,
            "uint8",
            None,
            {"long_name": "1 = valid elevation, 0 = missing or invalid"},
        ),
        "slope": create_dataset(
            processed_dir / "slope.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {"units": "degree", "long_name": "Central-difference slope"},
        ),
        "roughness": create_dataset(
            processed_dir / "roughness.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {"units": "m", "long_name": "Plane-fit residual RMS roughness"},
        ),
        "feature_valid_mask": create_dataset(
            processed_dir / "feature_valid_mask.tif",
            grid,
            "uint8",
            None,
            {"long_name": "1 = elevation, slope, and roughness all valid"},
        ),
        "hillshade": create_dataset(
            processed_dir / "hillshade.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {
                "long_name": "Hillshade",
                "azimuth_deg": str(cfg.hillshade_azimuth_deg),
                "altitude_deg": str(cfg.hillshade_altitude_deg),
            },
        ),
    }
    totals = {
        "sentinel_valid": 0,
        "valid": 0,
        "mask_additional_invalid": 0,
        "mask_ignored_all_zero": 0,
        "non_finite_after_scale": 0,
        "negative_variance_clamped": 0,
        "negative_variance_rejected": 0,
        "feature_valid": 0,
    }
    tiles = list(iter_core_tiles(grid.height, grid.width, cfg.tile_size))
    try:
        for index, (row0, col0, core_h, core_w) in enumerate(tiles, start=1):
            full_row = grid.row_off + row0
            full_col = grid.col_off + col0
            r0 = max(0, full_row - halo)
            c0 = max(0, full_col - halo)
            r1 = min(full.height, full_row + core_h + halo)
            c1 = min(full.width, full_col + core_w + halo)
            elevation, valid, info = _read_dtm_block(
                dtm_ds, dtm_pds, nodata_values, scale, offset, r0, c0, r1, c1
            )
            slope, rough, shade, rough_info = slope_and_roughness(
                elevation,
                valid,
                full.dx,
                full.dy,
                radius,
                cfg.roughness_tolerance_m2,
                cfg.hillshade_azimuth_deg,
                cfg.hillshade_altitude_deg,
            )
            i0 = full_row - r0
            j0 = full_col - c0
            core = (slice(i0, i0 + core_h), slice(j0, j0 + core_w))
            elev_core = elevation[core].astype(np.float32)
            valid_core = valid[core]
            slope_core = slope[core].astype(np.float32)
            rough_core = rough[core].astype(np.float32)
            shade_core = shade[core].astype(np.float32)
            feature_core = (
                valid_core
                & np.isfinite(slope_core)
                & np.isfinite(rough_core)
            ).astype(np.uint8)
            window = Window(col0, row0, core_w, core_h)
            writers["elevation"].write(elev_core, 1, window=window)
            writers["valid_mask"].write(valid_core.astype(np.uint8), 1, window=window)
            writers["slope"].write(slope_core, 1, window=window)
            writers["roughness"].write(rough_core, 1, window=window)
            writers["feature_valid_mask"].write(feature_core, 1, window=window)
            writers["hillshade"].write(shade_core, 1, window=window)
            # Counts use the core only, so halo pixels are not double-counted.
            # Scale the info counts, which cover the padded read, back to the core.
            core_info_valid = int(valid_core.sum())
            # Recompute sentinel-only count on the core by comparing masks.
            totals["valid"] += core_info_valid
            totals["feature_valid"] += int(feature_core.sum())
            totals["negative_variance_clamped"] += rough_info["negative_variance_clamped"]
            totals["negative_variance_rejected"] += rough_info["negative_variance_rejected"]
            # Sentinel and mask diagnostics are for the padded read. Attribute
            # the core by a direct count so the full-grid total is exact.
            raw_window = Window(full_col, full_row, core_w, core_h)
            raw_core = dtm_ds.read(1, window=raw_window)
            mask_core = dtm_ds.read_masks(1, window=raw_window)
            _, _, core_diag = elevations_from_raw(
                raw_core, nodata_values, scale, offset, mask_band=mask_core
            )
            merge_counts(totals, {k: core_diag[k] for k in (
                "sentinel_valid",
                "mask_additional_invalid",
                "mask_ignored_all_zero",
                "non_finite_after_scale",
            )})
            if core_diag["valid"] != core_info_valid:
                raise RuntimeError("Core elevation count disagrees with the halo-aware write")
            logger.info(
                "Features tile %d/%d rows %d-%d cols %d-%d valid %d",
                index,
                len(tiles),
                full_row,
                full_row + core_h,
                full_col,
                full_col + core_w,
                core_info_valid,
            )
    finally:
        for dataset in writers.values():
            dataset.close()

    if totals["negative_variance_rejected"]:
        logger.warning(
            "Rejected %d roughness pixels with residual variance below -%g m^2",
            totals["negative_variance_rejected"],
            cfg.roughness_tolerance_m2,
        )
    ortho_stats = align_ortho(
        cfg,
        grid,
        full,
        ortho_pixel_ds,
        pds_transform,
        pds_crs,
        ortho_pds,
        processed_dir,
    )
    totals["ortho"] = ortho_stats
    return totals


def align_ortho(
    cfg: TerrainConfig,
    grid: GridSpec,
    full: GridSpec,
    ortho_ds: Any,
    pds_transform: Affine,
    pds_crs: Any,
    ortho_pds: dict[str, Any],
    processed_dir: Path,
) -> dict[str, Any]:
    treat_zero = str(ortho_pds.get("CORE_NULL", "")).strip() == "0"
    nodata_values: list[Optional[float]] = []
    if ortho_ds.nodata is not None:
        nodata_values.append(float(ortho_ds.nodata))
    core_null = ortho_pds.get("CORE_NULL")
    if core_null is not None:
        nodata_values.append(float(core_null))
    value_ds = create_dataset(
        processed_dir / "ortho_aligned.tif",
        grid,
        "float32",
        FLOAT_NODATA,
        {
            "long_name": "ORTHO DN area-averaged onto the DTM grid",
            "units": "DN",
            "resampling": "exact axis-aligned area average",
            "overview_policy": "source arrays are native-resolution windows; overviews are not used",
        },
    )
    mask_ds = create_dataset(
        processed_dir / "ortho_valid_mask.tif",
        grid,
        "uint8",
        None,
        {"long_name": "1 = aligned ORTHO has sufficient valid source coverage"},
    )
    valid_count = 0
    coverage_sum = 0.0
    try:
        tiles = list(iter_core_tiles(grid.height, grid.width, cfg.tile_size))
        for index, (row0, col0, core_h, core_w) in enumerate(tiles, start=1):
            dst_window = Window(grid.col_off + col0, grid.row_off + row0, core_w, core_h)
            dst_transform = rasterio.windows.transform(dst_window, full.transform)
            left, bottom, right, top = rasterio.windows.bounds(dst_window, full.transform)
            pad = abs(pds_transform.a) * 2.0
            src_window = rasterio.windows.from_bounds(
                left - pad, bottom - pad, right + pad, top + pad, transform=pds_transform
            )
            src_window = src_window.round_offsets(op="floor").round_lengths(op="ceil")
            src_window = src_window.intersection(Window(0, 0, ortho_ds.width, ortho_ds.height))
            out_window = Window(col0, row0, core_w, core_h)
            if src_window.width <= 0 or src_window.height <= 0:
                empty = np.full((core_h, core_w), np.nan, dtype=np.float32)
                value_ds.write(empty, 1, window=out_window)
                mask_ds.write(np.zeros((core_h, core_w), dtype=np.uint8), 1, window=out_window)
                continue
            src_window = Window(
                int(src_window.col_off),
                int(src_window.row_off),
                int(src_window.width),
                int(src_window.height),
            )
            # Native-resolution read: out_shape is omitted, so an overview is not selected.
            source = ortho_ds.read(1, window=src_window)
            if source.shape != (src_window.height, src_window.width):
                raise RuntimeError(
                    "ORTHO read shape does not match the requested full-resolution window. "
                    "Refusing to continue because an overview may have been substituted."
                )
            source_valid = _finite_valid_mask(
                source, nodata_values, treat_zero_as_nodata=treat_zero
            )
            src_transform = rasterio.windows.transform(src_window, pds_transform)
            values, valid_mask, coverage = area_average_onto_grid(
                source.astype(np.float64),
                source_valid,
                src_transform,
                pds_crs,
                (core_h, core_w),
                dst_transform,
                full.crs,
                cfg.ortho_min_valid_fraction,
            )
            value_ds.write(values.astype(np.float32), 1, window=out_window)
            mask_ds.write(valid_mask, 1, window=out_window)
            valid_count += int(valid_mask.sum())
            coverage_sum += float(coverage.sum())
            logger.info(
                "ORTHO tile %d/%d source %dx%d -> dest %dx%d valid %d",
                index,
                len(tiles),
                src_window.width,
                src_window.height,
                core_w,
                core_h,
                int(valid_mask.sum()),
            )
    finally:
        value_ds.close()
        mask_ds.close()
    return {
        "ortho_valid_pixels": valid_count,
        "mean_coverage_on_valid": (coverage_sum / valid_count) if valid_count else None,
        "resampling": (
            "Exact intersection-area mean of valid native-resolution source pixels. "
            "GDAL Resampling.average is not used because it leaks block averages "
            "into the adjacent destination pixel when edges coincide."
        ),
        "source_overview_used": False,
        "min_valid_fraction": cfg.ortho_min_valid_fraction,
        "source_nodata": nodata_values,
        "treat_zero_as_nodata": treat_zero,
    }


def summarize_overlap(processed_dir: Path, grid: GridSpec) -> dict[str, Any]:
    overlap = elev_only = ortho_only = neither = 0
    with rasterio.open(processed_dir / "valid_mask.tif") as elev_ds, rasterio.open(
        processed_dir / "ortho_valid_mask.tif"
    ) as ortho_ds:
        for _, window in elev_ds.block_windows(1):
            elev = elev_ds.read(1, window=window) == 1
            ortho = ortho_ds.read(1, window=window) == 1
            overlap += int(np.count_nonzero(elev & ortho))
            elev_only += int(np.count_nonzero(elev & ~ortho))
            ortho_only += int(np.count_nonzero(~elev & ortho))
            neither += int(np.count_nonzero(~elev & ~ortho))
    pixels = grid.width * grid.height
    return {
        "raster_pixels": pixels,
        "valid_elevation_and_ortho": overlap,
        "valid_elevation_only": elev_only,
        "valid_ortho_only": ortho_only,
        "neither_valid": neither,
        "fraction_of_raster_with_both": overlap / pixels if pixels else None,
        "fraction_of_valid_elevation_with_ortho": (
            overlap / (overlap + elev_only) if (overlap + elev_only) else None
        ),
    }


def raster_value_stats(
    path: Path,
    cfg: TerrainConfig,
    units: str,
    *,
    require_mask: Optional[Path] = None,
    mask_value: int = 1,
    population_note: Optional[str] = None,
) -> dict[str, Any]:
    stats = StreamingStats(cfg.sample_size, cfg.sample_seed, cfg.percentiles)
    invalid = 0
    total = 0
    mask_ds = rasterio.open(require_mask) if require_mask else None
    try:
        with rasterio.open(path) as ds:
            for _, window in ds.block_windows(1):
                data = ds.read(1, window=window).astype(np.float64, copy=False)
                finite = np.isfinite(data)
                if mask_ds is not None:
                    finite &= mask_ds.read(1, window=window) == mask_value
                stats.add(data[finite])
                invalid += int(np.count_nonzero(~finite))
                total += int(data.size)
    finally:
        if mask_ds is not None:
            mask_ds.close()
    result = stats.as_dict(invalid_count=invalid, total_pixels=total, units=units)
    if population_note:
        result["population_note"] = population_note
    if stats.n and stats.minimum is not None and stats.maximum is not None:
        result["histogram"] = histogram_valid(
            path,
            cfg.histogram_bins,
            stats.minimum,
            stats.maximum,
            require_mask=require_mask,
            mask_value=mask_value,
        )
    else:
        result["histogram"] = {"bin_edges": [], "counts": [], "exact": True}
    return result


def run_cost_maps(cfg: TerrainConfig, grid: GridSpec, processed_dir: Path) -> dict[str, Any]:
    counts = {
        "missing_elevation": 0,
        "invalid_derived_features": 0,
        "excessive_slope": 0,
        "excessive_roughness": 0,
        "excessive_slope_and_roughness": 0,
        "combined_geometric": 0,
        "blocked_total": 0,
        "free_total": 0,
        "raster_pixels": 0,
        "valid_elevation_pixels": 0,
        "feature_valid_pixels": 0,
    }
    risk_min = None
    risk_max = None
    writers = {
        "risk": create_dataset(
            processed_dir / "risk.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {"long_name": "Heuristic geometric risk in [0, 1]", "units": "1"},
        ),
        "obstacle_mask": create_dataset(
            processed_dir / "obstacle_mask.tif",
            grid,
            "uint8",
            None,
            {"long_name": "1 = blocked, 0 = free; both codes are data, not NoData"},
        ),
        "traversability": create_dataset(
            processed_dir / "traversability.tif",
            grid,
            "float32",
            None,
            {"long_name": "1 - risk on free cells; 0 on blocked cells", "units": "1"},
        ),
        "base_cost": create_dataset(
            processed_dir / "base_cost.tif",
            grid,
            "float32",
            FLOAT_NODATA,
            {
                "long_name": "1 + alpha * risk on free cells; NaN on blocked cells",
                "units": "1",
                "alpha": str(cfg.alpha),
            },
        ),
    }
    try:
        with rasterio.open(processed_dir / "slope.tif") as slope_ds, rasterio.open(
            processed_dir / "roughness.tif"
        ) as rough_ds, rasterio.open(processed_dir / "valid_mask.tif") as valid_ds, rasterio.open(
            processed_dir / "feature_valid_mask.tif"
        ) as feature_ds:
            tiles = list(iter_core_tiles(grid.height, grid.width, cfg.tile_size))
            for index, (row0, col0, core_h, core_w) in enumerate(tiles, start=1):
                window = Window(col0, row0, core_w, core_h)
                slope = slope_ds.read(1, window=window).astype(np.float64)
                rough = rough_ds.read(1, window=window).astype(np.float64)
                elev_valid = valid_ds.read(1, window=window) == 1
                feature_valid = feature_ds.read(1, window=window) == 1
                risk = compute_risk(
                    slope,
                    rough,
                    cfg.slope_reference_deg,
                    cfg.roughness_reference_m,
                    cfg.slope_weight,
                    cfg.roughness_weight,
                )
                blocked, part = compute_obstacle(
                    elev_valid,
                    feature_valid,
                    slope,
                    rough,
                    cfg.maximum_slope_deg,
                    cfg.maximum_roughness_m,
                )
                traversability = compute_traversability(risk, blocked)
                base_cost = compute_base_cost(risk, blocked, cfg.alpha)
                finite_risk = risk[np.isfinite(risk)]
                if finite_risk.size:
                    lo = float(finite_risk.min())
                    hi = float(finite_risk.max())
                    if lo < -1e-5 or hi > 1.0 + 1e-5:
                        raise RuntimeError(f"Risk left [0, 1]: min={lo}, max={hi}")
                    risk_min = lo if risk_min is None else min(risk_min, lo)
                    risk_max = hi if risk_max is None else max(risk_max, hi)
                writers["risk"].write(risk.astype(np.float32), 1, window=window)
                writers["obstacle_mask"].write(blocked, 1, window=window)
                writers["traversability"].write(traversability.astype(np.float32), 1, window=window)
                writers["base_cost"].write(base_cost.astype(np.float32), 1, window=window)
                merge_counts(counts, part)
                logger.info("Cost tile %d/%d blocked %d", index, len(tiles), part["blocked_total"])
    finally:
        for dataset in writers.values():
            dataset.close()
    expected = (
        counts["missing_elevation"]
        + counts["invalid_derived_features"]
        + counts["combined_geometric"]
        + counts["free_total"]
    )
    if expected != counts["raster_pixels"]:
        raise RuntimeError(
            "Obstacle categories do not partition the raster "
            f"({expected} != {counts['raster_pixels']})"
        )
    return {
        "counts": counts,
        "percentages": obstacle_percentages(counts),
        "risk_minimum": risk_min,
        "risk_maximum": risk_max,
        "interpretation": (
            "Risk, traversability, and base cost are heuristic planning proxies. "
            "They are not calibrated probabilities of rover failure or of a "
            "successful traverse. Base cost is a per-unit-distance multiplier; "
            "a later A* stage must multiply by step length and must treat "
            "obstacle_mask == 1 as forbidden. Preference-specific costs and "
            "footprint inflation are not part of this map."
        ),
    }


def _grid_matches_dataset(dataset: Any, grid: GridSpec) -> bool:
    if dataset.width != grid.width or dataset.height != grid.height:
        return False
    got = affine_list(dataset.transform)
    expected = affine_list(grid.transform)
    if any(abs(a - b) > 1e-4 for a, b in zip(got, expected)):
        return False
    if dataset.crs is None or dataset.crs.to_wkt() != grid.crs_wkt:
        # WKT serialization can differ slightly; compare projection parameters.
        if extract_projection_parameters(dataset.crs)["radius_m"] != extract_projection_parameters(grid.crs)["radius_m"]:
            return False
        got_params = extract_projection_parameters(dataset.crs)
        exp_params = extract_projection_parameters(grid.crs)
        for key in ("radius_m", "standard_parallel_deg", "central_meridian_deg"):
            if abs(float(got_params[key]) - float(exp_params[key])) > 1e-4:
                return False
    if abs(dataset.transform.a - grid.transform.a) > 1e-6:
        return False
    if abs(dataset.transform.e - grid.transform.e) > 1e-6:
        return False
    return True


def verify_existing_features(
    cfg: TerrainConfig,
    grid: GridSpec,
    processed_dir: Path,
    identities: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    meta_path = processed_dir / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"No feature metadata at {meta_path}. Run --mode features before --mode costs."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta.get("stages", {}).get("features"):
        raise RuntimeError("metadata.json does not record a completed features stage")
    for name, identity in identities.items():
        previous = meta.get("sources", {}).get(name, {})
        if previous.get("sha256") != identity["sha256"] or previous.get("bytes") != identity["bytes"]:
            raise RuntimeError(
                f"Source {name} changed since the feature maps were written. "
                "Regenerate features before costs."
            )
    previous_sig = meta.get("feature_signature")
    if previous_sig != cfg.feature_signature():
        raise RuntimeError(
            "Feature configuration does not match the existing maps "
            f"({previous_sig} vs {cfg.feature_signature()}). Regenerate features."
        )
    missing = [name for name in FEATURE_FILES if not (processed_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Feature rasters missing: {', '.join(missing)}")
    for name in FEATURE_FILES:
        with rasterio.open(processed_dir / name) as dataset:
            if not _grid_matches_dataset(dataset, grid):
                raise RuntimeError(f"{name} is not aligned to the requested DTM grid")
    return meta


def assert_outputs_aligned(processed_dir: Path, grid: GridSpec, names: Iterable[str]) -> None:
    for name in names:
        path = processed_dir / name
        with rasterio.open(path) as dataset:
            if not _grid_matches_dataset(dataset, grid):
                raise RuntimeError(f"{name} CRS, transform, shape, or resolution does not match the DTM grid")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _import_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def read_display_array(path: Path, max_dim: int) -> tuple[np.ndarray, dict[str, float], bool]:
    """Read a map for display. Integer masks stay integer. Float NoData becomes NaN."""
    with rasterio.open(path) as ds:
        scale = max(ds.width / max_dim, ds.height / max_dim, 1.0)
        if scale <= 1.0:
            data = ds.read(1)
            transform = ds.transform
            downsampled = False
        else:
            out_h = max(1, int(round(ds.height / scale)))
            out_w = max(1, int(round(ds.width / scale)))
            resampling = Resampling.nearest if np.issubdtype(np.dtype(ds.dtypes[0]), np.integer) else Resampling.average
            data = ds.read(1, out_shape=(out_h, out_w), resampling=resampling)
            transform = ds.transform * Affine.scale(ds.width / out_w, ds.height / out_h)
            downsampled = True
        left, bottom, right, top = array_bounds(data.shape[0], data.shape[1], transform)
        bounds = {"left": float(left), "bottom": float(bottom), "right": float(right), "top": float(top)}
        if np.issubdtype(data.dtype, np.integer):
            return data, bounds, downsampled
        arr = data.astype(np.float64)
        nodata = ds.nodata
        if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
            arr[data == nodata] = np.nan
        arr[~np.isfinite(arr)] = np.nan
        return arr, bounds, downsampled


def _style_axes(ax, bounds: dict[str, float], title: str) -> None:
    ax.set_xlim(bounds["left"], bounds["right"])
    ax.set_ylim(bounds["bottom"], bounds["top"])
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_title(title)


def save_continuous_map(
    path: Path,
    data: np.ndarray,
    bounds: dict[str, float],
    title: str,
    cbar_label: str,
    cmap: str,
    *,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    downsampled: bool = False,
) -> None:
    plt = _import_pyplot()
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(8.4, 7.4), constrained_layout=True)
    ax.set_facecolor("#d9d9d9")
    cmap_obj = plt.get_cmap(cmap).copy()
    cmap_obj.set_bad("#d9d9d9")
    finite = np.isfinite(data)
    if vmin is None:
        vmin = float(np.nanmin(data)) if finite.any() else 0.0
    if vmax is None:
        vmax = float(np.nanmax(data)) if finite.any() else 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0
    extent = [bounds["left"], bounds["right"], bounds["bottom"], bounds["top"]]
    image = ax.imshow(
        np.ma.masked_invalid(data),
        extent=extent,
        origin="upper",
        cmap=cmap_obj,
        norm=Normalize(vmin=vmin, vmax=vmax),
        interpolation="nearest",
    )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label(cbar_label)
    suffix = " (downsampled preview)" if downsampled else ""
    _style_axes(ax, bounds, title + suffix)
    ax.legend(
        handles=[Patch(facecolor="#d9d9d9", edgecolor="#666666", label="Missing / invalid")],
        loc="lower right",
        framealpha=0.92,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def render_figures(
    cfg: TerrainConfig,
    processed_dir: Path,
    figure_dir: Path,
) -> list[str]:
    """Preview maps used by the planner: elevation, slope, roughness, risk, base cost."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    def load(name: str) -> Optional[tuple[np.ndarray, dict[str, float], bool]]:
        path = processed_dir / name
        if not path.is_file():
            return None
        return read_display_array(path, cfg.preview_max_dim)

    catalog = [
        ("elevation.tif", "elevation_map.png", "Elevation", "Elevation (m, Mars areoid)", "terrain", None, None),
        ("slope.tif", "slope_map.png", "Slope", "Slope (degrees)", "magma", 0.0, None),
        ("roughness.tif", "roughness_map.png", "Plane-fit roughness", "Roughness (m)", "inferno", 0.0, None),
        ("risk.tif", "risk_map.png", "Geometric risk", "Risk (0 to 1)", "YlOrRd", 0.0, 1.0),
        ("base_cost.tif", "base_cost_map.png", "Base cost multiplier", "Base cost (1 + alpha x risk)", "viridis", 1.0, None),
    ]
    for filename, out_name, title, label, cmap, vmin, vmax in catalog:
        loaded = load(filename)
        if loaded is None:
            continue
        data, bounds, downsampled = loaded
        upper = vmax
        if filename == "base_cost.tif" and upper is None:
            upper = 1.0 + cfg.alpha
        save_continuous_map(
            figure_dir / out_name,
            data,
            bounds,
            title,
            label,
            cmap,
            vmin=vmin,
            vmax=upper,
            downsampled=downsampled,
        )
        written.append(out_name)
    return written


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class JsonEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, (np.floating,)):
            if not np.isfinite(o):
                return None
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, cls=JsonEncoder, allow_nan=False), encoding="utf-8")


def format_text_report(meta: dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        "HiRISE TERRAIN PREPROCESSING REPORT",
        meta.get("grid", {}).get("role", ""),
        "=" * 78,
        "",
        "CRS decision",
        meta.get("crs_decision", {}).get("reason", ""),
        "",
    ]
    phase = meta.get("grid_phase", {})
    if phase:
        lines.append(
            "ORTHO origin minus DTM origin: "
            f"dX={phase.get('origin_delta_x_m')} m, dY={phase.get('origin_delta_y_m')} m "
            f"(scale x/y = {phase.get('resolution_scale_x')}, {phase.get('resolution_scale_y')})"
        )
    distortion = meta.get("projection_distortion", {})
    if distortion.get("note"):
        lines.extend(["", "Projection distance approximation", distortion["note"]])
    lines.extend(["", "Elevation validity"])
    elev = meta.get("elevation_checks", {})
    for key, value in elev.items():
        lines.append(f"  {key}: {value}")
    lines.extend(["", "Physical statistics (valid pixels)"])
    for name, block in meta.get("statistics", {}).items():
        if not isinstance(block, dict) or "mean" not in block:
            continue
        lines.append(
            f"  {name}: min={block.get('minimum')} max={block.get('maximum')} "
            f"mean={block.get('mean')} std={block.get('std')} "
            f"valid={block.get('valid_count')} invalid={block.get('invalid_count')}"
        )
        lines.append(f"    percentiles: {block.get('percentiles')}")
        method = block.get("percentile_method", {})
        if method:
            lines.append(f"    percentile note: {method.get('note')}")
        if block.get("population_note"):
            lines.append(f"    population: {block['population_note']}")
    if meta.get("overlap"):
        lines.extend(["", "ORTHO / DTM valid overlap", json.dumps(meta["overlap"], cls=JsonEncoder)])
    if meta.get("obstacles"):
        lines.extend(["", "Obstacle counts", json.dumps(meta["obstacles"].get("counts"), indent=2)])
        percentages = meta["obstacles"].get("percentages") or {}
        if percentages:
            lines.append("")
            lines.append("Obstacle percentages")
            for scope in ("percent_of_raster", "percent_of_valid_elevation", "percent_of_feature_valid"):
                block = percentages.get(scope) or {}
                lines.append(f"  {scope}:")
                for key, value in block.items():
                    if value is None:
                        lines.append(f"    {key}: n/a")
                    else:
                        lines.append(f"    {key}: {value:.6f}%")
        lines.append(meta["obstacles"].get("interpretation", ""))
    lines.extend(["", "Nodata conventions"])
    for key, value in meta.get("nodata_conventions", {}).items():
        lines.append(f"  {key}: {value}")
    lines.append("")
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Pipeline entry
# ---------------------------------------------------------------------------


def build_metadata(
    cfg: TerrainConfig,
    grid: GridSpec,
    full: GridSpec,
    identities: dict[str, Any],
    crs_decision: dict[str, Any],
    phase: dict[str, Any],
    distortion: dict[str, Any],
    elevation_checks: dict[str, Any],
    statistics: dict[str, Any],
    overlap: Optional[dict[str, Any]],
    obstacles: Optional[dict[str, Any]],
    resources: dict[str, Any],
    stages: dict[str, bool],
    verification: dict[str, Any],
) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "software": software_versions(),
        "stages": stages,
        "grid": {
            "role": "full_dtm",
            "width": grid.width,
            "height": grid.height,
            "col_off": grid.col_off,
            "row_off": grid.row_off,
            "transform": affine_list(grid.transform),
            "bounds": grid.bounds,
            "pixel_size_x_m": grid.dx,
            "pixel_size_y_m": grid.dy,
            "pixel_size_y_signed": float(grid.transform.e),
            "crs_wkt": grid.crs_wkt,
            "full_dtm_width": full.width,
            "full_dtm_height": full.height,
        },
        "sources": identities,
        "crs_decision": crs_decision,
        "grid_phase": phase,
        "projection_distortion": distortion,
        "verification": verification,
        "elevation_checks": elevation_checks,
        "feature_signature": cfg.feature_signature(),
        "cost_signature": cfg.cost_signature(),
        "algorithms": {
            "elevation": (
                "PDS SCALING_FACTOR and OFFSET are applied only to pixels that are "
                "finite, not equal to MISSING_CONSTANT, and not removed by the raster mask. "
                "Invalid cells are NaN. Negative elevations are kept."
            ),
            "slope": (
                "Central finite difference using the positive projected grid spacing. "
                "slope_deg = degrees(arctan(hypot(dz/dx, dz/dy))). No smoothing. "
                "A slope cell is valid only when its center and four edge neighbors are valid."
            ),
            "roughness": (
                f"RMS residual of a least-squares plane z = a*x + b*y + c over a full "
                f"{cfg.roughness_window}x{cfg.roughness_window} window, evaluated from local "
                "moments (the centered window normal matrix is diagonal). Float64 with "
                "an elevation offset removed. This is not the raw elevation standard deviation."
            ),
            "ortho": (
                "Exact axis-aligned area average onto the DTM grid. Source windows "
                "are read with Rasterio at native JP2 resolution, so JPEG2000 "
                "overviews are not used. The source CRS and affine are the PDS "
                "label values; the destination CRS, affine, width, and height are "
                "the DTM. Invalid source pixels are excluded from both the sum and "
                "the weight. GDAL Resampling.average is not used: on a coincident "
                "4:1 grid it copies each block average into the neighboring "
                "destination pixel (checked with GDAL 3.12)."
            ),
            "risk": "slope_weight * clip(slope/ref, 0, 1) + roughness_weight * clip(roughness/ref, 0, 1)",
            "obstacle": (
                "Blocked if elevation is invalid, derived features are invalid, "
                "slope >= maximum_slope_deg, or roughness >= maximum_roughness_m."
            ),
            "traversability": "1 - risk on free cells; 0 on blocked cells",
            "base_cost": "1 + alpha * risk on free cells; NaN on blocked cells",
            "hillshade": (
                "Standard cosine hillshade. The northward derivative accounts for "
                "row 0 being the northern edge of a north-up projected raster."
            ),
        },
        "nodata_conventions": {
            "elevation_slope_roughness_ortho_risk_hillshade": (
                "float32 NaN, GeoTIFF NoData tag NaN when the driver accepts it. "
                "NaN means the quantity is undefined."
            ),
            "valid_mask": "uint8, 1 = valid elevation, 0 = missing or invalid. No NoData tag.",
            "feature_valid_mask": "uint8, 1 = elevation, slope, and roughness all valid. No NoData tag.",
            "ortho_valid_mask": "uint8, 1 = aligned ORTHO coverage passed the minimum valid fraction.",
            "obstacle_mask": (
                "uint8, 1 = blocked, 0 = free. Neither code is NoData. "
                "Invalid terrain is blocked, not stored as a third code."
            ),
            "traversability": (
                "float32. Free cells are 1 - risk. Blocked cells are 0. "
                "A value of 0 is therefore shared with a free cell whose risk is 1; "
                "planners must read obstacle_mask."
            ),
            "base_cost": (
                "float32. Free cells are 1 + alpha * risk, which is at least 1. "
                "Blocked cells are NaN. A* must also reject obstacle_mask == 1. "
                "This value is a per-unit-distance multiplier, not an edge length."
            ),
        },
        "statistics": statistics,
        "overlap": overlap,
        "obstacles": obstacles,
        "resources": resources,
        "not_implemented": [
            "Spirit trajectory processing",
            "terrain patch extraction",
            "A* search",
            "preference-conditioned costs",
            "rover footprint inflation",
            "machine learning",
        ],
    }


def run(cfg: TerrainConfig, mode: str, output_dir: Optional[Path], skip_figures: bool) -> int:
    for path in (cfg.dtm, cfg.ortho, cfg.ortho_label):
        if not path.is_file():
            logger.error("Required input not found: %s", path)
            return 2
    logger.info("Hashing source files for provenance")
    identities = {
        "dtm": source_identity(cfg.dtm),
        "ortho": source_identity(cfg.ortho),
        "ortho_label": source_identity(cfg.ortho_label),
    }
    dtm_pds = read_embedded_pds_label(cfg.dtm)
    ortho_pds = read_detached_pds_label(cfg.ortho_label)
    identities["dtm"]["product_id"] = dtm_pds.get("PRODUCT_ID")
    identities["ortho"]["product_id"] = ortho_pds.get("PRODUCT_ID")
    identities["ortho_label"]["product_id"] = ortho_pds.get("PRODUCT_ID")

    with rasterio.open(cfg.dtm) as dtm_ds, rasterio.open(cfg.ortho_label) as label_ds, rasterio.open(
        cfg.ortho
    ) as jp2_ds:
        dtm_params = extract_projection_parameters(dtm_ds.crs)
        assert_master_crs(dtm_params, "DTM CRS")
        full = GridSpec(
            width=dtm_ds.width,
            height=dtm_ds.height,
            transform=dtm_ds.transform,
            crs=dtm_ds.crs,
            crs_wkt=dtm_ds.crs.to_wkt(),
        )
        if full.transform.b != 0 or full.transform.d != 0:
            raise RuntimeError("DTM affine is rotated or skewed; this pipeline expects a north-up grid")
        crs_decision = select_ortho_georeferencing(
            label_ds.crs,
            label_ds.transform,
            label_ds.width,
            label_ds.height,
            jp2_ds.crs,
            jp2_ds.transform,
            jp2_ds.width,
            jp2_ds.height,
        )
        # Pixel reads use the JP2. Georeferencing uses the label dataset.
        if jp2_ds.driver not in {"JP2OpenJPEG", "JP2KAK", "JPEG2000", "JP2ECW"} and jp2_ds.count < 1:
            logger.warning("Unexpected JP2 driver %s", jp2_ds.driver)
        verification = verify_against_pds_and_report(
            dtm_params,
            dtm_ds.transform,
            (dtm_ds.width, dtm_ds.height),
            dtm_pds,
            extract_projection_parameters(label_ds.crs),
            label_ds.transform,
            (label_ds.width, label_ds.height),
            ortho_pds,
            cfg.inspection_report,
        )
        phase = measure_grid_phase(dtm_ds.transform, label_ds.transform)
        logger.info(
            "ORTHO/DTM scale %.6f x %.6f, origin offset dX=%.6f m dY=%.6f m",
            phase["resolution_scale_x"],
            phase["resolution_scale_y"],
            phase["origin_delta_x_m"],
            phase["origin_delta_y_m"],
        )
        center_northing = full.transform.f + (full.height * 0.5) * full.transform.e
        latitude = latitude_from_northing(center_northing, dtm_params["radius_m"])
        pds_lat = 0.5 * (
            float(dtm_pds["MINIMUM_LATITUDE"]) + float(dtm_pds["MAXIMUM_LATITUDE"])
        )
        if abs(latitude - pds_lat) > 0.05:
            logger.warning(
                "Analytic center latitude %.5f deg differs from PDS min/max midpoint %.5f deg",
                latitude,
                pds_lat,
            )
        distortion = distortion_note(
            latitude, dtm_params["standard_parallel_deg"], dtm_params["radius_m"]
        )
        distortion["pds_latitude_midpoint_deg"] = pds_lat

        grid = full
        processed_dir, figure_dir, report_dir = resolve_run_dirs(cfg, output_dir)
        logger.info("Writing rasters to %s", processed_dir)
        resources = log_resource_estimate(grid, cfg, mode, full)
        elevation_checks: dict[str, Any] = {}
        statistics: dict[str, Any] = {}
        overlap = None
        obstacles = None
        stages = {"features": False, "costs": False}

        if mode in {"features", "all"}:
            feature_totals = run_physical_features(
                cfg,
                grid,
                full,
                dtm_ds,
                jp2_ds,
                label_ds.transform,
                label_ds.crs,
                dtm_pds,
                ortho_pds,
                processed_dir,
            )
            elevation_checks = {
                "sentinel_valid_count": feature_totals["sentinel_valid"],
                "valid_count": feature_totals["valid"],
                "mask_additional_invalid": feature_totals["mask_additional_invalid"],
                "mask_ignored_because_band_was_all_zero": feature_totals["mask_ignored_all_zero"],
                "feature_valid_count": feature_totals["feature_valid"],
                "negative_variance_clamped": feature_totals["negative_variance_clamped"],
                "negative_variance_rejected": feature_totals["negative_variance_rejected"],
                "negative_elevations_preserved": True,
                "expected_full_grid_valid_count": cfg.expected_valid_elevation_count,
                "full_grid": True,
            }
            if cfg.expected_valid_elevation_count is not None:
                if feature_totals["sentinel_valid"] != cfg.expected_valid_elevation_count:
                    elevation_checks["discrepancy"] = (
                        "Sentinel-valid count does not match the inspection target "
                        f"{cfg.expected_valid_elevation_count}."
                    )
                    raise RuntimeError(elevation_checks["discrepancy"])
                if feature_totals["valid"] != cfg.expected_valid_elevation_count:
                    elevation_checks["discrepancy"] = (
                        "The raster mask removed additional pixels beyond "
                        "MISSING_CONSTANT. The inspection count did not apply a separate "
                        f"mask band. Sentinel-valid={feature_totals['sentinel_valid']}, "
                        f"mask-aware valid={feature_totals['valid']}, "
                        f"additional invalid={feature_totals['mask_additional_invalid']}."
                    )
                    logger.warning("%s", elevation_checks["discrepancy"])
                else:
                    elevation_checks["matches_inspection_valid_count"] = True
            overlap = summarize_overlap(processed_dir, grid)
            statistics["elevation"] = raster_value_stats(
                processed_dir / "elevation.tif", cfg, "m"
            )
            statistics["slope"] = raster_value_stats(processed_dir / "slope.tif", cfg, "degree")
            statistics["roughness"] = raster_value_stats(processed_dir / "roughness.tif", cfg, "m")
            statistics["roughness_before_threshold_assessment"] = (
                "Slope and roughness statistics above describe the terrain. "
                "Risk and obstacle thresholds were not fitted to these distributions."
            )
            stages["features"] = True
            # Write metadata before costs so the reuse check sees a real file.
            meta = build_metadata(
                cfg, grid, full, identities, crs_decision, phase, distortion,
                elevation_checks, statistics, overlap, obstacles, resources, stages, verification,
            )
            write_json(processed_dir / "metadata.json", meta)

        if mode in {"costs", "all"}:
            verify_existing_features(cfg, grid, processed_dir, identities)
            obstacles = run_cost_maps(cfg, grid, processed_dir)
            statistics["risk"] = raster_value_stats(processed_dir / "risk.tif", cfg, "1")
            statistics["traversability"] = raster_value_stats(
                processed_dir / "traversability.tif",
                cfg,
                "1",
                require_mask=processed_dir / "obstacle_mask.tif",
                mask_value=0,
                population_note=(
                    "Statistics use free cells only (obstacle_mask == 0). "
                    "Blocked cells are stored as 0 and are excluded here."
                ),
            )
            statistics["base_cost"] = raster_value_stats(processed_dir / "base_cost.tif", cfg, "1")
            stages["costs"] = True

        assert_outputs_aligned(
            processed_dir,
            grid,
            [name for name in FEATURE_FILES if (processed_dir / name).is_file()]
            + [name for name in COST_FILES if (processed_dir / name).is_file()],
        )
        meta = build_metadata(
            cfg, grid, full, identities, crs_decision, phase, distortion,
            elevation_checks, statistics, overlap, obstacles, resources, stages, verification,
        )
        write_json(processed_dir / "metadata.json", meta)
        report_dir.mkdir(parents=True, exist_ok=True)
        text = format_text_report(meta)
        (report_dir / "terrain_preprocessing.txt").write_text(text, encoding="utf-8")
        write_json(report_dir / "terrain_statistics.json", {"statistics": statistics, "obstacles": obstacles, "overlap": overlap})
        if not skip_figures:
            figures = render_figures(cfg, processed_dir, figure_dir)
            logger.info("Wrote figures: %s", ", ".join(figures))
        logger.info("Wrote %s", processed_dir / "metadata.json")
        print(text)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess HiRISE DTM and ORTHO terrain on the native Mars "
            "equirectangular DTM grid."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=repo_root / "configs" / "terrain.yaml",
        help="YAML configuration (default: configs/terrain.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=("features", "costs", "all"),
        default=None,
        help="features, costs, or all. Defaults to processing.mode in the config.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override the processed-data directory")
    parser.add_argument("--tile-size", type=int, default=None, help="Processing tile size in pixels")
    parser.add_argument("--skip-figures", action="store_true", help="Skip PNG figure generation")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    try:
        cfg = load_config(args.config)
        if args.tile_size is not None:
            cfg.tile_size = int(args.tile_size)
            validate_config(cfg)
        mode = args.mode or cfg.mode
        if mode not in {"features", "costs", "all"}:
            raise ValueError(mode)
        return run(cfg, mode, args.output_dir, args.skip_figures)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Terrain preprocessing failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
