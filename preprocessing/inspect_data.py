#!/usr/bin/env python3
"""
HiRISE terrain data inspection for Mars rover preference-conditioned planning.

Inspects a HiRISE PDS DTM (.IMG with embedded label) and an orthorectified
JPEG2000 image (.JP2 + optional detached .LBL) covering the Spirit landing
site in Gusev Crater.

This stage reports metadata, statistics, CRS compatibility, and alignment
needs only. It does not generate slope/risk maps, patches, trajectories, or
ML artifacts, and it never modifies the original raw files.

Example
-------
python preprocessing/inspect_data.py \\
    --dtm data/raw/DTEEC_001513_1655_001777_1650_U01.IMG \\
    --ortho data/raw/PSP_001777_1650_RED_A_01_ORTHO.JP2 \\
    --ortho-label data/raw/PSP_001777_1650_RED_A_01_ORTHO.LBL
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.windows import Window

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# HiRISE DTM PDS MISSING_CONSTANT is often stored as hex 16#FF7FFFFB#, which
# GDAL exposes as a large negative float near float32 min. Negative elevations
# relative to the Mars areoid are VALID and must not be treated as NoData.
HIRISE_DTM_MISSING_HEX = "16#FF7FFFFB#"
DEFAULT_PERCENTILES = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)
EARTH_CRS_MARKERS = (
    "WGS 84",
    "WGS84",
    "EPSG:4326",
    "EPSG:3857",
    "World Geodetic System",
    "NAD83",
    "ETRS89",
)
MARS_CRS_MARKERS = (
    "MARS",
    "IAU",
    "GCS_MARS",
    "D_MARS",
    "AREOCENTRIC",
    "PLANETOCENTRIC",
    "EQUIRECTANGULAR MARS",
)

logger = logging.getLogger("inspect_data")


# ---------------------------------------------------------------------------
# Helpers: PDS label parsing
# ---------------------------------------------------------------------------


def _strip_pds_value(raw: str) -> str:
    value = raw.strip().rstrip(",")
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    # Drop unit annotations like <METERS/PIXEL>
    value = re.sub(r"\s*<[^>]+>\s*$", "", value).strip()
    return value


def parse_pds_label_text(text: str) -> dict[str, Any]:
    """Parse a flat subset of PDS3 label keywords (object-aware enough for HiRISE)."""
    keywords: dict[str, Any] = {}
    object_stack: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("/*"):
            continue
        if stripped.upper().startswith("OBJECT"):
            parts = stripped.split("=", 1)
            if len(parts) == 2:
                object_stack.append(_strip_pds_value(parts[1]).upper())
            continue
        if stripped.upper().startswith("END_OBJECT"):
            if object_stack:
                object_stack.pop()
            continue
        if stripped.upper() == "END":
            break
        if "=" not in stripped:
            continue
        key, raw_val = stripped.split("=", 1)
        key = key.strip().upper()
        value = _strip_pds_value(raw_val)
        scoped = f"{'.'.join(object_stack)}.{key}" if object_stack else key
        keywords[scoped] = value
        # Also keep last-seen unscoped key for convenience.
        keywords[key] = value
    return keywords


def read_embedded_pds_label(img_path: Path, max_bytes: int = 131072) -> dict[str, Any]:
    """Read the attached PDS3 label from the head of a HiRISE DTM IMG file."""
    with img_path.open("rb") as fh:
        head = fh.read(max_bytes)
    # Labels are ASCII; stop at first null / binary region if present.
    text = head.split(b"\x00", 1)[0].decode("ascii", errors="replace")
    if "PDS_VERSION_ID" not in text:
        raise ValueError(f"No PDS label found at start of {img_path}")
    # Prefer content up to first standalone END
    end_match = re.search(r"(?m)^END\s*$", text)
    if end_match:
        text = text[: end_match.end()]
    return parse_pds_label_text(text)


def read_detached_pds_label(label_path: Path) -> dict[str, Any]:
    text = label_path.read_text(encoding="ascii", errors="replace")
    return parse_pds_label_text(text)


def decode_pds_missing_constant(raw: Optional[str]) -> Optional[float]:
    """Decode PDS MISSING_CONSTANT (decimal, hex 16#...#, or IEEE bit pattern)."""
    if raw is None:
        return None
    value = raw.strip().strip('"')
    if not value:
        return None
    # Hex integer form, e.g. 16#FF7FFFFB#
    hex_match = re.fullmatch(r"16#([0-9A-Fa-f]+)#", value)
    if hex_match:
        bits = int(hex_match.group(1), 16)
        # HiRISE DTMs use 32-bit PC_REAL; interpret as IEEE float32 bits.
        as_f32 = np.array([bits], dtype=np.uint32).view(np.float32)[0]
        return float(as_f32)
    try:
        return float(value)
    except ValueError:
        logger.warning("Could not decode MISSING_CONSTANT=%r", raw)
        return None


# ---------------------------------------------------------------------------
# Raster inspection dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RasterStats:
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    mean: Optional[float] = None
    std: Optional[float] = None
    percentiles: dict[str, float] = field(default_factory=dict)
    valid_count: int = 0
    invalid_count: int = 0
    valid_percent: float = 0.0
    invalid_percent: float = 0.0
    total_pixels: int = 0
    notes: list[str] = field(default_factory=list)


@dataclass
class RasterReport:
    filename: str
    path: str
    file_format: str
    file_size_bytes: int
    gdal_driver: str
    width: int
    height: int
    band_count: int
    dtype: str
    crs_wkt: Optional[str]
    crs_proj4: Optional[str]
    crs_is_mars: Optional[bool]
    crs_warnings: list[str]
    planetary_datum: Optional[str]
    projection: Optional[str]
    coordinate_units: Optional[str]
    pixel_size_x: Optional[float]
    pixel_size_y: Optional[float]
    affine_transform: list[float]
    bounds: dict[str, float]
    bounds_crs_note: str
    nodata: Optional[float]
    nodata_sources: list[str]
    scale: Optional[float]
    offset: Optional[float]
    metadata_tags: dict[str, Any]
    pds_label_keywords: dict[str, Any]
    statistics: RasterStats
    overview_levels: list[list[int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# CRS / Mars checks
# ---------------------------------------------------------------------------


def _crs_missing(crs: Optional[rasterio.crs.CRS]) -> bool:
    """True when rasterio has no usable CRS (API varies by version)."""
    if crs is None:
        return True
    if hasattr(crs, "is_empty"):
        try:
            return bool(crs.is_empty)
        except Exception:  # noqa: BLE001
            pass
    try:
        return not bool(crs)
    except Exception:  # noqa: BLE001
        return True


def describe_crs(crs: Optional[rasterio.crs.CRS]) -> tuple[
    Optional[str], Optional[str], Optional[bool], list[str], Optional[str], Optional[str], Optional[str]
]:
    """Return WKT, proj4, is_mars, warnings, datum, projection, units."""
    warnings_list: list[str] = []
    if _crs_missing(crs):
        warnings_list.append(
            "CRS is missing. Do not invent Earth WGS84/EPSG:4326 as a substitute."
        )
        return None, None, None, warnings_list, None, None, None

    try:
        wkt = crs.to_wkt()
    except Exception as exc:  # noqa: BLE001
        wkt = str(crs)
        warnings_list.append(f"Could not serialize full CRS WKT: {exc}")

    try:
        proj4 = crs.to_proj4()
    except Exception:  # noqa: BLE001
        proj4 = None

    blob = f"{wkt or ''} {proj4 or ''}".upper()
    earth_hits = [m for m in EARTH_CRS_MARKERS if m.upper() in blob]
    mars_hits = [m for m in MARS_CRS_MARKERS if m.upper() in blob]
    is_mars: Optional[bool]
    if mars_hits and not earth_hits:
        is_mars = True
    elif earth_hits and not mars_hits:
        is_mars = False
        warnings_list.append(
            f"CRS appears Earth-based ({', '.join(earth_hits)}). "
            "This is inappropriate for Mars HiRISE products."
        )
    elif mars_hits and earth_hits:
        is_mars = False
        warnings_list.append(
            "CRS text contains both Mars and Earth markers; treat as unreliable."
        )
    else:
        is_mars = None
        warnings_list.append(
            "Could not confidently classify CRS as Mars or Earth from WKT/PROJ."
        )

    datum = None
    projection = None
    units = None
    try:
        # Best-effort extraction from WKT tokens (WKT1 and WKT2).
        datum_m = re.search(r'DATUM\["([^"]+)"', wkt or "", re.IGNORECASE)
        if datum_m:
            datum = datum_m.group(1)
        proj_m = re.search(
            r'(?:PROJCRS|PROJCS)\["([^"]+)"', wkt or "", re.IGNORECASE
        )
        if proj_m:
            projection = proj_m.group(1)
        elif getattr(crs, "is_geographic", False):
            projection = "Geographic (unprojected)"
        # Prefer projected CS linear unit (last UNIT/LENGTHUNIT in WKT1/WKT2).
        unit_matches = re.findall(
            r'(?:LENGTHUNIT|UNIT)\["(metre|meter|degree|foot)"',
            wkt or "",
            re.IGNORECASE,
        )
        if unit_matches:
            units = unit_matches[-1].lower()
            if units == "meter":
                units = "metre"
        elif getattr(crs, "is_geographic", False):
            units = "degree"
        elif "EQUIRECTANGULAR" in (wkt or "").upper() or "PROJCS" in (wkt or "").upper():
            units = "metre"
    except Exception as exc:  # noqa: BLE001
        warnings_list.append(f"Failed to parse datum/projection from WKT: {exc}")

    return wkt, proj4, is_mars, warnings_list, datum, projection, units


def crs_compatible_mars(a: Optional[rasterio.crs.CRS], b: Optional[rasterio.crs.CRS]) -> dict[str, Any]:
    """Compare two CRS objects without substituting Earth CRS."""
    result: dict[str, Any] = {
        "both_present": not _crs_missing(a) and not _crs_missing(b),
        "identical_wkt": False,
        "compatible_mars_projection": False,
        "notes": [],
    }
    if not result["both_present"]:
        result["notes"].append("One or both rasters lack a CRS; compatibility cannot be confirmed.")
        return result

    try:
        result["identical_wkt"] = (a.to_wkt() == b.to_wkt())
    except Exception:  # noqa: BLE001
        result["identical_wkt"] = False

    # Parameter-level comparison for Equirectangular Mars products.
    def _params(crs: rasterio.crs.CRS) -> dict[str, Any]:
        info: dict[str, Any] = {}
        try:
            wkt = crs.to_wkt()
        except Exception:  # noqa: BLE001
            return info
        info["wkt"] = wkt
        for key, pattern in {
            "semi_major": r'(?:ELLIPSOID|SPHEROID)\["[^"]+",\s*([0-9.]+)',
            "lat_ts_or_origin": (
                r'PARAMETER\["(?:Latitude of 1st standard parallel|'
                r'Latitude of natural origin|standard_parallel_1)",\s*([-\d.]+)'
            ),
            "lon_0": (
                r'PARAMETER\["(?:Longitude of natural origin|central_meridian)",\s*([-\d.]+)'
            ),
        }.items():
            m = re.search(pattern, wkt, re.IGNORECASE)
            if m:
                info[key] = float(m.group(1))
        return info

    pa, pb = _params(a), _params(b)
    result["params_a"] = {k: v for k, v in pa.items() if k != "wkt"}
    result["params_b"] = {k: v for k, v in pb.items() if k != "wkt"}

    combined_wkt = (pa.get("wkt", "") + pb.get("wkt", "")).upper()
    same_family = "MARS" in combined_wkt and (
        "EQUIDISTANT CYLINDRICAL" in combined_wkt or "EQUIRECTANGULAR" in combined_wkt
    )
    radii_close = False
    if "semi_major" in pa and "semi_major" in pb:
        radii_close = abs(pa["semi_major"] - pb["semi_major"]) <= 50.0  # metres
        if not radii_close:
            result["notes"].append(
                f"Mars sphere/ellipsoid radii differ: {pa['semi_major']} vs {pb['semi_major']} m."
            )
    elif result["identical_wkt"]:
        radii_close = True
    centers_close = True
    for key in ("lat_ts_or_origin", "lon_0"):
        if key in pa and key in pb and abs(pa[key] - pb[key]) > 1e-6:
            centers_close = False
            result["notes"].append(f"Projection parameter {key} differs: {pa[key]} vs {pb[key]}.")

    if result["identical_wkt"]:
        result["compatible_mars_projection"] = True
        result["notes"].append("CRS WKT strings are identical.")
    else:
        result["compatible_mars_projection"] = bool(
            same_family and radii_close and centers_close
        )
        if result["compatible_mars_projection"]:
            result["notes"].append(
                "CRS WKT strings differ in detail but both describe Equirectangular Mars "
                "with matching center parameters and close radii."
            )
        else:
            result["notes"].append(
                "CRS definitions are not identical; inspect projection parameters before resampling."
            )
    return result


# ---------------------------------------------------------------------------
# Statistics (windowed / memory-efficient)
# ---------------------------------------------------------------------------


def _finite_valid_mask(
    data: np.ndarray,
    nodata_values: Iterable[Optional[float]],
    *,
    treat_zero_as_nodata: bool = False,
) -> np.ndarray:
    mask = np.isfinite(data)
    for nd in nodata_values:
        if nd is None:
            continue
        # Exact match for integers / sentinel floats; also near-equal for huge float sentinels.
        if isinstance(nd, (float, np.floating)) and (abs(nd) > 1e30 or math.isnan(nd)):
            # Match extreme sentinels / NaN-like values
            mask &= np.isfinite(data)  # already
            # Compare via float32 bit-pattern-ish closeness
            mask &= np.abs(data.astype(np.float64) - float(nd)) > 1e20
        else:
            mask &= data != nd
    if treat_zero_as_nodata:
        mask &= data != 0
    return mask


def compute_windowed_statistics(
    dataset: rasterio.io.DatasetReader,
    band: int,
    nodata_values: list[Optional[float]],
    *,
    treat_zero_as_nodata: bool = False,
    percentiles: tuple[float, ...] = DEFAULT_PERCENTILES,
    block_height: int = 512,
) -> RasterStats:
    """Streaming stats with reservoir-style percentile subsample for large rasters."""
    height, width = dataset.height, dataset.width
    total = height * width
    valid_count = 0
    invalid_count = 0
    sum_v = 0.0
    sum_sq = 0.0
    vmin = None
    vmax = None

    # Stratified random sample for unbiased percentiles (memory-bounded).
    max_sample = 2_000_000
    sample_chunks: list[np.ndarray] = []
    sample_count = 0
    seen_valid = 0
    rng = np.random.default_rng(42)

    for row_off in range(0, height, block_height):
        h = min(block_height, height - row_off)
        window = Window(0, row_off, width, h)
        data = dataset.read(band, window=window, masked=False)
        valid = _finite_valid_mask(
            data, nodata_values, treat_zero_as_nodata=treat_zero_as_nodata
        )
        vals = data[valid].astype(np.float64, copy=False)
        n_valid = int(vals.size)
        n_invalid = int(data.size - n_valid)
        valid_count += n_valid
        invalid_count += n_invalid
        if n_valid == 0:
            continue
        sum_v += float(vals.sum())
        sum_sq += float(np.square(vals).sum())
        chunk_min = float(vals.min())
        chunk_max = float(vals.max())
        vmin = chunk_min if vmin is None else min(vmin, chunk_min)
        vmax = chunk_max if vmax is None else max(vmax, chunk_max)

        # Vectorized reservoir update: keep each prior sample with probability
        # max_sample / seen_valid after incorporating this window.
        prev_seen = seen_valid
        seen_valid += n_valid
        if sample_count < max_sample:
            take = min(n_valid, max_sample - sample_count)
            if take == n_valid:
                chosen = vals
            else:
                idx = rng.choice(n_valid, size=take, replace=False)
                chosen = vals[idx]
            sample_chunks.append(chosen)
            sample_count += int(chosen.size)
        else:
            # Expected replacements from this window into a full reservoir.
            replace_prob = max_sample / float(seen_valid)
            n_replace = int(rng.binomial(n_valid, min(replace_prob, 1.0)))
            if n_replace > 0:
                if not isinstance(sample_chunks[0], np.ndarray) or len(sample_chunks) != 1:
                    sample_chunks = [np.concatenate(sample_chunks)]
                reservoir = sample_chunks[0]
                src_idx = rng.choice(n_valid, size=n_replace, replace=False)
                dst_idx = rng.choice(max_sample, size=n_replace, replace=False)
                reservoir[dst_idx] = vals[src_idx]
            # prev_seen unused except for clarity / future diagnostics
            _ = prev_seen

    stats = RasterStats(
        valid_count=valid_count,
        invalid_count=invalid_count,
        total_pixels=total,
        valid_percent=(100.0 * valid_count / total) if total else 0.0,
        invalid_percent=(100.0 * invalid_count / total) if total else 0.0,
    )
    if valid_count == 0:
        stats.notes.append("No valid pixels found with the applied NoData rules.")
        return stats

    mean = sum_v / valid_count
    var = max(sum_sq / valid_count - mean * mean, 0.0)
    stats.minimum = vmin
    stats.maximum = vmax
    stats.mean = mean
    stats.std = math.sqrt(var)

    if sample_count > 0:
        sample = np.concatenate(sample_chunks) if len(sample_chunks) > 1 else sample_chunks[0]
        sample = sample[:sample_count]
        pct_vals = np.percentile(sample, percentiles)
        stats.percentiles = {
            f"p{int(p) if float(p).is_integer() else p}": float(v)
            for p, v in zip(percentiles, pct_vals)
        }
        if sample_count < valid_count:
            stats.notes.append(
                f"Percentiles estimated from a reservoir sample of {sample_count:,} / "
                f"{valid_count:,} valid pixels."
            )
    return stats


# ---------------------------------------------------------------------------
# Per-raster inspection
# ---------------------------------------------------------------------------


def _file_format_from_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    mapping = {
        ".img": "PDS IMAGE (IMG)",
        ".jp2": "JPEG2000 (JP2)",
        ".lbl": "PDS Label (LBL)",
        ".tif": "GeoTIFF",
        ".tiff": "GeoTIFF",
    }
    return mapping.get(suffix, suffix.lstrip(".").upper() or "unknown")


def inspect_raster(
    path: Path,
    *,
    role: str,
    pds_keywords: Optional[dict[str, Any]] = None,
    open_path: Optional[Path] = None,
    prefer_label_nodata: bool = True,
) -> RasterReport:
    """Inspect one raster dataset.

    Parameters
    ----------
    path:
        Path reported to the user (original product path).
    open_path:
        Optional alternate path to open with rasterio (e.g. PDS .LBL that
        references a JP2). When set, georeferencing comes from that dataset.
    """
    open_target = open_path or path
    file_size = path.stat().st_size if path.exists() else open_target.stat().st_size
    notes: list[str] = []
    nodata_sources: list[str] = []

    with rasterio.open(open_target) as ds:
        driver = ds.driver
        width, height = ds.width, ds.height
        count = ds.count
        dtype = ds.dtypes[0] if count else "unknown"
        transform: Affine = ds.transform
        tags = dict(ds.tags())
        band_tags = dict(ds.tags(1)) if count else {}
        scale = None
        offset = None
        try:
            scales = ds.scales
            offsets = ds.offsets
            if scales:
                scale = float(scales[0])
            if offsets:
                offset = float(offsets[0])
        except Exception:  # noqa: BLE001
            pass

        # Merge PDS SCALING_FACTOR / OFFSET if present and GDAL did not set them.
        if pds_keywords:
            if scale in (None, 1.0) and "SCALING_FACTOR" in pds_keywords:
                try:
                    scale = float(pds_keywords["SCALING_FACTOR"])
                    notes.append("Scale taken from PDS SCALING_FACTOR.")
                except ValueError:
                    pass
            if offset in (None, 0.0) and "OFFSET" in pds_keywords:
                try:
                    offset = float(pds_keywords["OFFSET"])
                    notes.append("Offset taken from PDS OFFSET.")
                except ValueError:
                    pass

        # NoData detection: GDAL band nodata + PDS sentinels. Never blanket-mask negatives.
        nodata_candidates: list[Optional[float]] = []
        if ds.nodata is not None:
            nodata_candidates.append(float(ds.nodata))
            nodata_sources.append(f"GDAL band nodata={ds.nodata}")

        treat_zero = False
        if pds_keywords:
            missing = pds_keywords.get("MISSING_CONSTANT") or pds_keywords.get(
                "IMAGE.MISSING_CONSTANT"
            )
            decoded = decode_pds_missing_constant(missing) if missing else None
            if decoded is not None:
                nodata_sources.append(f"PDS MISSING_CONSTANT={missing} -> {decoded!r}")
                if prefer_label_nodata:
                    # Prefer label sentinel; keep GDAL value too if distinct.
                    if not any(
                        x is not None and abs(float(x) - decoded) < 1e20
                        for x in nodata_candidates
                        if x is not None and abs(float(decoded)) > 1e30
                    ):
                        nodata_candidates.append(decoded)
            core_null = pds_keywords.get("CORE_NULL") or pds_keywords.get(
                "IMAGE.CORE_NULL"
            )
            if core_null is not None:
                try:
                    core_null_v = float(core_null)
                    nodata_candidates.append(core_null_v)
                    nodata_sources.append(f"PDS CORE_NULL={core_null}")
                    if core_null_v == 0:
                        treat_zero = True
                except ValueError:
                    notes.append(f"Unparsed CORE_NULL={core_null!r}")

        # Deduplicate nodata list
        uniq_nodata: list[Optional[float]] = []
        for v in nodata_candidates:
            if v is None:
                continue
            if not any(
                (math.isclose(v, u, rel_tol=0, abs_tol=0) if abs(v) < 1e30 else abs(v - u) < 1e20)
                for u in uniq_nodata
            ):
                uniq_nodata.append(v)

        primary_nodata = uniq_nodata[0] if uniq_nodata else None

        # CRS
        wkt, proj4, is_mars, crs_warnings, datum, projection, units = describe_crs(ds.crs)
        for w in crs_warnings:
            notes.append(w)

        # Bounds in the dataset CRS (projected metres for these HiRISE products).
        left, bottom, right, top = ds.bounds
        bounds = {
            "left": float(left),
            "bottom": float(bottom),
            "right": float(right),
            "top": float(top),
        }
        if units and units.lower() in {"metre", "meter", "metres", "meters"}:
            bounds_note = (
                "Projected map coordinates in metres (Equirectangular Mars easting/northing)."
            )
        elif ds.crs is not None and ds.crs.is_geographic:
            bounds_note = "Geographic coordinates (degrees). Not Earth WGS84 unless CRS says so."
        else:
            bounds_note = "Bounds reported in the raster's native CRS units."

        # Overviews
        overviews: list[list[int]] = []
        if count:
            factors = ds.overviews(1)
            for f in factors:
                overviews.append([max(1, width // f), max(1, height // f)])

        # Statistics (windowed)
        logger.info(
            "Computing statistics for %s (%s x %s, dtype=%s)...",
            role,
            width,
            height,
            dtype,
        )
        stats = compute_windowed_statistics(
            ds,
            1,
            uniq_nodata,
            treat_zero_as_nodata=treat_zero,
        )

        # Pixel size
        px = float(transform.a) if transform else None
        py = float(transform.e) if transform else None

        report = RasterReport(
            filename=path.name,
            path=str(path.resolve()),
            file_format=_file_format_from_suffix(path),
            file_size_bytes=int(file_size),
            gdal_driver=driver,
            width=width,
            height=height,
            band_count=count,
            dtype=str(dtype),
            crs_wkt=wkt,
            crs_proj4=proj4,
            crs_is_mars=is_mars,
            crs_warnings=crs_warnings,
            planetary_datum=datum,
            projection=projection,
            coordinate_units=units,
            pixel_size_x=px,
            pixel_size_y=py,
            affine_transform=[
                float(transform.a),
                float(transform.b),
                float(transform.c),
                float(transform.d),
                float(transform.e),
                float(transform.f),
            ],
            bounds=bounds,
            bounds_crs_note=bounds_note,
            nodata=primary_nodata,
            nodata_sources=nodata_sources,
            scale=scale,
            offset=offset,
            metadata_tags={**tags, **{f"band1.{k}": v for k, v in band_tags.items()}},
            pds_label_keywords={
                k: v
                for k, v in (pds_keywords or {}).items()
                if k
                in {
                    "PDS_VERSION_ID",
                    "DATA_SET_ID",
                    "PRODUCT_ID",
                    "TARGET_NAME",
                    "MAP_PROJECTION_TYPE",
                    "A_AXIS_RADIUS",
                    "B_AXIS_RADIUS",
                    "C_AXIS_RADIUS",
                    "CENTER_LATITUDE",
                    "CENTER_LONGITUDE",
                    "MAP_SCALE",
                    "MAP_RESOLUTION",
                    "MAXIMUM_LATITUDE",
                    "MINIMUM_LATITUDE",
                    "EASTERNMOST_LONGITUDE",
                    "WESTERNMOST_LONGITUDE",
                    "MISSING_CONSTANT",
                    "CORE_NULL",
                    "SCALING_FACTOR",
                    "OFFSET",
                    "VALID_MINIMUM",
                    "VALID_MAXIMUM",
                    "SAMPLE_TYPE",
                    "SAMPLE_BITS",
                    "LINES",
                    "LINE_SAMPLES",
                    "COORDINATE_SYSTEM_NAME",
                    "POSITIVE_LONGITUDE_DIRECTION",
                    "FILTER_NAME",
                }
                or "." not in k
            },
            statistics=stats,
            overview_levels=overviews,
            notes=notes,
        )
        return report


# ---------------------------------------------------------------------------
# Comparison / alignment
# ---------------------------------------------------------------------------


def compare_rasters(dtm: RasterReport, ortho: RasterReport, crs_cmp: dict[str, Any]) -> dict[str, Any]:
    """Compare CRS, resolution, affine, dimensions, bounds, overlap, grid alignment."""
    comparison: dict[str, Any] = {
        "crs": crs_cmp,
        "same_dimensions": (dtm.width == ortho.width and dtm.height == ortho.height),
        "dimensions": {
            "dtm": [dtm.width, dtm.height],
            "ortho": [ortho.width, ortho.height],
            "width_ratio_ortho_over_dtm": (ortho.width / dtm.width) if dtm.width else None,
            "height_ratio_ortho_over_dtm": (ortho.height / dtm.height) if dtm.height else None,
        },
        "resolution": {
            "dtm_m_per_px": [dtm.pixel_size_x, abs(dtm.pixel_size_y or 0.0)],
            "ortho_m_per_px": [ortho.pixel_size_x, abs(ortho.pixel_size_y or 0.0)],
            "same_resolution": False,
        },
        "affine": {
            "dtm": dtm.affine_transform,
            "ortho": ortho.affine_transform,
            "identical": dtm.affine_transform == ortho.affine_transform,
        },
        "bounds": {
            "dtm": dtm.bounds,
            "ortho": ortho.bounds,
            "dtm_bounds_note": dtm.bounds_crs_note,
            "ortho_bounds_note": ortho.bounds_crs_note,
        },
        "identical_pixel_grid": False,
        "spatial_overlap": {},
        "alignment_recommendation": {},
        "warnings": [],
    }

    if (
        dtm.pixel_size_x is not None
        and ortho.pixel_size_x is not None
        and dtm.pixel_size_y is not None
        and ortho.pixel_size_y is not None
    ):
        same_res = (
            math.isclose(dtm.pixel_size_x, ortho.pixel_size_x, rel_tol=0, abs_tol=1e-9)
            and math.isclose(dtm.pixel_size_y, ortho.pixel_size_y, rel_tol=0, abs_tol=1e-9)
        )
        comparison["resolution"]["same_resolution"] = same_res

    # Overlap in shared projected metres (only meaningful if CRS compatible).
    db, ob = dtm.bounds, ortho.bounds
    inter_left = max(db["left"], ob["left"])
    inter_right = min(db["right"], ob["right"])
    inter_bottom = max(db["bottom"], ob["bottom"])
    inter_top = min(db["top"], ob["top"])
    has_overlap = inter_left < inter_right and inter_bottom < inter_top
    dtm_area = max(db["right"] - db["left"], 0.0) * max(db["top"] - db["bottom"], 0.0)
    ortho_area = max(ob["right"] - ob["left"], 0.0) * max(ob["top"] - ob["bottom"], 0.0)
    inter_area = (
        max(inter_right - inter_left, 0.0) * max(inter_top - inter_bottom, 0.0)
        if has_overlap
        else 0.0
    )
    comparison["spatial_overlap"] = {
        "has_overlap": has_overlap,
        "intersection_bounds": {
            "left": inter_left,
            "bottom": inter_bottom,
            "right": inter_right,
            "top": inter_top,
        }
        if has_overlap
        else None,
        "intersection_area_m2": inter_area,
        "fraction_of_dtm": (inter_area / dtm_area) if dtm_area else None,
        "fraction_of_ortho": (inter_area / ortho_area) if ortho_area else None,
        "note": (
            "Overlap computed in each raster's reported projected metres. "
            "Valid only if both CRS definitions are compatible."
            if crs_cmp.get("compatible_mars_projection") or crs_cmp.get("identical_wkt")
            else "CRS compatibility is uncertain; overlap numbers may be misleading."
        ),
    }

    # Identical pixel grid: same CRS, same transform, same dimensions.
    comparison["identical_pixel_grid"] = bool(
        comparison["same_dimensions"]
        and comparison["affine"]["identical"]
        and (crs_cmp.get("identical_wkt") or crs_cmp.get("compatible_mars_projection"))
        and comparison["resolution"]["same_resolution"]
    )

    # Recommendations
    needs_reproject = not (
        crs_cmp.get("identical_wkt") or crs_cmp.get("compatible_mars_projection")
    )
    needs_resample = not comparison["resolution"]["same_resolution"]
    # Grid alignment: compare whether ortho origin snaps to dtm grid at integer 4x factors.
    aligned = False
    scale_x = scale_y = None
    if (
        dtm.pixel_size_x
        and ortho.pixel_size_x
        and abs(ortho.pixel_size_x) > 0
        and abs(ortho.pixel_size_y or 0) > 0
    ):
        scale_x = abs(dtm.pixel_size_x / ortho.pixel_size_x)
        scale_y = abs((dtm.pixel_size_y or 0) / (ortho.pixel_size_y or 1))
        # Origin offset relative to DTM grid
        dx = ortho.affine_transform[2] - dtm.affine_transform[2]
        dy = ortho.affine_transform[5] - dtm.affine_transform[5]
        # At integer scale, ortho UL should sit on a DTM pixel corner (or consistent half-pixel).
        # HiRISE A-ORTHO is typically 4x the DTM grid with a half-pixel shift of ~0.5*ortho_px.
        rem_x = abs(dx / ortho.pixel_size_x) % 1.0
        rem_y = abs(dy / abs(ortho.pixel_size_y)) % 1.0
        # Allow half-pixel (0.5) or integer (0.0) alignment within tolerance.
        def _near_grid(rem: float, tol: float = 0.05) -> bool:
            return rem < tol or abs(rem - 0.5) < tol or abs(rem - 1.0) < tol

        integer_scale = (
            abs(scale_x - round(scale_x)) < 1e-3 and abs(scale_y - round(scale_y)) < 1e-3
        )
        aligned = bool(integer_scale and _near_grid(rem_x) and _near_grid(rem_y))
        comparison["grid_phase"] = {
            "resolution_scale_x": scale_x,
            "resolution_scale_y": scale_y,
            "origin_delta_x_m": dx,
            "origin_delta_y_m": dy,
            "origin_delta_in_ortho_pixels_x": dx / ortho.pixel_size_x,
            "origin_delta_in_ortho_pixels_y": dy / abs(ortho.pixel_size_y),
            "integer_scale_factor": integer_scale,
            "phase_aligned_for_integer_scale": aligned,
        }

    needs_align = not comparison["identical_pixel_grid"]
    comparison["alignment_recommendation"] = {
        "needs_reprojection": needs_reproject,
        "needs_resampling": needs_resample,
        "needs_grid_alignment_to_dtm": needs_align,
        "summary": (
            "ORTHO and DTM share a compatible Mars Equirectangular CRS family but are "
            "NOT on an identical pixel grid. The ORTHO is finer resolution (~0.25 m) than "
            "the DTM (~1.01 m) and must be resampled / aggregated onto the DTM grid before "
            "pixel-wise fusion. "
            + (
                "Integer scale factor suggests clean pyramid alignment is feasible."
                if aligned
                else "Verify phase offsets carefully during resampling."
            )
            if not needs_reproject and needs_resample
            else (
                "CRS mismatch detected or unconfirmed; do not assign Earth WGS84. "
                "Reconcile Mars projection parameters, then resample ORTHO to the DTM grid."
                if needs_reproject
                else (
                    "Rasters appear grid-aligned."
                    if comparison["identical_pixel_grid"]
                    else "Grid alignment to the DTM is required before joint processing."
                )
            )
        ),
    }

    if needs_reproject:
        comparison["warnings"].append(
            "CRS definitions differ; confirm Mars projection parameters before warping."
        )
    if needs_resample:
        comparison["warnings"].append(
            "Resolutions differ; ORTHO must be resampled to the DTM grid for co-registration."
        )
    if not comparison["identical_pixel_grid"]:
        comparison["warnings"].append(
            "Sharing a CRS is not the same as sharing an identical pixel grid."
        )
    return comparison


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _read_downsampled(
    path: Path,
    *,
    max_dim: int = 1024,
    nodata_values: Optional[list[Optional[float]]] = None,
    treat_zero_as_nodata: bool = False,
) -> tuple[np.ndarray, np.ndarray, Affine, int, int]:
    """Read a downsampled preview using overviews when available."""
    with rasterio.open(path) as ds:
        scale = max(ds.width / max_dim, ds.height / max_dim, 1.0)
        out_w = max(1, int(round(ds.width / scale)))
        out_h = max(1, int(round(ds.height / scale)))
        data = ds.read(
            1,
            out_shape=(out_h, out_w),
            resampling=Resampling.average,
            masked=False,
        )
        transform = ds.transform * Affine.scale(ds.width / out_w, ds.height / out_h)
        nodata_values = nodata_values or ([ds.nodata] if ds.nodata is not None else [])
        valid = _finite_valid_mask(
            data, nodata_values, treat_zero_as_nodata=treat_zero_as_nodata
        )
        return data, valid, transform, out_w, out_h


def save_overview_figure(
    dtm_path: Path,
    ortho_path: Path,
    out_png: Path,
    *,
    dtm_nodata: list[Optional[float]],
    ortho_nodata: list[Optional[float]],
    ortho_treat_zero: bool,
    dtm_bounds: dict[str, float],
    ortho_bounds: dict[str, float],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource, Normalize

    logger.info("Rendering overview figure -> %s", out_png)
    dtm, dtm_valid, dtm_tf, _, _ = _read_downsampled(
        dtm_path, max_dim=900, nodata_values=dtm_nodata
    )
    ortho, ortho_valid, ortho_tf, _, _ = _read_downsampled(
        ortho_path,
        max_dim=900,
        nodata_values=ortho_nodata,
        treat_zero_as_nodata=ortho_treat_zero,
    )

    dtm_masked = np.ma.array(dtm.astype(np.float64), mask=~dtm_valid)
    ortho_masked = np.ma.array(ortho.astype(np.float64), mask=~ortho_valid)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.2), constrained_layout=True)

    # DTM panel with elevation colorbar
    ax0 = axes[0]
    extent_dtm = [
        dtm_bounds["left"],
        dtm_bounds["right"],
        dtm_bounds["bottom"],
        dtm_bounds["top"],
    ]
    if np.ma.count(dtm_masked) > 0:
        vmin = float(np.ma.min(dtm_masked))
        vmax = float(np.ma.max(dtm_masked))
        ls = LightSource(azdeg=315, altdeg=45)
        # Hillshade only on valid region; keep color as elevation.
        rgb = ls.shade(
            np.ma.filled(dtm_masked, np.nan),
            cmap=plt.get_cmap("terrain"),
            blend_mode="soft",
            vert_exag=2.0,
            dx=1.0,
            dy=1.0,
            vmin=vmin,
            vmax=vmax,
        )
        # Restore transparency for invalid pixels
        alpha = dtm_valid.astype(float)
        rgba = np.dstack([rgb[:, :, :3], alpha])
        ax0.imshow(rgba, extent=extent_dtm, origin="upper", interpolation="nearest")
        sm = plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap="terrain")
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax0, fraction=0.046, pad=0.04)
        cbar.set_label("Elevation (m, Mars areoid)")
    else:
        ax0.imshow(
            np.ma.masked_all_like(dtm),
            extent=extent_dtm,
            origin="upper",
            cmap="gray",
        )
        ax0.set_title("DTM (no valid pixels)")
    ax0.set_title("HiRISE DTM (elevation)")
    ax0.set_xlabel("Easting (m)")
    ax0.set_ylabel("Northing (m)")
    ax0.set_aspect("equal")

    # ORTHO panel
    ax1 = axes[1]
    extent_ortho = [
        ortho_bounds["left"],
        ortho_bounds["right"],
        ortho_bounds["bottom"],
        ortho_bounds["top"],
    ]
    ax1.imshow(
        ortho_masked,
        extent=extent_ortho,
        origin="upper",
        cmap="gray",
        interpolation="nearest",
    )
    ax1.set_title("HiRISE ORTHO (RED)")
    ax1.set_xlabel("Easting (m)")
    ax1.set_ylabel("Northing (m)")
    ax1.set_aspect("equal")

    fig.suptitle(
        "Spirit landing site / Gusev Crater — raw HiRISE products (downsampled preview)",
        fontsize=12,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Text report
# ---------------------------------------------------------------------------


def format_text_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("HiRISE DATA INSPECTION REPORT")
    lines.append("Spirit landing site stereo pair — Gusev Crater, Mars")
    lines.append("=" * 78)
    lines.append("")

    for key in ("dtm", "ortho"):
        r = payload[key]
        lines.append(f"--- {key.upper()} ---")
        lines.append(f"Filename          : {r['filename']}")
        lines.append(f"Format            : {r['file_format']}")
        lines.append(f"Path              : {r['path']}")
        lines.append(f"File size         : {r['file_size_bytes']:,} bytes")
        lines.append(f"GDAL driver       : {r['gdal_driver']}")
        lines.append(f"Dimensions        : {r['width']} x {r['height']} (W x H)")
        lines.append(f"Bands             : {r['band_count']}")
        lines.append(f"Data type         : {r['dtype']}")
        lines.append(f"Planetary datum   : {r['planetary_datum']}")
        lines.append(f"Projection        : {r['projection']}")
        lines.append(f"Coordinate units  : {r['coordinate_units']}")
        lines.append(f"CRS is Mars       : {r['crs_is_mars']}")
        lines.append(f"Pixel size X/Y    : {r['pixel_size_x']} / {r['pixel_size_y']}")
        lines.append(f"Affine (a,b,c,d,e,f): {r['affine_transform']}")
        lines.append(f"Bounds            : {r['bounds']}")
        lines.append(f"Bounds note       : {r['bounds_crs_note']}")
        lines.append(f"NoData            : {r['nodata']}")
        lines.append(f"NoData sources    : {r['nodata_sources']}")
        lines.append(f"Scale / offset    : {r['scale']} / {r['offset']}")
        st = r["statistics"]
        lines.append(
            f"Stats (valid)     : min={st['minimum']}, max={st['maximum']}, "
            f"mean={st['mean']}, std={st['std']}"
        )
        lines.append(f"Percentiles       : {st['percentiles']}")
        lines.append(
            f"Valid / invalid   : {st['valid_count']:,} ({st['valid_percent']:.4f}%) / "
            f"{st['invalid_count']:,} ({st['invalid_percent']:.4f}%)"
        )
        lines.append(f"CRS WKT           :")
        for wkt_line in (r["crs_wkt"] or "(missing)").splitlines():
            lines.append(f"  {wkt_line}")
        if r["notes"]:
            lines.append("Notes:")
            for n in r["notes"]:
                lines.append(f"  - {n}")
        if st.get("notes"):
            for n in st["notes"]:
                lines.append(f"  - {n}")
        lines.append("")

    cmp_ = payload["comparison"]
    lines.append("--- COMPARISON / ALIGNMENT ---")
    lines.append(f"Same dimensions        : {cmp_['same_dimensions']}")
    lines.append(f"Same resolution        : {cmp_['resolution']['same_resolution']}")
    lines.append(f"Identical affine       : {cmp_['affine']['identical']}")
    lines.append(f"Identical pixel grid   : {cmp_['identical_pixel_grid']}")
    lines.append(f"CRS identical WKT      : {cmp_['crs'].get('identical_wkt')}")
    lines.append(
        f"Compatible Mars CRS    : {cmp_['crs'].get('compatible_mars_projection')}"
    )
    lines.append(f"Spatial overlap        : {cmp_['spatial_overlap']}")
    lines.append(f"Alignment recommendation:")
    rec = cmp_["alignment_recommendation"]
    lines.append(f"  needs_reprojection          : {rec['needs_reprojection']}")
    lines.append(f"  needs_resampling            : {rec['needs_resampling']}")
    lines.append(f"  needs_grid_alignment_to_dtm : {rec['needs_grid_alignment_to_dtm']}")
    lines.append(f"  summary: {rec['summary']}")
    if cmp_["warnings"]:
        lines.append("Warnings:")
        for w in cmp_["warnings"]:
            lines.append(f"  - {w}")
    if cmp_["crs"].get("notes"):
        lines.append("CRS notes:")
        for n in cmp_["crs"]["notes"]:
            lines.append(f"  - {n}")
    lines.append("")
    lines.append(f"Figure : {payload.get('figure_path')}")
    lines.append("=" * 78)
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parents[1]
    default_dtm = repo_root / "data" / "raw" / "DTEEC_001513_1655_001777_1650_U01.IMG"
    default_ortho = (
        repo_root / "data" / "raw" / "PSP_001777_1650_RED_A_01_ORTHO.JP2"
    )
    default_label = (
        repo_root / "data" / "raw" / "PSP_001777_1650_RED_A_01_ORTHO.LBL"
    )
    default_out = repo_root / "outputs"

    p = argparse.ArgumentParser(
        description=(
            "Inspect HiRISE DTM (.IMG) and ORTHO (.JP2) rasters for Mars terrain "
            "preprocessing. Writes JSON/TXT reports and a preview figure. "
            "Does not modify raw inputs."
        )
    )
    p.add_argument("--dtm", type=Path, default=default_dtm, help="Path to HiRISE DTM IMG")
    p.add_argument(
        "--ortho", type=Path, default=default_ortho, help="Path to HiRISE ORTHO JP2"
    )
    p.add_argument(
        "--ortho-label",
        type=Path,
        default=default_label,
        help="Optional detached PDS label for the ORTHO (recommended)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help="Root output directory (reports/ and figures/ created beneath)",
    )
    p.add_argument(
        "--max-preview-dim",
        type=int,
        default=900,
        help="Max dimension for downsampled preview panels",
    )
    p.add_argument(
        "--skip-figure",
        action="store_true",
        help="Skip PNG overview generation",
    )
    p.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging",
    )
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    dtm_path: Path = args.dtm
    ortho_path: Path = args.ortho
    ortho_label: Path = args.ortho_label
    out_root: Path = args.output_dir
    reports_dir = out_root / "reports"
    figures_dir = out_root / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Validate inputs exist; never create/overwrite raw products.
    missing = [p for p in (dtm_path, ortho_path) if not p.is_file()]
    if missing:
        for p in missing:
            logger.error("Required input not found: %s", p)
        logger.error(
            "Place the original HiRISE products under data/raw/ without renaming, "
            "or pass --dtm / --ortho explicitly. Raw files are never modified."
        )
        return 2

    warnings.filterwarnings("ignore", category=UserWarning)

    try:
        logger.info("Reading embedded PDS label from DTM: %s", dtm_path)
        dtm_pds = read_embedded_pds_label(dtm_path)
        logger.info(
            "DTM PRODUCT_ID=%s MAP_SCALE=%s MISSING_CONSTANT=%s",
            dtm_pds.get("PRODUCT_ID"),
            dtm_pds.get("MAP_SCALE"),
            dtm_pds.get("MISSING_CONSTANT"),
        )

        ortho_pds: dict[str, Any] = {}
        ortho_open_path = ortho_path
        if ortho_label.is_file():
            logger.info("Reading detached PDS label: %s", ortho_label)
            ortho_pds = read_detached_pds_label(ortho_label)
            # Opening the LBL lets GDAL apply the PDS map projection (Mars local
            # radius) rather than relying solely on the GeoJP2 UUID box, which can
            # carry a slightly different sphere radius / parameterization.
            ortho_open_path = ortho_label
            logger.info(
                "ORTHO PRODUCT_ID=%s MAP_SCALE=%s CORE_NULL=%s",
                ortho_pds.get("PRODUCT_ID"),
                ortho_pds.get("MAP_SCALE"),
                ortho_pds.get("CORE_NULL"),
            )
        else:
            logger.warning(
                "ORTHO label not found at %s; inspecting JP2 embedded georeferencing only. "
                "Embedded GeoJP2 CRS may differ from the PDS label (Mars radius / "
                "Equirectangular parameters). Geographic conversions may be unreliable.",
                ortho_label,
            )

        logger.info("Inspecting DTM via rasterio/GDAL PDS driver...")
        dtm_report = inspect_raster(dtm_path, role="DTM", pds_keywords=dtm_pds)

        logger.info("Inspecting ORTHO (open=%s)...", ortho_open_path)
        ortho_report = inspect_raster(
            ortho_path,
            role="ORTHO",
            pds_keywords=ortho_pds,
            open_path=ortho_open_path,
        )

        # Also note JP2-native CRS if label was used, for transparency.
        jp2_crs_note = None
        if ortho_open_path != ortho_path:
            with rasterio.open(ortho_path) as jp2_ds:
                j_wkt, _, j_mars, j_warn, j_datum, j_proj, _ = describe_crs(jp2_ds.crs)
                if j_wkt and j_wkt != ortho_report.crs_wkt:
                    jp2_crs_note = {
                        "message": (
                            "JP2 embedded CRS differs from PDS-label CRS used for this report. "
                            "The PDS label CRS is preferred for alignment with the DTM."
                        ),
                        "jp2_crs_wkt": j_wkt,
                        "jp2_planetary_datum": j_datum,
                        "jp2_projection": j_proj,
                        "jp2_crs_is_mars": j_mars,
                        "jp2_warnings": j_warn,
                    }
                    ortho_report.notes.append(jp2_crs_note["message"])

        with rasterio.open(dtm_path) as ds_dtm, rasterio.open(ortho_open_path) as ds_ortho:
            crs_cmp = crs_compatible_mars(ds_dtm.crs, ds_ortho.crs)

        comparison = compare_rasters(dtm_report, ortho_report, crs_cmp)

        figure_path = figures_dir / "raw_data_overview.png"
        if not args.skip_figure:
            # Prefer label-backed ORTHO for consistent projected extents.
            ortho_preview_path = ortho_open_path
            save_overview_figure(
                dtm_path,
                ortho_preview_path,
                figure_path,
                dtm_nodata=[dtm_report.nodata],
                ortho_nodata=[ortho_report.nodata],
                ortho_treat_zero=("CORE_NULL" in (ortho_pds or {}) and str(ortho_pds.get("CORE_NULL")) == "0"),
                dtm_bounds=dtm_report.bounds,
                ortho_bounds=ortho_report.bounds,
            )
        else:
            figure_path = Path("(skipped)")

        payload: dict[str, Any] = {
            "site": {
                "name": "Spirit landing site, Gusev Crater, Mars",
                "stereo_pair": ["PSP_001513_1655", "PSP_001777_1650"],
                "products": [dtm_path.name, ortho_path.name],
            },
            "dtm": asdict(dtm_report),
            "ortho": asdict(ortho_report),
            "jp2_embedded_crs_note": jp2_crs_note,
            "comparison": comparison,
            "figure_path": str(figure_path),
            "constraints_honored": [
                "Original raw files were not modified",
                "No Earth WGS84/EPSG:4326 substitution for missing Mars CRS",
                "Negative DTM elevations were not treated as invalid a priori",
                "No slope/roughness/risk/cost maps generated",
                "No Spirit trajectory, patches, A*, or ML processing",
            ],
        }

        json_path = reports_dir / "data_inspection.json"
        txt_path = reports_dir / "data_inspection.txt"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False, default=str)
        txt = format_text_report(payload)
        txt_path.write_text(txt, encoding="utf-8")

        logger.info("Wrote %s", json_path)
        logger.info("Wrote %s", txt_path)
        if not args.skip_figure:
            logger.info("Wrote %s", figure_path)

        # Console summary
        print(txt)
        if comparison["warnings"]:
            logger.warning("Alignment warnings:")
            for w in comparison["warnings"]:
                logger.warning("  %s", w)
        return 0

    except Exception as exc:  # noqa: BLE001
        logger.exception("Inspection failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
