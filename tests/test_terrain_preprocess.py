"""Synthetic tests for Mars terrain preprocessing kernels.

These tests do not read the HiRISE rasters. They check slope, plane-fit
roughness, nodata behavior, tiled equivalence, ORTHO area averaging, risk,
obstacles, and GeoTIFF grid round-trips.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preprocessing.preprocess_terrain import (  # noqa: E402
    area_average_onto_grid,
    compute_base_cost,
    compute_obstacle,
    compute_risk,
    compute_traversability,
    elevations_from_raw,
    equirectangular_scale_factors,
    hillshade_from_gradients,
    load_config,
    plane_roughness,
    resolve_run_dirs,
    select_ortho_georeferencing,
    slope_and_roughness,
    slope_degrees_from_gradients,
    slope_roughness_tiled,
    stabilize_residual_variance,
    validate_config,
    write_array,
    GridSpec,
    central_gradients,
)

DX = 1.0105412400975
DY = 1.0105412400975
MARS_WKT = (
    'PROJCS["EQUIRECTANGULAR MARS",'
    'GEOGCS["GCS_MARS",DATUM["D_MARS",SPHEROID["MARS_localRadius",3395580,0]],'
    'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Equirectangular"],'
    'PARAMETER["standard_parallel_1",-10],'
    'PARAMETER["central_meridian",175.5],'
    'PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],'
    'UNIT["metre",1]]'
)
JP2_WKT = (
    'PROJCS["Equirectangular MARS",'
    'GEOGCS["GCS_MARS",DATUM["unnamed",SPHEROID["unnamed",3396190,0]],'
    'PRIMEM["Reference_Meridian",0],UNIT["degree",0.0174532925199433]],'
    'PROJECTION["Equirectangular"],'
    'PARAMETER["latitude_of_origin",-10],'
    'PARAMETER["central_meridian",175.5],'
    'PARAMETER["standard_parallel_1",0],'
    'PARAMETER["false_easting",0],'
    'PARAMETER["false_northing",0],'
    'UNIT["metre",1]]'
)


def _nan_close(actual: np.ndarray, expected: np.ndarray, atol: float) -> None:
    both_nan = np.isnan(actual) & np.isnan(expected)
    finite = np.isfinite(actual) & np.isfinite(expected)
    if not np.all(both_nan | finite):
        raise AssertionError("NaN patterns differ")
    if np.any(finite) and not np.allclose(actual[finite], expected[finite], atol=atol, rtol=0):
        diff = np.max(np.abs(actual[finite] - expected[finite]))
        raise AssertionError(f"values differ by {diff}")


def _reference_roughness(elevation: np.ndarray, valid: np.ndarray, dx: float, dy: float, radius: int) -> np.ndarray:
    """Direct least squares on each full window. Independent of the moment kernel."""
    out = np.full(elevation.shape, np.nan, dtype=np.float64)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(-offsets * dy, offsets * dx, indexing="ij")
    design = np.column_stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    height, width = elevation.shape
    for row in range(radius, height - radius):
        for col in range(radius, width - radius):
            block = elevation[row - radius : row + radius + 1, col - radius : col + radius + 1]
            mask = valid[row - radius : row + radius + 1, col - radius : col + radius + 1]
            if not np.all(mask & np.isfinite(block)):
                continue
            coef, *_ = np.linalg.lstsq(design, block.ravel(), rcond=None)
            residual = block.ravel() - design @ coef
            out[row, col] = np.sqrt(np.mean(residual ** 2))
    return out


class TerrainKernelTests(unittest.TestCase):
    def test_flat_plane_slope_and_roughness_are_zero(self) -> None:
        elevation = np.full((18, 16), -1888.5, dtype=np.float64)
        valid = np.ones(elevation.shape, dtype=bool)
        slope, rough, _, _ = slope_and_roughness(elevation, valid, DX, DY, 2, 1e-8, 315, 45)
        interior = (slice(2, -2), slice(2, -2))
        self.assertTrue(np.all(np.isfinite(slope[interior])))
        self.assertTrue(np.all(np.abs(slope[interior]) < 1e-8))
        self.assertTrue(np.all(np.abs(rough[interior]) < 1e-8))
        self.assertTrue(np.all(np.isnan(slope[0, :])))
        self.assertTrue(np.all(np.isnan(rough[0, :])))

    def test_inclined_plane_matches_analytical_slope(self) -> None:
        rows, cols = 20, 17
        col = np.arange(cols)[None, :]
        gradient = 0.2  # metres of elevation per metre east
        elevation = -2000.0 + gradient * col * DX
        valid = np.ones(elevation.shape, dtype=bool)
        slope, rough, _, _ = slope_and_roughness(elevation, valid, DX, DY, 2, 1e-8, 315, 45)
        expected = np.degrees(np.arctan(gradient))
        interior = slope[1:-1, 1:-1]
        self.assertTrue(np.allclose(interior, expected, atol=1e-8))
        self.assertTrue(np.allclose(rough[2:-2, 2:-2], 0.0, atol=1e-8))
        self.assertLess(float(np.nanmin(elevation)), 0.0)

    def test_irregular_surface_has_positive_roughness(self) -> None:
        rng = np.random.default_rng(7)
        elevation = -1900.0 + rng.normal(0.0, 0.35, size=(22, 19))
        valid = np.ones(elevation.shape, dtype=bool)
        _, rough, _, _ = slope_and_roughness(elevation, valid, DX, DY, 2, 1e-8, 315, 45)
        self.assertGreater(float(np.nanmean(rough)), 0.05)

    def test_negative_elevations_are_preserved(self) -> None:
        sentinel = float(np.array([np.uint32(0xFF7FFFFB)]).view(np.float32)[0])
        raw = np.array([[-50.25, sentinel], [np.nan, -1.5]], dtype=np.float32)
        elevation, valid, _ = elevations_from_raw(raw, [sentinel], 1.0, 0.0)
        self.assertTrue(valid[0, 0] and valid[1, 1])
        self.assertFalse(valid[0, 1] or valid[1, 0])
        self.assertAlmostEqual(float(elevation[0, 0]), -50.25, places=5)
        self.assertAlmostEqual(float(elevation[1, 1]), -1.5, places=5)
        self.assertLess(float(elevation[0, 0]), 0.0)
        self.assertTrue(np.isnan(elevation[0, 1]))

    def test_raster_mask_and_all_zero_mask(self) -> None:
        raw = np.array([[-10.0, -11.0], [-12.0, -13.0]], dtype=np.float32)
        partial = np.array([[0, 255], [255, 255]], dtype=np.uint8)
        _, valid, info = elevations_from_raw(raw, [], 1.0, 0.0, mask_band=partial)
        self.assertFalse(valid[0, 0])
        self.assertTrue(valid[0, 1])
        self.assertEqual(info["mask_additional_invalid"], 1)
        ignored, valid_ignored, info_ignored = elevations_from_raw(
            raw, [], 1.0, 0.0, mask_band=np.zeros_like(partial)
        )
        self.assertTrue(np.all(valid_ignored))
        self.assertGreater(info_ignored["mask_ignored_all_zero"], 0)
        self.assertTrue(np.all(np.isfinite(ignored)))

    def test_large_offset_roughness_is_stable(self) -> None:
        rng = np.random.default_rng(11)
        small = rng.normal(0.0, 0.4, size=(21, 18))
        valid = np.ones(small.shape, dtype=bool)
        _, low, _, _ = slope_and_roughness(small, valid, DX, DY, 2, 1e-8, 315, 45)
        _, high, _, _ = slope_and_roughness(small + 1.0e6, valid, DX, DY, 2, 1e-8, 315, 45)
        _, negative, _, _ = slope_and_roughness(small - 100000.0, valid, DX, DY, 2, 1e-8, 315, 45)
        _nan_close(low, high, atol=1e-6)
        _nan_close(low, negative, atol=1e-6)

    def test_nodata_hole_does_not_create_a_slope_spike(self) -> None:
        elevation = np.zeros((14, 15), dtype=np.float64)
        valid = np.ones(elevation.shape, dtype=bool)
        elevation[6, 6] = np.nan
        valid[6, 6] = False
        slope, rough, _, _ = slope_and_roughness(elevation, valid, DX, DY, 2, 1e-8, 315, 45)
        finite = slope[np.isfinite(slope)]
        self.assertTrue(finite.size)
        self.assertLess(float(np.max(np.abs(finite))), 1e-8)
        self.assertTrue(np.isnan(slope[6, 6]))
        self.assertTrue(np.isnan(slope[6, 5]))
        self.assertTrue(np.isnan(slope[6, 7]))
        self.assertTrue(np.isnan(slope[5, 6]))
        self.assertTrue(np.isfinite(slope[6, 8]))
        self.assertTrue(np.isnan(rough[6, 8]))
        self.assertTrue(np.isfinite(rough[6, 9]))
        self.assertLess(abs(float(rough[6, 9])), 1e-8)

    def test_tiled_processing_matches_full_array(self) -> None:
        rng = np.random.default_rng(3)
        elevation = -150000.0 + rng.normal(0.0, 0.5, size=(37, 29))
        elevation += 0.05 * np.arange(elevation.shape[1])[None, :]
        valid = np.ones(elevation.shape, dtype=bool)
        elevation[10:13, 8:11] = np.nan
        valid[10:13, 8:11] = False
        full = slope_and_roughness(elevation, valid, DX, DY, 2, 1e-8, 315, 45)
        tiled = slope_roughness_tiled(
            elevation, valid, DX, DY, 2, 1e-8, tile_size=8, azimuth_deg=315, altitude_deg=45
        )
        for actual, expected in zip(tiled[:3], full[:3]):
            _nan_close(actual, expected, atol=1e-6)

    def test_plane_fit_matches_direct_least_squares(self) -> None:
        rng = np.random.default_rng(19)
        elevation = -1900.0 + rng.normal(size=(16, 15))
        elevation += 0.15 * np.arange(elevation.shape[0])[:, None]
        valid = np.ones(elevation.shape, dtype=bool)
        elevation[8, 7] = np.nan
        valid[8, 7] = False
        got, _ = plane_roughness(elevation, valid, DX, DY, 2, 1e-8)
        expected = _reference_roughness(elevation, valid, DX, DY, 2)
        _nan_close(got, expected, atol=1e-8)
        got3, _ = plane_roughness(elevation, valid, DX, DY, 1, 1e-8)
        expected3 = _reference_roughness(elevation, valid, DX, DY, 1)
        _nan_close(got3, expected3, atol=1e-8)

    def test_negative_variance_clamp_is_not_silent_for_large_errors(self) -> None:
        variance = np.array([-1e-12, -1e-3, 0.25, np.nan])
        out, clamped, rejected = stabilize_residual_variance(variance, 1e-8)
        self.assertEqual(clamped, 1)
        self.assertEqual(rejected, 1)
        self.assertEqual(out[0], 0.0)
        self.assertTrue(np.isnan(out[1]))
        self.assertAlmostEqual(out[2], 0.25)

    def test_hillshade_respects_north_and_illumination(self) -> None:
        rows, cols = 15, 15
        theta = np.radians(18.0)
        # Downhill toward the east.
        east_face = -np.arange(cols)[None, :] * DX * np.tan(theta) * np.ones((rows, 1))
        zx, zy = central_gradients(east_face, DX, DY)
        from_east = hillshade_from_gradients(zx, zy, azimuth_deg=90, altitude_deg=45)
        from_west = hillshade_from_gradients(zx, zy, azimuth_deg=270, altitude_deg=45)
        self.assertGreater(float(np.nanmean(from_east)), float(np.nanmean(from_west)) + 0.2)
        # Downhill toward the south: row increases, elevation decreases.
        south_face = -np.arange(rows)[:, None] * DY * np.tan(theta) * np.ones((1, cols))
        zx_s, zy_s = central_gradients(south_face, DX, DY)
        from_south = hillshade_from_gradients(zx_s, zy_s, azimuth_deg=180, altitude_deg=45)
        from_north = hillshade_from_gradients(zx_s, zy_s, azimuth_deg=0, altitude_deg=45)
        self.assertGreater(float(np.nanmean(from_south)), float(np.nanmean(from_north)) + 0.2)
        flat = np.full((12, 12), -42.0)
        zx_f, zy_f = central_gradients(flat, DX, DY)
        shade = hillshade_from_gradients(zx_f, zy_f, 315, 45)
        self.assertTrue(np.allclose(shade[1:-1, 1:-1], np.sin(np.radians(45)), atol=1e-8))

    def test_equirectangular_easting_scale_is_documented_not_applied(self) -> None:
        scales = equirectangular_scale_factors(-14.585, -10.0)
        self.assertAlmostEqual(scales["northing_map_over_ground"], 1.0)
        self.assertGreater(scales["easting_map_over_ground"], 1.01)
        self.assertLess(scales["easting_map_over_ground"], 1.03)


class OrthoAndPlanningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.crs = CRS.from_wkt(MARS_WKT)

    def test_ortho_alignment_uses_offset_and_ignores_nodata(self) -> None:
        dst_transform = Affine(4.0, 0.0, 100.0, 0.0, -4.0, 200.0)
        src_transform = Affine(1.0, 0.0, 104.0, 0.0, -1.0, 196.0)
        source = np.zeros((16, 16), dtype=np.float64)
        valid = np.zeros((16, 16), dtype=bool)
        block = np.arange(1, 17, dtype=np.float64).reshape(4, 4)
        source[0:4, 0:4] = block
        valid[0:4, 0:4] = True
        values, mask, _ = area_average_onto_grid(
            source,
            valid,
            src_transform,
            self.crs,
            (6, 6),
            dst_transform,
            self.crs,
            min_valid_fraction=0.01,
        )
        self.assertAlmostEqual(float(values[1, 1]), float(block.mean()), places=4)
        self.assertEqual(int(mask[1, 1]), 1)
        self.assertEqual(int(mask[0, 0]), 0)
        self.assertEqual(int(mask[1, 0]), 0)
        self.assertEqual(int(mask[0, 1]), 0)
        self.assertTrue(np.isnan(values[0, 0]))

        # Half of the 4x4 block is NoData. The average must not be diluted by zeros.
        valid2 = np.zeros_like(valid)
        valid2[0:4, 0:2] = True
        source2 = np.zeros_like(source)
        source2[0:4, 0:2] = 10.0
        source2[0:4, 2:4] = 99.0  # invalid, must be ignored even though the value is large
        values2, mask2, _ = area_average_onto_grid(
            source2, valid2, src_transform, self.crs, (6, 6), dst_transform, self.crs, 0.01
        )
        self.assertAlmostEqual(float(values2[1, 1]), 10.0, places=4)
        self.assertEqual(int(mask2[1, 1]), 1)

        # A constant field on the shifted grid lands on coarse pixels (1:3, 1:3), not (0, 0).
        source3 = np.full((16, 16), 40.0)
        valid3 = np.zeros((16, 16), dtype=bool)
        valid3[0:8, 0:8] = True
        values3, mask3, _ = area_average_onto_grid(
            source3, valid3, src_transform, self.crs, (6, 6), dst_transform, self.crs, 0.01
        )
        self.assertTrue(np.allclose(values3[1:3, 1:3], 40.0, atol=1e-4))
        self.assertEqual(int(mask3[0, 0]), 0)
        self.assertTrue(np.all(mask3[1:3, 1:3] == 1))

    def test_jp2_crs_is_not_selected(self) -> None:
        pds = CRS.from_wkt(MARS_WKT)
        jp2 = CRS.from_wkt(JP2_WKT)
        decision = select_ortho_georeferencing(
            pds,
            Affine(0.25, 0, 1, 0, -0.25, 2),
            8,
            8,
            jp2,
            Affine(0.25, 0, 0, 0, -0.25, 0),
            8,
            8,
        )
        self.assertEqual(decision["used"], "pds_detached_label")
        self.assertTrue(decision["wkt_differs"])
        self.assertEqual(decision["ignored"], "jp2_embedded_crs")
        self.assertAlmostEqual(decision["pds"]["parameters"]["radius_m"], 3395580.0)
        self.assertAlmostEqual(decision["jp2_embedded"]["parameters"]["radius_m"], 3396190.0)
        self.assertAlmostEqual(decision["pds"]["parameters"]["standard_parallel_deg"], -10.0)
        self.assertAlmostEqual(decision["jp2_embedded"]["parameters"]["standard_parallel_deg"], 0.0)

    def test_risk_traversability_and_obstacle_logic(self) -> None:
        slope = np.array([0.0, 12.5, 25.0, 40.0, np.nan], dtype=np.float64)
        rough = np.array([0.0, 0.0, 0.25, 0.5, 0.1], dtype=np.float64)
        risk = compute_risk(slope, rough, 25.0, 0.5, 0.6, 0.4)
        self.assertAlmostEqual(float(risk[0]), 0.0)
        self.assertAlmostEqual(float(risk[1]), 0.6 * 0.5)
        self.assertAlmostEqual(float(risk[2]), 0.6 * 1.0 + 0.4 * 0.5)
        self.assertAlmostEqual(float(risk[3]), 1.0)
        self.assertTrue(np.isnan(risk[4]))
        self.assertTrue(np.all((risk[np.isfinite(risk)] >= 0.0) & (risk[np.isfinite(risk)] <= 1.0)))

        # A high neighbor must not rescale the low pixel (no local min-max).
        paired = compute_risk(
            np.array([12.5, 80.0]),
            np.array([0.0, 0.0]),
            25.0,
            0.5,
            0.6,
            0.4,
        )
        self.assertAlmostEqual(float(paired[0]), float(risk[1]))

        elev_valid = np.array([False, True, True, True, True])
        feature_valid = np.array([False, True, True, True, False])
        # Pixel 4 has a finite roughness in the array but features are invalid.
        slope_for_mask = np.array([0.0, 12.5, 25.0, 10.0, np.nan])
        rough_for_mask = np.array([0.0, 0.1, 0.1, 0.5, np.nan])
        blocked, counts = compute_obstacle(
            elev_valid, feature_valid, slope_for_mask, rough_for_mask, 25.0, 0.5
        )
        self.assertEqual(blocked.tolist(), [1, 0, 1, 1, 1])
        self.assertEqual(counts["missing_elevation"], 1)
        self.assertEqual(counts["invalid_derived_features"], 1)
        self.assertEqual(counts["excessive_slope"], 1)
        self.assertEqual(counts["excessive_roughness"], 1)
        self.assertEqual(counts["free_total"], 1)
        self.assertEqual(
            counts["missing_elevation"]
            + counts["invalid_derived_features"]
            + counts["combined_geometric"]
            + counts["free_total"],
            counts["raster_pixels"],
        )
        # Equality at the threshold blocks the cell.
        on_threshold, _ = compute_obstacle(
            np.array([True]),
            np.array([True]),
            np.array([25.0]),
            np.array([0.1]),
            25.0,
            0.5,
        )
        self.assertEqual(int(on_threshold[0]), 1)
        below, _ = compute_obstacle(
            np.array([True]),
            np.array([True]),
            np.array([24.999]),
            np.array([0.499]),
            25.0,
            0.5,
        )
        self.assertEqual(int(below[0]), 0)

        traversability = compute_traversability(risk, blocked)
        self.assertAlmostEqual(float(traversability[1]), 1.0 - float(risk[1]))
        self.assertEqual(float(traversability[0]), 0.0)
        self.assertEqual(float(traversability[2]), 0.0)
        base = compute_base_cost(risk, blocked, alpha=5.0)
        self.assertAlmostEqual(float(base[1]), 1.0 + 5.0 * float(risk[1]))
        self.assertTrue(np.all(np.isnan(base[blocked == 1])))
        self.assertGreaterEqual(float(base[1]), 1.0)
        self.assertLessEqual(float(base[1]), 1.0 + 5.0)

    def test_output_grid_roundtrip_and_run_directory(self) -> None:
        crs = self.crs
        transform = Affine(DX, 0.0, -3394.4080254874016, 0.0, -DY, -858887.2951135475)
        grid = GridSpec(width=12, height=10, transform=transform, crs=crs, crs_wkt=crs.to_wkt())
        values = np.full((10, 12), -1910.5, dtype=np.float32)
        values[0, 0] = np.nan
        path = Path(self.id().replace(".", "_") + "_elevation.tif")
        # Keep the file inside the workspace tmp area via the test's cwd if needed.
        out = ROOT / "outputs" / "test_tmp" / "roundtrip.tif"
        try:
            write_array(out, values, grid, float("nan"), {"units": "m"})
            import rasterio

            with rasterio.open(out) as ds:
                self.assertEqual((ds.width, ds.height), (12, 10))
                self.assertAlmostEqual(ds.transform.a, DX, places=8)
                self.assertAlmostEqual(ds.transform.e, -DY, places=8)
                self.assertAlmostEqual(ds.transform.c, transform.c, places=6)
                self.assertAlmostEqual(ds.transform.f, transform.f, places=6)
                params_radius = 3395580.0
                wkt = ds.crs.to_wkt()
                self.assertIn("3395580", wkt)
                self.assertIn("D_MARS", wkt)
                self.assertNotIn("WGS", wkt.upper())
                back = ds.read(1)
                self.assertTrue(np.isnan(back[0, 0]))
                self.assertAlmostEqual(float(back[1, 1]), -1910.5, places=4)
                self.assertAlmostEqual(params_radius, 3395580.0)
        finally:
            if out.exists():
                out.unlink()

        cfg = load_config(ROOT / "configs" / "terrain.yaml")
        full_out, figures, reports = resolve_run_dirs(cfg, None)
        self.assertEqual(full_out, cfg.processed_dir.resolve())
        self.assertEqual(figures, cfg.figures_dir)
        self.assertEqual(reports, cfg.reports_dir)
        override = ROOT / "outputs" / "test_tmp" / "processed_override"
        forced = resolve_run_dirs(cfg, override)
        self.assertEqual(forced[0], override.resolve())
        self.assertEqual(forced[1], override.resolve() / "figures")
        self.assertEqual(forced[2], override.resolve() / "reports")

        cfg.slope_weight = 2.0
        with self.assertRaises(ValueError):
            validate_config(cfg)


class SlopeFormulaTests(unittest.TestCase):
    def test_slope_formula_on_known_gradients(self) -> None:
        zx = np.array([[np.nan, np.nan], [0.0, 1.0]])
        zy = np.array([[np.nan, np.nan], [0.0, 0.0]])
        slope = slope_degrees_from_gradients(zx, zy)
        self.assertTrue(np.isnan(slope[0, 0]))
        self.assertAlmostEqual(float(slope[1, 0]), 0.0)
        self.assertAlmostEqual(float(slope[1, 1]), 45.0)


if __name__ == "__main__":
    unittest.main()
