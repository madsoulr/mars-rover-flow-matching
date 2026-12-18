"""Synthetic tests for terrain patch extraction.

These tests do not read the full HiRISE rasters and do not recompute terrain.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from preprocessing.generate_patches import (
    ARRAY_SCHEMA,
    load_patch_npz,
    pack_patch_npz,
    refuse_completed_archive,
    terminal_origin_gaps,
    CONNECTIVITY_4,
    PATCH_LAYERS,
    PatchConfig,
    apply_difficulty,
    apply_split,
    assign_split,
    candidate_origins,
    contains_pit,
    difficulty_thresholds,
    free_component_stats,
    iter_windows,
    load_config,
    measure_window,
    shared_pixels_across_splits,
    uncompressed_patch_bytes,
    validate_bands,
    _window_georeference,
    assert_output_is_not_processed_terrain,
)


def _bands():
    return (
        {"split": "train", "row_start": 0, "row_end": 800},
        {"split": "buffer", "row_start": 800, "row_end": 1056},
        {"split": "val", "row_start": 1056, "row_end": 1600},
        {"split": "buffer", "row_start": 1600, "row_end": 1856},
        {"split": "test", "row_start": 1856, "row_end": 2400},
    )


def _config(root: Path | None = None) -> PatchConfig:
    root = root or Path(".")
    return PatchConfig(
        terrain_version="1.0",
        processed_dir=root / "processed",
        terrain_config=root / "terrain.yaml",
        terrain_metadata=root / "metadata.json",
        patch_size=64,
        stride=32,
        stated_candidate_windows=10,
        minimum_elevation_valid_ratio=0.95,
        minimum_feature_valid_ratio=0.95,
        minimum_free_space_ratio=0.50,
        minimum_largest_component_ratio=0.50,
        connectivity=4,
        seed=42,
        buffer_pixels=256,
        bands=_bands(),
        pit_row=100,
        pit_cols=(40, 41),
        reports_dir=root / "reports",
        figures_dir=root / "figures",
        dataset_dir=root / "dataset",
        limitations=("kept as documented",),
    )


def _layers(size: int = 64, *, valid: float = 1.0, feature: float = 1.0, free: float = 1.0,
            slope: float = 3.0, roughness: float = 0.02, risk: float = 0.1,
            elevation: float = -1900.0, split_free: bool = False) -> dict[str, np.ndarray]:
    valid_mask = np.ones((size, size), dtype=np.uint8)
    feature_mask = np.ones((size, size), dtype=np.uint8)
    obstacle = np.zeros((size, size), dtype=np.uint8)
    n_invalid = int(round((1.0 - valid) * size * size))
    n_weak_feature = int(round((valid - feature) * size * size))
    n_blocked = int(round((1.0 - free) * size * size))
    valid_mask.ravel()[:n_invalid] = 0
    feature_mask.ravel()[: n_invalid + max(n_weak_feature, 0)] = 0
    if split_free:
        obstacle[:] = 1
        obstacle[:, : size // 2] = 0
        obstacle[:, size // 2] = 1
    else:
        obstacle.ravel()[:n_blocked] = 1
    slope_arr = np.full((size, size), slope, dtype=np.float32)
    rough_arr = np.full((size, size), roughness, dtype=np.float32)
    risk_arr = np.full((size, size), risk, dtype=np.float32)
    elev = np.full((size, size), elevation, dtype=np.float32)
    elev[valid_mask == 0] = np.nan
    slope_arr[feature_mask == 0] = np.nan
    rough_arr[feature_mask == 0] = np.nan
    risk_arr[feature_mask == 0] = np.nan
    return {
        "valid_mask.tif": valid_mask,
        "feature_valid_mask.tif": feature_mask,
        "obstacle_mask.tif": obstacle,
        "elevation.tif": elev,
        "slope.tif": slope_arr,
        "roughness.tif": rough_arr,
        "risk.tif": risk_arr,
    }


class GeometryTests(unittest.TestCase):
    def test_full_raster_grid_covers_edges_without_padding(self) -> None:
        rows = candidate_origins(10847, 256, 128)
        cols = candidate_origins(6524, 256, 128)
        self.assertEqual(len(cols), 50)
        self.assertEqual(len(rows), 84)
        self.assertEqual(len(cols) * len(rows), 4200)
        self.assertEqual(cols[0], 0)
        self.assertEqual(rows[0], 0)
        self.assertEqual(cols[-1] + 256, 6524)
        self.assertEqual(rows[-1] + 256, 10847)
        self.assertTrue(all(0 <= origin and origin + 256 <= 6524 for origin in cols))
        self.assertEqual(cols[1] - cols[0], 128)
        windows = iter_windows(10847, 6524, 256, 128)
        self.assertEqual(len(windows), 4200)
        self.assertEqual(len(windows), len(set(windows)))

    def test_real_config_bands_cover_the_dtm_with_a_256_pixel_buffer(self) -> None:
        cfg = load_config(Path("configs/patches.yaml"))
        validate_bands(cfg.bands, 10847, cfg.buffer_pixels)
        self.assertEqual(cfg.patch_size, 256)
        self.assertEqual(cfg.stride, 128)
        self.assertEqual(cfg.overlap_pixels, 128)
        self.assertEqual(cfg.seed, 42)
        content = [band for band in cfg.bands if band["split"] != "buffer"]
        heights = {name: 0 for name in ("train", "val", "test")}
        for band in content:
            heights[band["split"]] += band["row_end"] - band["row_start"]
        total = sum(heights.values())
        self.assertAlmostEqual(heights["train"] / total, 0.70, places=2)
        self.assertAlmostEqual(heights["val"] / total, 0.15, places=2)
        self.assertAlmostEqual(heights["test"] / total, 0.15, places=2)

    def test_split_assignment_rejects_patches_that_enter_the_buffer(self) -> None:
        bands = _bands()
        self.assertEqual(assign_split(0, 64, bands), "train")
        self.assertIsNone(assign_split(750, 64, bands))
        self.assertEqual(assign_split(1100, 64, bands), "val")
        self.assertEqual(assign_split(1900, 64, bands), "test")
        records = []
        for row, split in ((0, "train"), (32, "train"), (1100, "val"), (1900, "test")):
            records.append({"row": row, "col": 0, "quality_pass": True, "split": None, "accepted": False})
        cfg = _config()
        apply_split(records, cfg)
        self.assertEqual(shared_pixels_across_splits(records, 64), 0)
        train = [record for record in records if record["split"] == "train"]
        self.assertEqual(len(train), 2)
        self.assertTrue(train[0]["row"] + 64 > train[1]["row"])


class AcceptanceTests(unittest.TestCase):
    def test_open_terrain_with_no_obstacles_is_accepted(self) -> None:
        cfg = _config()
        record = measure_window(_layers(), cfg, 0, 0)
        self.assertTrue(record["quality_pass"])
        self.assertEqual(record["rejection_reasons"], [])
        self.assertEqual(record["n_free_components"], 1)
        self.assertAlmostEqual(record["largest_component_ratio"], 1.0)
        self.assertAlmostEqual(record["free_space_ratio"], 1.0)
        self.assertLess(record["slope_mean_deg"], 5.0)

    def test_ratios_reject_without_using_obstacle_density(self) -> None:
        cfg = _config()
        low_valid = measure_window(_layers(valid=0.90, feature=0.90, free=0.90), cfg, 0, 0)
        self.assertIn("elevation_valid_ratio", low_valid["rejection_reasons"])
        self.assertIn("feature_valid_ratio", low_valid["rejection_reasons"])
        blocked = measure_window(_layers(free=0.40), cfg, 0, 0)
        self.assertIn("free_space_ratio", blocked["rejection_reasons"])
        self.assertNotIn("obstacle_density", blocked["rejection_reasons"])

    def test_disconnected_free_space_fails_the_component_ratio(self) -> None:
        free = np.zeros((32, 32), dtype=bool)
        free[:, :8] = True
        free[:, 16:24] = True
        ratio, count, largest = free_component_stats(free)
        self.assertEqual(count, 2)
        self.assertAlmostEqual(ratio, 0.5)
        self.assertEqual(largest, 32 * 8)
        self.assertEqual(int(CONNECTIVITY_4.sum()), 5)
        layers = _layers(size=32)
        layers["obstacle_mask.tif"][:] = 1
        layers["obstacle_mask.tif"][:, 0:5] = 0
        layers["obstacle_mask.tif"][:, 8:13] = 0
        layers["obstacle_mask.tif"][:, 16:22] = 0
        record = measure_window(layers, _config(), 0, 0)
        self.assertEqual(record["n_free_components"], 3)
        self.assertAlmostEqual(record["free_space_ratio"], 0.5)
        self.assertLess(record["largest_component_ratio"], 0.5)
        self.assertFalse(record["quality_pass"])
        self.assertIn("largest_component_ratio", record["rejection_reasons"])
        self.assertNotIn("free_space_ratio", record["rejection_reasons"])

    def test_negative_elevation_and_heterogeneous_risk_are_described(self) -> None:
        cfg = _config()
        layers = _layers(elevation=-1930.0, slope=8.0, roughness=0.04, risk=0.2)
        layers["elevation.tif"][:32, :] -= 20.0
        layers["risk.tif"][:32, :] = 0.05
        layers["risk.tif"][32:, :] = 0.55
        record = measure_window(layers, cfg, 0, 0)
        self.assertLess(record["elevation_mean_m"], 0.0)
        self.assertGreater(record["elevation_range_m"], 15.0)
        self.assertGreater(record["risk_contrast"], 0.2)
        self.assertTrue(record["quality_pass"])

    def test_pit_flag_does_not_reject_the_patch(self) -> None:
        self.assertTrue(contains_pit(8000, 3400, 256, 8104, (3567, 3568)))
        self.assertFalse(contains_pit(8200, 3400, 256, 8104, (3567, 3568)))
        cfg = _config()
        record = measure_window(_layers(), cfg, 80, 20)
        self.assertTrue(record["contains_extreme_pit"])
        self.assertTrue(record["quality_pass"])


class SplitAndDifficultyTests(unittest.TestCase):
    def _accepted(self) -> list[dict]:
        records = []
        contrasts = {"train": [0.02, 0.05, 0.08, 0.12, 0.20, 0.30],
                     "val": [0.04, 0.18],
                     "test": [0.03, 0.25]}
        row = {"train": 0, "val": 1100, "test": 1900}
        for split, values in contrasts.items():
            for index, contrast in enumerate(values):
                records.append({
                    "row": row[split],
                    "col": index * 64,
                    "quality_pass": True,
                    "accepted": True,
                    "split": split,
                    "risk_contrast": contrast,
                    "slope_mean_deg": contrast * 10,
                    "slope_p95_deg": contrast * 20,
                    "elevation_range_m": 5.0 + contrast,
                    "risk_mean": contrast,
                    "contains_extreme_pit": split == "test" and index == 0,
                })
        return records

    def test_thresholds_come_from_train_and_apply_unchanged(self) -> None:
        records = self._accepted()
        thresholds = difficulty_thresholds(records)
        apply_difficulty(records, thresholds)
        train = [record["difficulty_class"] for record in records if record["split"] == "train"]
        self.assertIn("low_contrast", train)
        self.assertIn("high_contrast", train)
        frozen = dict(thresholds)
        apply_difficulty(records, frozen)
        self.assertEqual(thresholds, frozen)
        test_high = [record for record in records if record["split"] == "test" and record["risk_contrast"] == 0.25]
        self.assertEqual(test_high[0]["difficulty_class"], "high_contrast")

    def test_storage_estimate_counts_every_cropped_layer(self) -> None:
        per_pixel = sum(
            4 if "mask" not in name and name != "obstacle_mask.tif" else 1
            for name in PATCH_LAYERS
        )
        self.assertEqual(uncompressed_patch_bytes(256), 256 * 256 * per_pixel)
        self.assertGreater(uncompressed_patch_bytes(256) * 1000, 2 * 1024 ** 3)


class CropTests(unittest.TestCase):
    def test_window_crop_keeps_values_crs_and_transform(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            processed = root / "processed"
            processed.mkdir()
            transform = Affine(1.0105412400975, 0.0, -3394.4, 0.0, -1.0105412400975, -858887.3)
            profile = {
                "driver": "GTiff",
                "width": 96,
                "height": 96,
                "count": 1,
                "dtype": "float32",
                "crs": rasterio.crs.CRS.from_wkt(
                    'PROJCS["EQUIRECTANGULAR MARS",GEOGCS["GCS_MARS",DATUM["D_MARS",'
                    'SPHEROID["MARS_localRadius",3395580,0]],PRIMEM["Reference_Meridian",0],'
                    'UNIT["degree",0.0174532925199433]],PROJECTION["Equirectangular"],'
                    'PARAMETER["standard_parallel_1",-10],PARAMETER["central_meridian",175.5],'
                    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]'
                ),
                "transform": transform,
                "nodata": np.nan,
            }
            values = np.arange(96 * 96, dtype=np.float32).reshape(96, 96)
            values[0, 0] = -12.5
            for name in PATCH_LAYERS:
                array = values if "mask" not in name and name != "obstacle_mask.tif" else np.ones((96, 96), dtype=np.uint8)
                band_profile = dict(profile)
                if array.dtype == np.uint8:
                    band_profile["dtype"] = "uint8"
                    band_profile["nodata"] = None
                with rasterio.open(processed / name, "w", **band_profile) as dataset:
                    dataset.write(array, 1)
            with rasterio.open(processed / "elevation.tif") as dataset:
                window = rasterio.windows.Window(24, 16, 32, 32)
                cropped = dataset.read(1, window=window)
                self.assertEqual(cropped.shape, (32, 32))
                self.assertTrue(np.array_equal(cropped, values[16:48, 24:56]))
                self.assertAlmostEqual(float(cropped[0, 0]), float(values[16, 24]))
                expected = rasterio.windows.transform(window, transform)
                self.assertEqual(tuple(dataset.window_transform(window)), tuple(expected))
                georef = _window_georeference(dataset, 16, 24, 32)
                self.assertEqual(georef["transform"][:6], [expected.a, expected.b, expected.c, expected.d, expected.e, expected.f])
                self.assertIn("3395580", dataset.crs.to_wkt())
            with self.assertRaises(ValueError):
                assert_output_is_not_processed_terrain(processed / "elevation.tif", processed)


class ArchiveTests(unittest.TestCase):
    def test_npz_roundtrip_keeps_nan_masks_and_refuses_pickle(self) -> None:
        elevation = np.full((8, 8), -1900.0, dtype=np.float32)
        elevation[0, 0] = np.nan
        obstacle = np.zeros((8, 8), dtype=np.uint8)
        obstacle[1, 1] = 1
        arrays = {
            "elevation": elevation,
            "obstacle_mask": obstacle,
        }
        metadata = {"patch_id": "r00000_c00000", "split": "train", "row": 0, "col": 0}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train" / "r00000_c00000.npz"
            pack_patch_npz(path, arrays, metadata)
            loaded, meta = load_patch_npz(path)
            self.assertEqual(meta["patch_id"], "r00000_c00000")
            self.assertTrue(np.isnan(loaded["elevation"][0, 0]))
            self.assertEqual(loaded["elevation"].dtype, np.float32)
            self.assertEqual(loaded["obstacle_mask"].dtype, np.uint8)
            self.assertEqual(int(loaded["obstacle_mask"][1, 1]), 1)
            with np.load(path, allow_pickle=False) as archive:
                self.assertIn("metadata_json", archive.files)
        self.assertEqual(ARRAY_SCHEMA["elevation"]["nodata"], "NaN")
        self.assertEqual(ARRAY_SCHEMA["obstacle_mask"]["nodata"], "none")

    def test_terminal_edge_gap_is_smaller_than_the_nominal_stride(self) -> None:
        records = [{"row": row, "col": col} for row in (0, 128, 223) for col in (0, 128)]
        gaps = terminal_origin_gaps(records, patch=256, stride=128)
        self.assertEqual(gaps["exceptions"][0]["gap_pixels"], 95)
        self.assertGreater(gaps["exceptions"][0]["overlap_pixels"], 128)

    def test_completed_manifest_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(
                json.dumps({"dataset_version": "1.0", "status": "complete"}),
                encoding="utf-8",
            )
            with self.assertRaises(FileExistsError):
                refuse_completed_archive(root)


if __name__ == "__main__":
    unittest.main()
