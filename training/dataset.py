"""Terrain-and-trajectory samples for conditional flow matching.

Terrain channels, in order:

1. Relative elevation. Subtract the mean of feature-valid elevations on that
   patch, then apply the training-set mean and standard deviation of those
   relative values.
2. Slope, z-scored with training-set feature-valid statistics. Degrees.
3. Plane-fitting roughness, z-scored the same way. Metres.
4. Risk, left in [0, 1]. Non-finite and feature-invalid cells are 0.
5. Obstacle mask, 0 free and 1 blocked.
6. Feature-valid mask, 0 invalid and 1 valid.

Invalid continuous cells are filled with 0 after scaling. That fill is the
z-score of the training mean, not a per-patch minimum or maximum. Risk is not
min-max normalized. NPZ archives are opened with allow_pickle=False.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict, namedtuple
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from planning.patch_loader import load_index as load_terrain_index
from planning.trajectory_dataset import select_training_patches
from planning.trajectory_processing import log_preference
from training.runtime import physical_memory_bytes, read_json

CHANNEL_NAMES = (
    "relative_elevation",
    "slope",
    "roughness",
    "risk",
    "obstacle_mask",
    "feature_valid_mask",
)

Sample = namedtuple(
    "Sample",
    (
        "split",
        "patch_id",
        "pair_id",
        "pair_index",
        "beta_index",
        "beta",
        "preference_log",
        "distance_category",
        "difficulty_class",
    ),
)


def _mean_std(total: float, total_sq: float, count: int) -> tuple[float, float]:
    if count <= 1:
        raise RuntimeError("normalization needs more than one valid pixel")
    mean = total / float(count)
    variance = max(total_sq / float(count) - mean * mean, 0.0)
    std = math.sqrt(variance)
    if not math.isfinite(std) or std < 1e-8:
        raise RuntimeError("normalization standard deviation is not usable")
    return float(mean), float(std)


def normalize_terrain(
    elevation: np.ndarray,
    slope: np.ndarray,
    roughness: np.ndarray,
    risk: np.ndarray,
    obstacle: np.ndarray,
    feature_valid: np.ndarray,
    stats: dict[str, Any],
) -> np.ndarray:
    """Return float32 [6, H, W] with no NaN or infinity."""
    valid = np.asarray(feature_valid) == 1
    elevation64 = np.asarray(elevation, dtype=np.float64)
    finite_elevation = valid & np.isfinite(elevation64)
    if not np.any(finite_elevation):
        patch_mean = 0.0
    else:
        patch_mean = float(elevation64[finite_elevation].mean())
    relative = elevation64 - patch_mean
    elevation_out = (relative - float(stats["elevation_relative_mean"])) / float(stats["elevation_relative_std"])
    slope_out = (np.asarray(slope, dtype=np.float64) - float(stats["slope_mean"])) / float(stats["slope_std"])
    roughness_out = (np.asarray(roughness, dtype=np.float64) - float(stats["roughness_mean"])) / float(stats["roughness_std"])
    continuous = [elevation_out, slope_out, roughness_out]
    filled = []
    for values in continuous:
        output = np.zeros(values.shape, dtype=np.float32)
        usable = valid & np.isfinite(values)
        output[usable] = values[usable].astype(np.float32)
        filled.append(output)
    risk_out = np.zeros(risk.shape, dtype=np.float32)
    risk64 = np.asarray(risk, dtype=np.float64)
    usable_risk = valid & np.isfinite(risk64)
    risk_out[usable_risk] = risk64[usable_risk].astype(np.float32)
    obstacle_out = (np.asarray(obstacle) == 1).astype(np.float32)
    valid_out = valid.astype(np.float32)
    stacked = np.stack([*filled, risk_out, obstacle_out, valid_out], axis=0)
    if not np.isfinite(stacked).all():
        raise RuntimeError("normalized terrain contains a non-finite value")
    return stacked


def training_patch_digest(records: Iterable[dict[str, Any]]) -> tuple[str, list[str]]:
    identifiers = sorted(record["patch_id"] for record in records if record.get("split") == "train")
    digest = hashlib.sha256("\n".join(identifiers).encode("utf-8")).hexdigest()
    return digest, identifiers


def fit_normalization(terrain_dir: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and standard deviation on training patches only."""
    digest, identifiers = training_patch_digest(records)
    totals = {name: 0.0 for name in ("elevation", "slope", "roughness")}
    squares = {name: 0.0 for name in ("elevation", "slope", "roughness")}
    counts = {name: 0 for name in ("elevation", "slope", "roughness")}
    for index, patch_id in enumerate(identifiers):
        path = terrain_dir / "train" / f"{patch_id}.npz"
        with np.load(path, allow_pickle=False) as archive:
            valid = archive["feature_valid_mask"] == 1
            elevation = np.asarray(archive["elevation"], dtype=np.float64)
            finite = valid & np.isfinite(elevation)
            if np.any(finite):
                relative = elevation[finite] - float(elevation[finite].mean())
                totals["elevation"] += float(relative.sum())
                squares["elevation"] += float(np.square(relative).sum())
                counts["elevation"] += int(relative.size)
            for name in ("slope", "roughness"):
                values = np.asarray(archive[name], dtype=np.float64)
                usable = valid & np.isfinite(values)
                if np.any(usable):
                    totals[name] += float(values[usable].sum())
                    squares[name] += float(np.square(values[usable]).sum())
                    counts[name] += int(usable.sum())
        if index % 200 == 0:
            print(f"normalization {index + 1}/{len(identifiers)}", flush=True)
    elevation_mean, elevation_std = _mean_std(totals["elevation"], squares["elevation"], counts["elevation"])
    slope_mean, slope_std = _mean_std(totals["slope"], squares["slope"], counts["slope"])
    roughness_mean, roughness_std = _mean_std(totals["roughness"], squares["roughness"], counts["roughness"])
    return {
        "elevation_relative_mean": elevation_mean,
        "elevation_relative_std": elevation_std,
        "slope_mean": slope_mean,
        "slope_std": slope_std,
        "roughness_mean": roughness_mean,
        "roughness_std": roughness_std,
        "risk": "identity on feature-valid finite cells; non-finite and invalid cells are 0",
        "invalid_continuous_fill": 0.0,
        "channels": list(CHANNEL_NAMES),
        "training_patch_count": len(identifiers),
        "training_patch_sha256": digest,
        "valid_elevation_pixels": counts["elevation"],
        "valid_slope_pixels": counts["slope"],
        "valid_roughness_pixels": counts["roughness"],
        "units": {
            "elevation_relative_std": "metre",
            "slope_mean": "degree",
            "slope_std": "degree",
            "roughness_mean": "metre",
            "roughness_std": "metre",
        },
        "note": (
            "Relative elevation is elevation minus the feature-valid mean of that patch. "
            "Slope and roughness use one training-set z-score. No per-patch min-max scaling."
        ),
    }


def ensure_normalization(config: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    digest, _identifiers = training_patch_digest(records)
    frozen = config.get("normalization_path")
    if frozen:
        output = Path(frozen)
        if not output.is_file():
            raise RuntimeError(f"frozen normalization is missing: {output}")
        stats = json.loads(output.read_text(encoding="utf-8"))
        if stats.get("training_patch_sha256") != digest:
            raise RuntimeError(
                "frozen normalization.json does not match the training patches; "
                "refusing to refit or overwrite it"
            )
        return stats
    output = Path(config["output_dir"]) / "normalization.json"
    if output.is_file():
        stats = json.loads(output.read_text(encoding="utf-8"))
        if stats.get("training_patch_sha256") == digest:
            return stats
    output.parent.mkdir(parents=True, exist_ok=True)
    stats = fit_normalization(Path(config["terrain_dataset"]), records)
    output.write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return stats


def load_valid_rows(index_path: Path) -> list[Sample]:
    rows: list[Sample] = []
    with index_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            raw = json.loads(line)
            if int(raw["representation_valid"]) != 1:
                continue
            preference = float(raw["preference_log"])
            beta = float(raw["beta"])
            if abs(preference - log_preference(beta)) > 1e-6:
                raise RuntimeError(f"{raw['patch_id']} {raw['pair_id']} preference does not match log1p(beta)")
            rows.append(
                Sample(
                    split=str(raw["split"]),
                    patch_id=str(raw["patch_id"]),
                    pair_id=str(raw["pair_id"]),
                    pair_index=int(raw["pair_index"]),
                    beta_index=int(raw["beta_index"]),
                    beta=beta,
                    preference_log=preference,
                    distance_category=str(raw["distance_category"]),
                    difficulty_class=str(raw["difficulty_class"]),
                )
            )
    return rows


def filter_rows(rows: Iterable[Sample], *, split: Optional[str] = None, patch_ids: Optional[set[str]] = None) -> list[Sample]:
    selected = []
    for row in rows:
        if split is not None and row.split != split:
            continue
        if patch_ids is not None and row.patch_id not in patch_ids:
            continue
        selected.append(row)
    return selected


def complete_pair_keys(rows: Iterable[Sample]) -> set[tuple[str, str, str]]:
    """Pairs with all seven valid preference levels."""
    counts: dict[tuple[str, str, str], int] = {}
    for row in rows:
        key = (row.split, row.patch_id, row.pair_id)
        counts[key] = counts.get(key, 0) + 1
    return {key for key, count in counts.items() if count == 7}


def select_split_patches(
    records: list[dict[str, Any]],
    split: str,
    counts: dict[str, int],
    seed: int,
    low_below: float,
    high_above: float,
) -> list[dict[str, Any]]:
    """Same tertile draw as the training selector, for a named split."""
    if split == "train":
        return select_training_patches(records, counts, seed, low_below, high_above)
    pool = [record for record in records if record.get("split") == split]
    groups = {"low_contrast": [], "moderate_contrast": [], "high_contrast": []}
    for record in pool:
        contrast = float(record["risk_contrast"])
        if contrast < low_below:
            label = "low_contrast"
        elif contrast <= high_above:
            label = "moderate_contrast"
        else:
            label = "high_contrast"
        if record.get("difficulty_class") != label:
            raise RuntimeError(f"{record['patch_id']} difficulty label does not match the frozen tertiles")
        groups[label].append(record)
    rng = np.random.default_rng(int(seed))
    selected = []
    for name in ("low_contrast", "moderate_contrast", "high_contrast"):
        ordered = sorted(groups[name], key=lambda item: item["patch_id"])
        count = int(counts[name])
        if len(ordered) < count:
            raise RuntimeError(f"not enough {name} {split} patches")
        picks = rng.choice(len(ordered), size=count, replace=False)
        selected.extend(ordered[int(index)] for index in picks)
    return sorted(selected, key=lambda item: item["patch_id"])


class PatchBundle:
    """Decoded terrain and expert trajectories for one patch."""

    def __init__(self, terrain_path: Path, trajectory_path: Path, stats: dict[str, Any]) -> None:
        with np.load(terrain_path, allow_pickle=False) as archive:
            self.terrain = normalize_terrain(
                archive["elevation"],
                archive["slope"],
                archive["roughness"],
                archive["risk"],
                archive["obstacle_mask"],
                archive["feature_valid_mask"],
                stats,
            )
            self.risk = np.asarray(archive["risk"])
            self.obstacle = np.asarray(archive["obstacle_mask"])
            self.ortho = np.asarray(archive["ortho"])
            metadata = json.loads(bytes(archive["metadata_json"]).decode("utf-8"))
        transform = [float(value) for value in metadata["georeference"]["transform"]]
        self.transform = transform
        self.bounds = metadata["georeference"]["bounds"]
        self.spacing_x_m = abs(transform[0])
        self.spacing_y_m = abs(transform[4])
        with np.load(trajectory_path, allow_pickle=False) as archive:
            self.waypoints = np.asarray(archive["waypoints_normalized"], dtype=np.float32)
            self.start = np.asarray(archive["start_normalized"], dtype=np.float32)
            self.goal = np.asarray(archive["goal_normalized"], dtype=np.float32)
            self.start_rc = np.asarray(archive["start_rc"], dtype=np.int32)
            self.goal_rc = np.asarray(archive["goal_rc"], dtype=np.int32)
            self.representation_valid = np.asarray(archive["representation_valid"])
            self.raw_rc = np.asarray(archive["raw_rc"])
            self.raw_offsets = np.asarray(archive["raw_offsets"])
            self.metrics = {
                name: np.asarray(archive[name], dtype=np.float64)
                for name in (
                    "discrete_length_m",
                    "discrete_risk",
                    "discrete_cost",
                    "continuous_length_m",
                    "continuous_risk",
                    "resampled_length_m",
                    "resampled_risk",
                    "endpoint_error_m",
                    "chord_deviation_m",
                )
            }
            stored_preference = np.asarray(archive["preference_log"], dtype=np.float64)
        if self.waypoints.shape[1] != stored_preference.shape[0]:
            raise RuntimeError(f"{trajectory_path} preference count does not match waypoints")
        self.preference_log = stored_preference


class ExpertTrajectoryDataset(Dataset):
    """Loads terrain by patch id and reuses a bounded cache across trajectories."""

    def __init__(
        self,
        rows: list[Sample],
        terrain_dir: Path,
        trajectory_dir: Path,
        stats: dict[str, Any],
        *,
        cache_size: int = 32,
        preload: bool = False,
        allow_test: bool = False,
    ) -> None:
        if not allow_test and any(row.split == "test" for row in rows):
            raise RuntimeError("refusing to load the test split")
        self.rows = list(rows)
        self.terrain_dir = Path(terrain_dir)
        self.trajectory_dir = Path(trajectory_dir)
        self.stats = stats
        self.cache_size = int(cache_size)
        self._cache: OrderedDict[tuple[str, str], PatchBundle] = OrderedDict()
        self._memory: dict[tuple[str, str], PatchBundle] = {}
        if preload:
            keys = sorted({(row.split, row.patch_id) for row in self.rows})
            for split, patch_id in keys:
                self._memory[(split, patch_id)] = self._read(split, patch_id)

    def __len__(self) -> int:
        return len(self.rows)

    def _read(self, split: str, patch_id: str) -> PatchBundle:
        return PatchBundle(
            self.terrain_dir / split / f"{patch_id}.npz",
            self.trajectory_dir / split / f"{patch_id}.npz",
            self.stats,
        )

    def bundle(self, split: str, patch_id: str) -> PatchBundle:
        key = (split, patch_id)
        if key in self._memory:
            return self._memory[key]
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        loaded = self._read(split, patch_id)
        self._cache[key] = loaded
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return loaded

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        bundle = self.bundle(row.split, row.patch_id)
        if int(bundle.representation_valid[row.pair_index, row.beta_index]) != 1:
            raise RuntimeError(f"{row.patch_id} {row.pair_id} beta {row.beta} is not a valid trajectory")
        expert = bundle.waypoints[row.pair_index, row.beta_index]
        if not np.isfinite(expert).all():
            raise RuntimeError(f"{row.patch_id} {row.pair_id} expert trajectory is not finite")
        metrics = {
            name: float(values[row.pair_index, row.beta_index])
            for name, values in bundle.metrics.items()
        }
        sample = {
            "terrain": torch.from_numpy(bundle.terrain.copy()),
            "start": torch.from_numpy(bundle.start[row.pair_index].copy()),
            "goal": torch.from_numpy(bundle.goal[row.pair_index].copy()),
            "preference": torch.tensor([row.preference_log], dtype=torch.float32),
            "beta": torch.tensor(row.beta, dtype=torch.float32),
            "expert_trajectory": torch.from_numpy(expert.copy()),
            "patch_id": row.patch_id,
            "pair_id": row.pair_id,
            "split": row.split,
            "pair_index": row.pair_index,
            "beta_index": row.beta_index,
            "sample_index": index,
            "distance_category": row.distance_category,
            "difficulty_class": row.difficulty_class,
            "start_rc": torch.from_numpy(bundle.start_rc[row.pair_index].copy()),
            "goal_rc": torch.from_numpy(bundle.goal_rc[row.pair_index].copy()),
            **metrics,
        }
        return sample


def benchmark_loader(loader: DataLoader, batches: int = 20) -> dict[str, float]:
    started = time.perf_counter()
    seen = 0
    used = 0
    for batch_index, batch in enumerate(loader):
        seen += int(batch["terrain"].shape[0])
        used += 1
        if batch_index + 1 >= batches:
            break
    elapsed = time.perf_counter() - started
    return {
        "batches": float(used),
        "samples": float(seen),
        "seconds": float(elapsed),
        "samples_per_second": float(seen / elapsed) if elapsed > 0 else 0.0,
    }


def overfit_rows(rows: list[Sample], records: list[dict[str, Any]], config: dict[str, Any]) -> list[Sample]:
    """Eight training patches, all seven betas of one pair, plus one extra path."""
    selected = select_training_patches(
        records,
        {"low_contrast": 3, "moderate_contrast": 3, "high_contrast": 2},
        int(config["seed"]),
        float(config["risk_contrast_low_below"]),
        float(config["risk_contrast_high_above"]),
    )
    chosen: list[Sample] = []
    for record in selected:
        patch_rows = [row for row in rows if row.split == "train" and row.patch_id == record["patch_id"]]
        groups: dict[str, list[Sample]] = {}
        for row in patch_rows:
            groups.setdefault(row.pair_id, []).append(row)
        complete = [pair_id for pair_id in sorted(groups) if len(groups[pair_id]) == 7]
        if not complete:
            continue
        chosen.extend(sorted(groups[complete[0]], key=lambda item: item.beta_index))
        if len(complete) > 1:
            extra = sorted(groups[complete[1]], key=lambda item: item.beta_index)[0]
            chosen.append(extra)
    target = int(config["overfit_samples"])
    if len(chosen) < min(target, 32):
        raise RuntimeError("overfit subset is smaller than 32 trajectories")
    return chosen[:target]


def should_preload(rows: list[Sample], cache_bytes_per_patch: int = 3_000_000) -> bool:
    patches = len({(row.split, row.patch_id) for row in rows})
    return patches * cache_bytes_per_patch < int(0.45 * physical_memory_bytes())


class PatchBatchSampler(torch.utils.data.Sampler[list[int]]):
    """Yields batches that stay inside one patch for as long as possible.

    Shuffling still covers every sample once per epoch when difficult pairs
    are not repeated. Keeping a patch's trajectories together lets a small
    cache avoid reopening the same archive for every row.

    ``difficult_oversample`` repeats groups whose frozen ``difficulty_class``
    is ``high_contrast``. The npz archives are not rewritten.

    ``preference_groups`` keeps every beta of one start-goal pair inside a
    single batch so a ranking loss can share terrain, endpoints, and noise.
    A pair is never split across batches. A batch may be shorter than
    ``batch_size`` by at most one pair.
    """

    def __init__(
        self,
        rows: list[Sample],
        batch_size: int,
        seed: int,
        difficult_oversample: int = 1,
        preference_groups: bool = False,
    ) -> None:
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        self.preference_groups = bool(preference_groups)
        repeats = max(1, int(difficult_oversample))
        self.groups: list[list[int]] = []
        if self.preference_groups:
            located: dict[tuple[str, str], list[int]] = {}
            for index, row in enumerate(rows):
                located.setdefault((row.patch_id, row.pair_id), []).append(index)
            for key in sorted(located):
                members = sorted(located[key], key=lambda item: (rows[item].beta_index, rows[item].beta))
                copies = repeats if rows[members[0]].difficulty_class == "high_contrast" else 1
                for _ in range(copies):
                    self.groups.append(members)
        else:
            located_patch: dict[str, list[int]] = {}
            for index, row in enumerate(rows):
                located_patch.setdefault(row.patch_id, []).append(index)
            for key in sorted(located_patch):
                members = located_patch[key]
                copies = repeats if rows[members[0]].difficulty_class == "high_contrast" else 1
                for _ in range(copies):
                    self.groups.append(members)
        self._count = sum(len(group) for group in self.groups)

    def __len__(self) -> int:
        return math.ceil(self._count / float(self.batch_size))

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        batch: list[int] = []
        order = rng.permutation(len(self.groups))
        for group_index in order:
            members = [int(index) for index in self.groups[int(group_index)]]
            if self.preference_groups:
                if len(members) > self.batch_size:
                    if batch:
                        yield batch
                        batch = []
                    yield members
                    continue
                if batch and len(batch) + len(members) > self.batch_size:
                    yield batch
                    batch = []
                batch.extend(members)
                continue
            for index in rng.permutation(members):
                batch.append(int(index))
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch


def make_loader(
    dataset: ExpertTrajectoryDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    grouped: bool = False,
    pin_memory: bool = False,
    difficult_oversample: int = 1,
    preference_groups: bool = False,
) -> DataLoader:
    if grouped:
        oversample = int(difficult_oversample) if shuffle else 1
        sampler = PatchBatchSampler(
            dataset.rows,
            batch_size,
            seed,
            difficult_oversample=oversample,
            preference_groups=bool(preference_groups) and shuffle,
        )
        return DataLoader(dataset, batch_sampler=sampler, num_workers=int(num_workers), pin_memory=bool(pin_memory))
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        num_workers=int(num_workers),
        generator=generator,
        drop_last=False,
        pin_memory=bool(pin_memory),
    )


def load_terrain_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    return load_terrain_index(Path(config["terrain_dataset"]))


def assert_manifests(config: dict[str, Any]) -> None:
    terrain = read_json(Path(config["terrain_dataset"]) / "manifest.json")
    trajectories = read_json(Path(config["trajectory_dataset"]) / "manifest.json")
    if terrain.get("dataset_fingerprint") != config["terrain_fingerprint"]:
        raise RuntimeError("terrain fingerprint mismatch")
    if trajectories.get("dataset_fingerprint") != config["trajectory_fingerprint"]:
        raise RuntimeError("trajectory fingerprint mismatch")
