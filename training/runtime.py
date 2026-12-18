"""Device selection, seeds, and configuration loading."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path} did not contain a mapping")
    return config


def physical_memory_bytes() -> int:
    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def choose_device() -> torch.device:
    """CUDA, then MPS, then CPU. A Colab GPU and a MacBook share this order."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_report() -> dict[str, Any]:
    device = choose_device()
    report: dict[str, Any] = {
        "device": str(device),
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(0)
        report["gpu_name"] = torch.cuda.get_device_name(0)
        report["memory_gb"] = float(properties.total_memory) / float(1024 ** 3)
        report["capability"] = list(torch.cuda.get_device_capability(0))
    return report


def set_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_frozen_datasets(config: dict[str, Any]) -> None:
    terrain = read_json(Path(config["terrain_dataset"]) / "manifest.json")
    trajectories = read_json(Path(config["trajectory_dataset"]) / "manifest.json")
    if terrain.get("dataset_fingerprint") != config["terrain_fingerprint"]:
        raise RuntimeError("terrain dataset fingerprint does not match the frozen value")
    if trajectories.get("dataset_fingerprint") != config["trajectory_fingerprint"]:
        raise RuntimeError("trajectory dataset fingerprint does not match the frozen value")
    if trajectories.get("source_dataset_fingerprint") != config["terrain_fingerprint"]:
        raise RuntimeError("trajectory dataset does not point at the frozen terrain fingerprint")


def batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if value.dtype == torch.float64:
                value = value.to(dtype=torch.float32)
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def column(values: torch.Tensor) -> torch.Tensor:
    if values.ndim == 1:
        return values[:, None]
    return values
