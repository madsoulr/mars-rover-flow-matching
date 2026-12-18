"""Time batch sizes 16, 32, and 64 and record device memory.

The benchmark trains for a few steps on a small subset. It does not write a
checkpoint and it does not read the test split.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from inference.generate_path import build_model
from training.dataset import make_loader
from training.runtime import batch_to_device, choose_device, load_config, set_seed
from training.train import _loss, dataset_for, filter_rows, prepare, selection

ROOT = Path(__file__).resolve().parents[1]


def _memory_bytes(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated())
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return float(torch.mps.current_allocated_memory())
    return float("nan")


def _empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def benchmark_batch_sizes(
    config: dict[str, Any],
    rows: list,
    stats: dict[str, Any],
    device: torch.device,
    batch_sizes: tuple[int, ...] = (16, 32, 64),
    steps: int = 8,
) -> list[dict[str, Any]]:
    results = []
    for batch_size in batch_sizes:
        _empty_cache(device)
        subset = rows[: max(int(batch_size) * 2, int(batch_size))]
        dataset = dataset_for(subset, config, stats, preload=True)
        loader = make_loader(
            dataset,
            batch_size=min(int(batch_size), len(subset)),
            shuffle=True,
            num_workers=0,
            seed=int(config["seed"]),
            grouped=True,
            pin_memory=device.type == "cuda",
        )
        set_seed(int(config["seed"]))
        model = build_model(config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]))
        model.train()
        seen = 0
        finite = True
        started = time.perf_counter()
        reason = ""
        try:
            for batch_index, batch in enumerate(loader):
                moved = batch_to_device(batch, device)
                optimizer.zero_grad(set_to_none=True)
                loss = _loss(model, moved, "flow_matching")
                if not torch.isfinite(loss):
                    finite = False
                    break
                loss.backward()
                optimizer.step()
                seen += int(moved["terrain"].shape[0])
                if batch_index + 1 >= int(steps):
                    break
        except RuntimeError as exc:
            reason = str(exc).splitlines()[0]
            finite = False
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - started, 1.0e-6)
        results.append(
            {
                "batch_size": int(batch_size),
                "samples": float(seen),
                "seconds": float(elapsed),
                "samples_per_second": float(seen / elapsed) if seen else 0.0,
                "peak_memory_mb": _memory_bytes(device) / (1024.0 ** 2),
                "loss_finite": bool(finite and not reason),
                "error": reason,
            }
        )
        del model, optimizer, loader, dataset
        _empty_cache(device)
        print(results[-1], flush=True)
    return results


def main() -> None:
    config = load_config(ROOT / "configs/flow_matching.yaml")
    device = choose_device()
    records, rows, stats = prepare(config)
    chosen = selection(records, config)
    train_rows = filter_rows(rows, split="train", patch_ids=set(chosen["train_patch_ids"]))
    measured = benchmark_batch_sizes(config, train_rows, stats, device)
    destination = Path(config["output_dir"]) / "batch_benchmark.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps({"device": str(device), "results": measured}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
