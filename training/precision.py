"""Optional CUDA mixed precision.

Geometric losses are computed in float32 inside the model. This module only
decides whether the matching loss may run under autocast, and it refuses to
enable that path unless one batch stays finite and close to the float32 loss.
"""

from __future__ import annotations

import math
from typing import Any

import torch


def amp_enabled(device: torch.device, requested: bool) -> bool:
    return bool(requested and device.type == "cuda")


def make_scaler(enabled: bool) -> torch.amp.GradScaler:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def probe_mixed_precision(model: torch.nn.Module, batch: dict[str, Any], loss_fn, device: torch.device) -> dict[str, Any]:
    """Compare one float32 loss with one CUDA float16 loss.

    `recommend` is true only on CUDA, when both values are finite, their
    relative difference is below 5%, and a scaled backward stays finite.
    The caller still has to turn mixed precision on.
    """
    model.train()
    report: dict[str, Any] = {"device": str(device), "recommend": False}
    if device.type != "cuda":
        report["reason"] = "mixed precision is available on CUDA only"
        return report
    with torch.no_grad():
        float_loss = loss_fn(model, batch)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            amp_loss = loss_fn(model, batch)
    float_value = float(float_loss.detach().cpu())
    amp_value = float(amp_loss.detach().cpu()) if torch.isfinite(amp_loss) else math.nan
    relative = abs(amp_value - float_value) / max(abs(float_value), 1.0e-6)
    report.update({"float32_loss": float_value, "float16_loss": amp_value, "relative_difference": relative})
    if not (math.isfinite(float_value) and math.isfinite(amp_value) and relative < 0.05):
        report["reason"] = "float16 loss is non-finite or differs from float32 by 5% or more"
        return report
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-6)
    optimizer.zero_grad(set_to_none=True)
    scaler = make_scaler(True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        backward_loss = loss_fn(model, batch)
    scaler.scale(backward_loss).backward()
    scaler.unscale_(optimizer)
    finite_grad = all(
        parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
        for parameter in model.parameters()
    )
    optimizer.zero_grad(set_to_none=True)
    scaler.update()
    report["backward_finite"] = finite_grad
    if not finite_grad:
        report["reason"] = "float16 backward produced a non-finite gradient"
        return report
    report["recommend"] = True
    report["reason"] = "one-batch float16 loss and backward match float32 closely enough to enable autocast"
    return report
