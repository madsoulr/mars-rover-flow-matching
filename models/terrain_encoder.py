"""Multi-scale terrain encoder with corner-aligned local sampling.

Trajectory coordinates use y-up normalized Cartesian coordinates. PyTorch
grid_sample uses y-down image coordinates, so the y coordinate is negated.
align_corners=True puts normalized -1 and +1 on the corner pixel centers,
which is the same convention as planning.trajectory_processing.normalize_rc.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class TerrainEncoder(nn.Module):
    """Full-resolution local map plus a compact 4 by 4 spatial summary.

    Dilated convolutions keep every feature on the original raster, so waypoint
    sampling uses the same normalized coordinates as the terrain. Three stride-2
    maps are bilinearly returned to full resolution and added through a
    zero-initialized 1x1 convolution. At initialization that residual is zero,
    so a checkpoint saved before these layers still produces the same local map.
    Once the 1x1 learns, each pixel carries context from half, quarter, and
    eighth resolution.
    """

    def __init__(self, in_channels: int = 6, width: int = 32, global_dim: int = 128) -> None:
        super().__init__()
        self.width = int(width)
        self.global_dim = int(global_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1),
            nn.GELU(),
        )
        self.scales = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
                    nn.GELU(),
                )
                for dilation in (1, 2, 4, 8)
            ]
        )
        self.fuse = nn.Conv2d(width * 4, width, 1)
        self.levels = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(width, width, 3, stride=2, padding=1),
                    nn.GELU(),
                )
                for _ in range(3)
            ]
        )
        self.hierarchy = nn.Conv2d(width * 4, width, 1)
        nn.init.zeros_(self.hierarchy.weight)
        nn.init.zeros_(self.hierarchy.bias)
        self.global_proj = nn.Sequential(
            nn.Linear(width * 16, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )

    def forward(self, terrain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.stem(terrain)
        scales = [block(features) for block in self.scales]
        local = self.fuse(torch.cat(scales, dim=1))
        pyramid = [local]
        current = local
        for level in self.levels:
            current = level(current)
            pyramid.append(current)
        restored = [local]
        for coarse in pyramid[1:]:
            restored.append(
                F.interpolate(coarse, size=local.shape[-2:], mode="bilinear", align_corners=True)
            )
        local = local + self.hierarchy(torch.cat(restored, dim=1))
        pooled = F.adaptive_avg_pool2d(local, output_size=(4, 4)).flatten(1)
        return local, self.global_proj(pooled)


def sample_local_features(feature_map: torch.Tensor, points_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear samples at y-up normalized points.

    points_xy is [B, L, 2] with x right and y up. Returns features [B, L, C]
    and an in-bounds flag [B, L, 1]. Out-of-bounds samples are zeros from the
    grid sampler and are marked by the flag; they are not treated as safe ground.
    """
    grid = torch.stack([points_xy[..., 0], -points_xy[..., 1]], dim=-1)
    sampled = F.grid_sample(
        feature_map,
        grid.unsqueeze(2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    features = sampled.squeeze(3).transpose(1, 2)
    inside = (
        (points_xy[..., 0] >= -1.0)
        & (points_xy[..., 0] <= 1.0)
        & (points_xy[..., 1] >= -1.0)
        & (points_xy[..., 1] <= 1.0)
    ).to(features.dtype).unsqueeze(-1)
    return features, inside
