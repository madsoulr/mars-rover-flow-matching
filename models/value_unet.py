"""Goal-conditioned spatial value network.

The input is the six terrain channels, a start heatmap, a goal heatmap, and a
constant preference channel. The decoder returns full-resolution features, a
nonnegative cost-to-go field, and that field's normalized spatial gradient.
Inference uses this prediction. The ground-truth Dijkstra field is a training
target only and is not an input.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def endpoint_heatmap(points_xy: torch.Tensor, height: int, width: int, sigma: float) -> torch.Tensor:
    """Gaussian blob. points_xy is [B, 2] in y-up normalized coordinates."""
    ys = torch.linspace(1.0, -1.0, height, device=points_xy.device, dtype=points_xy.dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=points_xy.device, dtype=points_xy.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    delta_x = grid_x[None] - points_xy[:, 0, None, None]
    delta_y = grid_y[None] - points_xy[:, 1, None, None]
    scale = max(float(sigma), 1.0e-3)
    return torch.exp(-(delta_x.square() + delta_y.square()) / (2.0 * scale * scale)).unsqueeze(1)


def field_gradient(field: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """d(field)/dx and d(field)/dy in y-up normalized coordinates."""
    scale_x = (field.shape[-1] - 1) / 2.0
    scale_y = (field.shape[-2] - 1) / 2.0
    dx = torch.zeros_like(field)
    dy = torch.zeros_like(field)
    dx[:, :, :, 1:-1] = (field[:, :, :, 2:] - field[:, :, :, :-2]) * (0.5 * scale_x)
    # Row 0 is north, so increasing row is decreasing y.
    dy[:, :, 1:-1, :] = -(field[:, :, 2:, :] - field[:, :, :-2, :]) * (0.5 * scale_y)
    dx[:, :, :, 0] = dx[:, :, :, 1]
    dx[:, :, :, -1] = dx[:, :, :, -2]
    dy[:, :, 0, :] = dy[:, :, 1, :]
    dy[:, :, -1, :] = dy[:, :, -2, :]
    return dx, dy


class _Conv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = 8 if out_channels % 8 == 0 else 1
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm = nn.GroupNorm(groups, out_channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(self.conv(values)))


class ValueUNet(nn.Module):
    """Three-level U-Net. Local features stay on the original raster."""

    def __init__(
        self,
        in_channels: int = 6,
        width: int = 32,
        global_dim: int = 128,
        heatmap_sigma: float = 0.05,
    ) -> None:
        super().__init__()
        self.heatmap_sigma = float(heatmap_sigma)
        self.width = int(width)
        self.stem = _Conv(in_channels + 3, width)
        self.down1 = nn.Sequential(nn.Conv2d(width, width * 2, 3, stride=2, padding=1), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(width * 2, width * 4, 3, stride=2, padding=1), nn.GELU())
        self.down3 = nn.Sequential(nn.Conv2d(width * 4, width * 4, 3, stride=2, padding=1), nn.GELU())
        self.preference_bias = nn.Linear(1, width * 4)
        self.up3 = nn.ConvTranspose2d(width * 4, width * 4, 4, stride=2, padding=1)
        self.mix3 = _Conv(width * 8, width * 4)
        self.up2 = nn.ConvTranspose2d(width * 4, width * 2, 4, stride=2, padding=1)
        self.mix2 = _Conv(width * 4, width * 2)
        self.up1 = nn.ConvTranspose2d(width * 2, width, 4, stride=2, padding=1)
        self.mix1 = _Conv(width * 2, width)
        self.value_head = nn.Conv2d(width, 1, 1)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)
        self.global_proj = nn.Sequential(
            nn.Linear(width * 4 * 16, global_dim),
            nn.GELU(),
            nn.Linear(global_dim, global_dim),
        )

    def forward(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        height, width = terrain.shape[-2:]
        start_map = endpoint_heatmap(start, height, width, self.heatmap_sigma)
        goal_map = endpoint_heatmap(goal, height, width, self.heatmap_sigma)
        preference_map = preference.reshape(-1, 1, 1, 1).expand(-1, 1, height, width)
        hidden = self.stem(torch.cat([terrain, start_map, goal_map, preference_map], dim=1))
        level1 = self.down1(hidden)
        level2 = self.down2(level1)
        bottleneck = self.down3(level2)
        bottleneck = bottleneck + self.preference_bias(preference.reshape(-1, 1)).view(-1, bottleneck.shape[1], 1, 1)
        decoded3 = self.mix3(torch.cat([self.up3(bottleneck), level2], dim=1))
        decoded2 = self.mix2(torch.cat([self.up2(decoded3), level1], dim=1))
        local = self.mix1(torch.cat([self.up1(decoded2), hidden], dim=1))
        value = F.softplus(self.value_head(local))
        dx, dy = field_gradient(value)
        features = torch.cat([local, value, dx, dy], dim=1)
        pooled = F.adaptive_avg_pool2d(bottleneck, output_size=(4, 4)).flatten(1)
        return features, value, self.global_proj(pooled)
