"""Residual 1D velocity field over ordered interior waypoints."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.terrain_encoder import sample_local_features

# Signed offsets from the straight-line reference, in normalized coordinates.
# On a 256-pixel patch at about 1.01 m spacing, 0.08 is about 10 m and 0.24 is about 31 m.
REFERENCE_PROBE_OFFSETS = (0.0, 0.08, -0.08, 0.24, -0.24)


def sinusoidal_embedding(values: torch.Tensor, dimension: int) -> torch.Tensor:
    """values is [B, 1]. The result is [B, dimension]."""
    if dimension % 2 != 0:
        raise ValueError("embedding dimension must be even")
    half = dimension // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=values.device, dtype=values.dtype) / max(half - 1, 1)
    )
    angles = values * frequencies.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResidualBlock1d(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        padding = int(dilation)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=padding, dilation=dilation)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.conv1(F.gelu(self.norm1(values)))
        hidden = self.conv2(F.gelu(self.norm2(hidden)))
        return values + hidden


class VelocityNetwork(nn.Module):
    """Predicts a 2D interior velocity, conditioned on state, time, and terrain.

    The output is not projected onto the reference perpendicular, so both
    lateral and longitudinal residuals can be represented. There is no
    handcrafted lateral skip.
    """

    def __init__(
        self,
        local_channels: int = 32,
        global_dim: int = 128,
        hidden: int = 128,
        blocks: int = 3,
        raw_channels: int = 0,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.raw_channels = int(raw_channels)
        self.probe_offsets = REFERENCE_PROBE_OFFSETS
        self.lateral = None
        embedding = 32
        probe_channels = self.raw_channels if self.raw_channels else local_channels
        in_channels = (
            2
            + 2
            + 1
            + (local_channels + 1)
            + len(self.probe_offsets) * (probe_channels + 1)
            + global_dim
            + 2
            + 2
            + 1
            + embedding
        )
        self.input = nn.Conv1d(in_channels, hidden, 1)
        schedule = (1, 4, 16, 64)
        self.blocks = nn.ModuleList(
            ResidualBlock1d(hidden, schedule[index]) for index in range(blocks)
        )
        self.output = nn.Conv1d(hidden, 2, 1)
        nn.init.normal_(self.output.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        residual: torch.Tensor,
        reference: torch.Tensor,
        local_map: torch.Tensor,
        global_features: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = residual.shape
        reference_interior = reference[:, 1:-1, :]
        denominator = reference.shape[1] - 1
        positions = torch.arange(1, length + 1, device=residual.device, dtype=residual.dtype) / denominator
        positions = positions.view(1, length, 1).expand(batch, length, 1)
        direction = goal - start
        perpendicular = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        perpendicular = perpendicular / perpendicular.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
        probe_map = local_map[:, -self.raw_channels :] if self.raw_channels else local_map
        probe_parts = []
        for offset in self.probe_offsets:
            shift = offset * perpendicular[:, None, :]
            sampled, flag = sample_local_features(probe_map, reference_interior + shift)
            probe_parts.extend((sampled, flag))
        location = reference_interior + residual
        local, inside = sample_local_features(local_map, location)
        time_embed = sinusoidal_embedding(time, 32)
        global_features = F.dropout(global_features, p=0.3, training=self.training)
        features = torch.cat(
            [
                residual,
                reference_interior,
                positions,
                local,
                inside,
                *probe_parts,
                global_features[:, None, :].expand(batch, length, -1),
                start[:, None, :].expand(batch, length, -1),
                goal[:, None, :].expand(batch, length, -1),
                preference[:, None, :].expand(batch, length, -1),
                time_embed[:, None, :].expand(batch, length, -1),
            ],
            dim=-1,
        )
        hidden = self.input(features.transpose(1, 2))
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(hidden).transpose(1, 2)


class LateralVelocityNetwork(nn.Module):
    """Baseline that predicts one perpendicular offset plus a lateral skip.

    Retained for the controlled comparison. It cannot represent a residual
    component parallel to the straight line.
    """

    def __init__(
        self,
        local_channels: int = 32,
        global_dim: int = 128,
        hidden: int = 128,
        blocks: int = 3,
        raw_channels: int = 0,
    ) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.raw_channels = int(raw_channels)
        self.probe_offsets = REFERENCE_PROBE_OFFSETS
        embedding = 32
        # The noisy waypoint sees the full map. Reference probes see the raw
        # terrain channels when those are concatenated on the end of the map,
        # so risk and obstacles are not mixed into a learned patch code.
        probe_channels = self.raw_channels if self.raw_channels else local_channels
        in_channels = (
            2
            + 2
            + 1
            + (local_channels + 1)
            + len(self.probe_offsets) * (probe_channels + 1)
            + global_dim
            + 2
            + 2
            + 1
            + embedding
        )
        self.input = nn.Conv1d(in_channels, hidden, 1)
        schedule = (1, 4, 16, 64)
        self.blocks = nn.ModuleList(
            ResidualBlock1d(hidden, schedule[index]) for index in range(blocks)
        )
        self.output = nn.Conv1d(hidden, 1, 1)
        # Near-zero output starts on the straight line, but a dead-zero kernel
        # blocks gradients into the terrain encoder. A tiny normal keeps both.
        nn.init.normal_(self.output.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.output.bias)
        # Direct readout of risk asymmetry, the current lateral displacement, and
        # flow time. A deep stack can ignore the probes; this pointwise skip
        # cannot. Positive output moves along the left-hand perpendicular and is
        # added to the 1D lateral offset. It is not a substitute for that offset.
        self.lateral_inputs = 12
        self.lateral = nn.Conv1d(self.lateral_inputs, 1, 1) if self.raw_channels >= 6 else None
        if self.lateral is not None:
            nn.init.normal_(self.lateral.weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.lateral.bias)

    def forward(
        self,
        residual: torch.Tensor,
        reference: torch.Tensor,
        local_map: torch.Tensor,
        global_features: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        batch, length, _ = residual.shape
        reference_interior = reference[:, 1:-1, :]
        denominator = reference.shape[1] - 1
        positions = torch.arange(1, length + 1, device=residual.device, dtype=residual.dtype) / denominator
        positions = positions.view(1, length, 1).expand(batch, length, 1)
        direction = goal - start
        perpendicular = torch.stack([-direction[:, 1], direction[:, 0]], dim=-1)
        perpendicular = perpendicular / perpendicular.norm(dim=-1, keepdim=True).clamp(min=1.0e-6)
        probe_map = local_map[:, -self.raw_channels :] if self.raw_channels else local_map
        probe_samples = []
        probe_parts = []
        for offset in self.probe_offsets:
            shift = offset * perpendicular[:, None, :]
            sampled, flag = sample_local_features(probe_map, reference_interior + shift)
            probe_samples.append(sampled)
            probe_parts.extend((sampled, flag))
        lateral_offset = None
        if self.lateral is not None:
            preference_local = preference[:, None, :].expand(batch, length, 1)
            risk_near = probe_samples[1][..., 3:4] - probe_samples[2][..., 3:4]
            risk_far = probe_samples[3][..., 3:4] - probe_samples[4][..., 3:4]
            obstacle_near = probe_samples[1][..., 4:5] - probe_samples[2][..., 4:5]
            near_square = risk_near * risk_near.abs()
            far_square = risk_far * risk_far.abs()
            current_lateral = (residual * perpendicular[:, None, :]).sum(dim=-1, keepdim=True)
            time_local = time[:, None, :].expand(batch, length, 1)
            explicit = torch.cat(
                [
                    risk_near,
                    risk_far,
                    obstacle_near,
                    near_square,
                    far_square,
                    preference_local * risk_near,
                    preference_local * risk_far,
                    preference_local * near_square,
                    preference_local * far_square,
                    preference_local * obstacle_near,
                    current_lateral,
                    time_local,
                ],
                dim=-1,
            )
            lateral = self.lateral(explicit.transpose(1, 2))
            if lateral.shape[-1] > 64:
                lateral = F.interpolate(lateral, size=64, mode="linear", align_corners=True)
                lateral = F.interpolate(lateral, size=length, mode="linear", align_corners=True)
            # Concentrate the offset where the straight line itself is risky.
            center_risk = probe_samples[0][:, :, 3:4].transpose(1, 2)
            lateral = lateral * (0.15 + center_risk)
            lateral_offset = lateral.transpose(1, 2)
        location = reference_interior + residual
        local, inside = sample_local_features(local_map, location)
        time_embed = sinusoidal_embedding(time, 32)
        # Dropout keeps the learned global vector from acting as a patch identifier.
        # Preference is a direct channel here. The lateral skip still multiplies
        # it by left-minus-right risk.
        global_features = F.dropout(global_features, p=0.3, training=self.training)
        features = torch.cat(
            [
                residual,
                reference_interior,
                positions,
                local,
                inside,
                *probe_parts,
                global_features[:, None, :].expand(batch, length, -1),
                start[:, None, :].expand(batch, length, -1),
                goal[:, None, :].expand(batch, length, -1),
                preference[:, None, :].expand(batch, length, -1),
                time_embed[:, None, :].expand(batch, length, -1),
            ],
            dim=-1,
        )
        hidden = self.input(features.transpose(1, 2))
        for block in self.blocks:
            hidden = block(hidden)
        coarse_count = min(64, length)
        pooled = hidden if coarse_count == length else F.interpolate(hidden, size=coarse_count, mode="linear", align_corners=True)
        coarse = self.output(pooled)
        if coarse_count == length:
            predicted = coarse
        else:
            predicted = F.interpolate(coarse, size=length, mode="linear", align_corners=True)
        predicted = predicted.transpose(1, 2)
        if lateral_offset is not None:
            predicted = predicted + lateral_offset
        return predicted * perpendicular[:, None, :]
