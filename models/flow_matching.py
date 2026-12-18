"""Linear conditional flow matching on endpoint-constrained path residuals.

The probability path on the 254 interior residuals is

    r_0 ~ N(0, sigma^2 I)
    r_t = (1 - t) r_0 + t r_1
    target velocity = r_1 - r_0

The primary network predicts the velocity directly. Training draws t
uniformly from [0, 1] and minimizes the squared error against r_1 - r_0.
Geometric penalties, when enabled, are applied to the terminal residual
r_t + (1 - t) v. The lateral-field baseline still predicts a perpendicular
clean residual and converts it with (f - r_t) / (1 - t), using t in [0, 0.9].
t is not rover time.
Endpoints stay on the straight line from start to goal because their
residuals are fixed at zero and are not predicted.
"""

from __future__ import annotations
import numpy as np
import torch
from models.terrain_encoder import TerrainEncoder, sample_local_features
from models.value_unet import ValueUNet, field_gradient
from models.velocity_network import LateralVelocityNetwork, VelocityNetwork

# reference straight line between start and goal
def reference_line(start: torch.Tensor, goal: torch.Tensor, waypoints: int) -> torch.Tensor:
    """b_i = (1 - u_i) s + u_i g, u_i = i / (K - 1)."""
    positions = torch.linspace(0.0, 1.0, waypoints, device=start.device, dtype=start.dtype)
    return (1.0 - positions)[None, :, None] * start[:, None, :] + positions[None, :, None] * goal[:, None, :]


# the difference between the expert path and the reference line
def interior_residual(expert: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    reference = reference_line(start, goal, expert.shape[1])
    residual = expert - reference
    residual = residual.clone()
    residual[:, 0, :] = 0.0
    residual[:, -1, :] = 0.0
    return residual, reference

# 
def reconstruct(reference: torch.Tensor, interior_residual_points: torch.Tensor) -> torch.Tensor:
    """Insert zero endpoint residuals and add the straight-line reference."""
    full = reference.new_zeros(reference.shape)
    full[:, 1:-1, :] = interior_residual_points
    return reference + full


def _autocast_off(tensor: torch.Tensor):
    device_type = tensor.device.type if tensor.device.type in {"cpu", "cuda", "mps"} else "cpu"
    return torch.autocast(device_type=device_type, enabled=False)

#
def trajectory_penalties(
    path: torch.Tensor,
    terrain: torch.Tensor,
    expert: torch.Tensor,
    *,
    spacing_m: float = 1.0105412400975,
    clearance_margin_m: float = 3.0,
) -> dict[str, torch.Tensor]:
    # convert the path, terrain, and expert to float32
    with _autocast_off(path):
        return _trajectory_penalties_float32(
            path.float(),
            terrain.float(),
            expert.float(),
            spacing_m=float(spacing_m),
            clearance_margin_m=float(clearance_margin_m),
        )


# sample the path at 0.25, 0.5, and 0.75 of each segment
# it woundn't change the trajectory, but it would change the risk and clearance
def segment_samples(path: torch.Tensor) -> torch.Tensor:
    start = path[:, :-1, :].unsqueeze(2)
    end = path[:, 1:, :].unsqueeze(2)
    alphas = path.new_tensor([0.25, 0.5, 0.75]).view(1, 1, 3, 1)
    interior = (start + alphas * (end - start)).reshape(path.shape[0], -1, 2)
    return torch.cat([path, interior], dim=1)

# just read from the cost map
def sample_risk(path: torch.Tensor, terrain: torch.Tensor) -> torch.Tensor:
    # sample the risk at the path points
    risk, inside = sample_local_features(terrain[:, 3:4], path)
    valid, _valid_inside = sample_local_features(terrain[:, 5:6], path)
    usable = (inside > 0.5) & (valid > 0.5)
    return torch.where(usable, risk, torch.ones_like(risk))

# integrate the risk over the path
def accumulated_risk(path: torch.Tensor, terrain: torch.Tensor) -> torch.Tensor:
    with _autocast_off(path):
        path = path.float()
        risk = sample_risk(path, terrain.float())
        segment = torch.linalg.norm(path[:, 1:] - path[:, :-1], dim=-1)
        return (segment * 0.5 * (risk[:, 1:, 0] + risk[:, :-1, 0])).sum(dim=-1)

# compute the total length by summing the Euclidean distance between each consecutive pair of points
def path_length(path: torch.Tensor) -> torch.Tensor:
    return torch.linalg.norm(path[:, 1:] - path[:, :-1], dim=-1).sum(dim=-1)

"""important"""
# compute the difference in risk and length between the generated and expert paths
def preference_difference_loss(
    generated_risk: torch.Tensor,
    generated_length: torch.Tensor,
    expert_risk: torch.Tensor,
    expert_length: torch.Tensor,
    preference: torch.Tensor,
) -> torch.Tensor:
    """Match how expert risk and length change across beta, under one noise draw.

    A flat generated risk is not a free pass when the expert risk falls.
    Differences are taken from the lowest preference in the group.
    """
    if generated_risk.numel() < 2:
        return generated_risk.new_zeros(())
    order = torch.argsort(preference.reshape(-1))

    def delta(values: torch.Tensor) -> torch.Tensor:
        ordered = values.reshape(-1)[order]
        return ordered - ordered[:1]

    risk_error = delta(generated_risk) - delta(expert_risk).detach()
    length_error = delta(generated_length) - delta(expert_length).detach()
    risk_scale = expert_risk.detach().abs().mean().clamp(min=1.0e-3)
    length_scale = expert_length.detach().abs().mean().clamp(min=1.0e-3)
    return risk_error.pow(2).mean() / risk_scale.pow(2) + length_error.pow(2).mean() / length_scale.pow(2)


def signed_distance_metres(blocked: torch.Tensor, spacing_m: float) -> torch.Tensor:
    """Metres to the obstacle boundary. Positive in free space, negative inside.

    The distance transform is a fixed field. Sampling it at a coordinate is
    what carries the gradient, including at interior points of a blocked region
    where a binary mask is locally constant.
    """
    from planning.distance_field import signed_distance

    masks = blocked.detach().cpu().numpy() > 0.5
    cached: dict[bytes, np.ndarray] = {}
    fields = []
    for mask in masks:
        key = mask.tobytes()
        field = cached.get(key)
        if field is None:
            field = signed_distance(mask, spacing_m)
            cached[key] = field
        fields.append(field)
    stacked = torch.tensor(np.stack(fields, axis=0), device=blocked.device, dtype=torch.float32)
    return stacked.unsqueeze(1)


def binary_obstacle_mean(path: torch.Tensor, terrain: torch.Tensor) -> torch.Tensor:
    """Mean of the raw obstacle channel. Flat inside a blocked region."""
    obstacle, _inside = sample_local_features(terrain[:, 4:5], path)
    return obstacle.mean()


def preference_rank_penalty(accumulated: torch.Tensor, preference: torch.Tensor) -> torch.Tensor:
    """Hinge that is zero when accumulated risk falls as preference rises.

    Both tensors are 1-D and describe one shared terrain, start, goal, and
    noise draw. The penalty is divided by the detached mean absolute risk so
    the weight stays on a similar scale when paths are long.
    """
    if accumulated.numel() < 2:
        return accumulated.new_zeros(())
    order = torch.argsort(preference.reshape(-1))
    ordered = accumulated.reshape(-1)[order]
    increase = (ordered[1:] - ordered[:-1]).clamp(min=0.0)
    scale = ordered.detach().abs().mean().clamp(min=1.0e-3)
    return increase.mean() / scale


def _trajectory_penalties_float32(
    path: torch.Tensor,
    terrain: torch.Tensor,
    expert: torch.Tensor,
    *,
    spacing_m: float = 1.0105412400975,
    clearance_margin_m: float = 3.0,
) -> dict[str, torch.Tensor]:
    outside = (path.abs() - 1.0).clamp(min=0.0)
    oob = outside.mean()
    blocked = (terrain[:, 4] > 0.5) | (terrain[:, 5] < 0.5)
    distance = signed_distance_metres(blocked, spacing_m)
    clearance_samples, clearance_inside = sample_local_features(distance, segment_samples(path))
    margin = float(clearance_margin_m)
    clearance_samples = torch.where(
        clearance_inside > 0.5,
        clearance_samples,
        torch.full_like(clearance_samples, -margin),
    )
    clearance = (margin - clearance_samples).clamp(min=0.0).mean() / max(margin, 1.0e-6)
    risk = sample_risk(path, terrain)
    expert_risk = sample_risk(expert, terrain)
    segment = torch.linalg.norm(path[:, 1:] - path[:, :-1], dim=-1)
    expert_segment = torch.linalg.norm(expert[:, 1:] - expert[:, :-1], dim=-1)
    integrated = (segment * 0.5 * (risk[:, 1:, 0] + risk[:, :-1, 0])).sum(dim=-1)
    expert_integrated = (expert_segment * 0.5 * (expert_risk[:, 1:, 0] + expert_risk[:, :-1, 0])).sum(dim=-1)
    second = path[:, 2:] - 2.0 * path[:, 1:-1] + path[:, :-2]
    integrated_gap = (integrated - expert_integrated).pow(2).mean()
    excess = (segment.sum(dim=-1) - expert_segment.sum(dim=-1)).clamp(min=0.0).pow(2).mean()
    smooth = second.pow(2).mean()
    risk_scale = expert_integrated.detach().pow(2).mean().clamp(min=1.0e-6)
    length_scale = expert_segment.sum(dim=-1).detach().pow(2).mean().clamp(min=1.0e-6)
    step_scale = segment.detach().pow(2).mean().clamp(min=1.0e-8)
    return {
        "oob": oob,
        "clearance": clearance,
        # The training obstacle term is the normalized clearance penalty.
        "obstacle": clearance,
        "integrated_risk": integrated_gap,
        "excess_length": excess,
        "smoothness": smooth,
        "oob_normalized": oob,
        "obstacle_normalized": clearance,
        "clearance_normalized": clearance,
        "integrated_risk_normalized": integrated_gap / risk_scale,
        "excess_length_normalized": excess / length_scale,
        "smoothness_normalized": smooth / step_scale,
    }


class ConditionalFlowMatcher(torch.nn.Module):
    def __init__(
        self,
        sigma: float = 0.1,
        waypoints: int = 256,
        local_channels: int = 32,
        hidden_channels: int = 128,
        blocks: int = 3,
        risk_loss_weight: float = 0.05,
        variant: str = "velocity",
        obstacle_loss_weight: float = 0.0,
        oob_loss_weight: float = 0.0,
        length_loss_weight: float = 0.0,
        smoothness_weight: float = 0.0,
        prior: str = "independent",
        prior_controls: int = 16,
        preference_rank_weight: float = 0.0,
        preference_integrate_steps: int = 4,
        value_guidance: bool = False,
        value_loss_weight: float = 0.0,
        clearance_margin_m: float = 3.0,
        pixel_spacing_m: float = 1.0105412400975,
        heatmap_sigma: float = 0.05,
    ) -> None:
        super().__init__()
        if variant not in {"velocity", "lateral"}:
            raise ValueError("variant must be velocity or lateral")
        if prior not in {"independent", "correlated"}:
            raise ValueError("prior must be independent or correlated")
        self.sigma = float(sigma)
        self.waypoints = int(waypoints)
        self.variant = variant
        self.prior = prior
        self.prior_controls = int(prior_controls)
        self.last_loss_parts: dict[str, float] = {}
        self.risk_loss_weight = float(risk_loss_weight)
        self.obstacle_loss_weight = float(obstacle_loss_weight)
        self.oob_loss_weight = float(oob_loss_weight)
        self.length_loss_weight = float(length_loss_weight)
        self.smoothness_weight = float(smoothness_weight)
        self.preference_rank_weight = float(preference_rank_weight)
        self.preference_integrate_steps = int(preference_integrate_steps)
        self.value_guidance = bool(value_guidance)
        self.value_loss_weight = float(value_loss_weight)
        self.clearance_margin_m = float(clearance_margin_m)
        self.pixel_spacing_m = float(pixel_spacing_m)
        self.predicted_cost: torch.Tensor | None = None
        # Diagnostic switches. The pilot leaves these unset: inference then sees
        # only the learned cost field, and geometry stays on the one-step terminal.
        self.oracle_cost: torch.Tensor | None = None
        self.geometry_target = "terminal"
        self.geometry_integrate_steps: int | None = None
        self.value_share_cap: float | None = None
        terrain_channels = 6
        if self.value_guidance:
            self.encoder = ValueUNet(in_channels=terrain_channels, width=local_channels, heatmap_sigma=heatmap_sigma)
            # Decoder features, cost-to-go, and its two spatial derivatives, then the raw terrain.
            sampled_channels = local_channels + 3 + terrain_channels
        else:
            self.encoder = TerrainEncoder(width=local_channels)
            sampled_channels = local_channels + terrain_channels
        network = LateralVelocityNetwork if variant == "lateral" else VelocityNetwork
        self.velocity_net = network(
            local_channels=sampled_channels,
            raw_channels=terrain_channels,
            global_dim=128,
            hidden=hidden_channels,
            blocks=blocks,
        )

    def encode(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor | None = None,
        goal: torch.Tensor | None = None,
        preference: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Learned local map, with the six raw channels kept on the end.

        Reference probes read that raw tail, so risk and obstacles stay in
        their original units. Value guidance appends the predicted cost-to-go
        and its gradient. A diagnostic may set oracle_cost to the Dijkstra
        field; the pilot leaves that unset, so inference sees the prediction.
        """
        if not self.value_guidance:
            local, global_features = self.encoder(terrain)
            self.predicted_cost = None
            return torch.cat([local, terrain], dim=1), global_features
        if start is None or goal is None or preference is None:
            raise RuntimeError("value guidance encodes terrain together with start, goal, and preference")
        features, value, global_features = self.encoder(terrain, start, goal, preference)
        self.predicted_cost = value
        if self.oracle_cost is not None:
            oracle = self.oracle_cost
            if oracle.ndim == 3:
                oracle = oracle.unsqueeze(1)
            oracle = oracle.to(device=value.device, dtype=value.dtype)
            if oracle.shape[0] != value.shape[0] or oracle.shape[-2:] != value.shape[-2:]:
                raise RuntimeError(
                    f"oracle cost shape {tuple(oracle.shape)} does not match the predicted field {tuple(value.shape)}"
                )
            dx, dy = field_gradient(oracle)
            width = int(self.encoder.width)
            features = torch.cat([features[:, :width], oracle, dx, dy], dim=1)
        return torch.cat([features, terrain], dim=1), global_features

    def clean_residual(
        self,
        residual: torch.Tensor,
        reference: torch.Tensor,
        encoded: tuple[torch.Tensor, torch.Tensor],
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        local_map, global_features = encoded
        return self.velocity_net(residual, reference, local_map, global_features, start, goal, preference, time)

    def velocity(
        self,
        residual: torch.Tensor,
        reference: torch.Tensor,
        encoded: tuple[torch.Tensor, torch.Tensor],
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        predicted = self.clean_residual(residual, reference, encoded, start, goal, preference, time)
        if self.variant == "velocity":
            return predicted
        denominator = (1.0 - time).clamp(min=1.0e-4)
        while denominator.ndim < predicted.ndim:
            denominator = denominator.unsqueeze(-1)
        return (predicted - residual) / denominator

    def flow_batch(
        self,
        expert: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample the linear path. Returns r_t, target velocity, time, reference, and prior noise."""
        residual, reference = interior_residual(expert, start, goal)
        target_state = residual[:, 1:-1, :]
        noise = sample_prior(
            expert.shape[0],
            target_state.shape[1],
            self.sigma,
            self.prior,
            self.prior_controls,
            device=expert.device,
            dtype=expert.dtype,
        )
        uniform = torch.rand(expert.shape[0], 1, device=expert.device, dtype=expert.dtype)
        # The lateral baseline divides by (1-t). Keep that factor bounded.
        # Direct velocity matching is finite at t=1, so it uses the full interval.
        time = uniform * (0.9 if self.variant == "lateral" else 1.0)
        state = (1.0 - time[:, :, None]) * noise + time[:, :, None] * target_state
        target_velocity = target_state - noise
        return state, target_velocity, time, reference, noise

    def terminal_residual(self, state: torch.Tensor, velocity: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        """r_t + (1 - t) v, the implied residual at t=1."""
        scale = 1.0 - time
        while scale.ndim < velocity.ndim:
            scale = scale.unsqueeze(-1)
        return state + scale * velocity

    def loss_parts(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        expert: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Matching loss plus normalized geometric terms on r_t + (1 - t) v."""
        encoded = self.encode(terrain, start, goal, preference)
        state, target_velocity, time, reference, noise = self.flow_batch(expert, start, goal)
        parts: dict[str, torch.Tensor] = {}
        if self.variant == "lateral":
            clean = self.clean_residual(state, reference, encoded, start, goal, preference, time)
            residual, _reference = interior_residual(expert, start, goal)
            matching = (clean - residual[:, 1:-1, :]).pow(2).mean()
            parts["matching"] = matching
            if self.risk_loss_weight == 0.0:
                total = matching
            else:
                imitation = self._risk_imitation(clean, reference, terrain, expert)
                parts["risk_imitation"] = imitation
                parts["weighted_risk_imitation"] = self.risk_loss_weight * imitation
                total = matching + parts["weighted_risk_imitation"]
        else:
            predicted = self.velocity(state, reference, encoded, start, goal, preference, time)
            matching = (predicted - target_velocity).pow(2).mean()
            parts["matching"] = matching
            terminal = self.terminal_residual(state, predicted, time)
            if self.geometry_target == "integrated":
                steps = int(self.geometry_integrate_steps or self.preference_integrate_steps)
                rolled = self._rollout(encoded, start, goal, preference, noise, steps)
                geometric = self._geometric_terms(terminal, reference, terrain, expert, path=rolled)
            elif self.geometry_target == "terminal":
                geometric = self._geometric_terms(terminal, reference, terrain, expert)
            else:
                raise ValueError("geometry_target must be terminal or integrated")
            parts.update(geometric)
            total = matching + geometric["weighted_total"]
        parts["total"] = total
        return total, parts

    def loss(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        expert: torch.Tensor,
        patch_id: list[str] | None = None,
        pair_id: list[str] | None = None,
        cost_to_go: torch.Tensor | None = None,
    ) -> torch.Tensor:
        total, parts = self.loss_parts(terrain, start, goal, preference, expert)
        if self.value_loss_weight > 0.0:
            if cost_to_go is None or self.predicted_cost is None:
                raise RuntimeError("value loss needs value guidance and a cached cost-to-go target")
            target = cost_to_go.float()
            if target.ndim == 3:
                target = target.unsqueeze(1)
            value_mse = (self.predicted_cost - target).pow(2).mean()
            parts["value"] = value_mse
            parts["weighted_value"] = self.value_loss_weight * value_mse
            total = total + parts["weighted_value"]
        if self.preference_rank_weight > 0.0 and patch_id is not None and pair_id is not None and self.variant == "velocity":
            rank = self._preference_rank(terrain, start, goal, preference, expert, patch_id, pair_id)
            parts["preference_rank"] = rank
            parts["weighted_preference_rank"] = self.preference_rank_weight * rank
            total = total + parts["weighted_preference_rank"]
        if self.value_share_cap is not None and "weighted_value" in parts:
            cap = parts["matching"].detach() * float(self.value_share_cap)
            weighted = parts["weighted_value"]
            scale = torch.clamp(cap / weighted.detach().clamp(min=1.0e-8), max=1.0)
            total = total + weighted * (scale - 1.0)
            parts["weighted_value"] = weighted * scale
            parts["value_scale"] = scale
        parts["total"] = total
        denom = total.detach().abs().clamp(min=1.0e-12)
        zero = total.detach().new_zeros(())
        parts["share_matching"] = parts["matching"].detach() / denom
        parts["share_value"] = parts.get("weighted_value", zero).detach() / denom
        parts["share_geometry"] = parts.get("weighted_total", zero).detach() / denom
        parts["share_preference"] = parts.get("weighted_preference_rank", zero).detach() / denom
        self.last_loss_parts = {name: float(value.detach().cpu()) for name, value in parts.items()}
        return total

    def _preference_rank(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        expert: torch.Tensor,
        patch_id: list[str],
        pair_id: list[str],
    ) -> torch.Tensor:
        """Match expert risk and length differences on the integrated trajectory.

        Rows that share a patch, start, and goal use one prior sample. The
        flow is integrated for preference_integrate_steps. The one-step
        terminal residual is not the ranking path.
        """
        groups: dict[tuple[str, str], list[int]] = {}
        for index, key in enumerate(zip(patch_id, pair_id)):
            groups.setdefault((str(key[0]), str(key[1])), []).append(index)
        chosen_groups = []
        with _autocast_off(terrain):
            terrain = terrain.float()
            start = start.float()
            goal = goal.float()
            preference = preference.float()
            expert = expert.float()
            for indices in groups.values():
                if len(indices) < 2:
                    continue
                chosen = torch.tensor(indices, device=terrain.device, dtype=torch.long)
                group_preference = preference[chosen]
                if group_preference.reshape(-1).unique().numel() < 2:
                    continue
                group_start = start[chosen]
                group_goal = goal[chosen]
                if not torch.allclose(group_start, group_start[:1]) or not torch.allclose(group_goal, group_goal[:1]):
                    continue
                chosen_groups.append(chosen)
            if not chosen_groups:
                return terrain.new_zeros(())
            selected = torch.cat(chosen_groups, dim=0)
            noise = terrain.new_zeros(selected.shape[0], self.waypoints - 2, 2)
            cursor = 0
            for chosen in chosen_groups:
                count = chosen.shape[0]
                draw = sample_prior(
                    1,
                    self.waypoints - 2,
                    self.sigma,
                    self.prior,
                    self.prior_controls,
                    device=terrain.device,
                    dtype=terrain.dtype,
                )
                noise[cursor : cursor + count] = draw
                cursor += count
            path = self._integrate_paths(
                terrain[selected], start[selected], goal[selected], preference[selected], noise
            )
            penalties = []
            cursor = 0
            for chosen in chosen_groups:
                count = chosen.shape[0]
                generated = path[cursor : cursor + count]
                expert_path = expert[chosen]
                penalties.append(
                    preference_difference_loss(
                        accumulated_risk(generated, terrain[chosen]),
                        path_length(generated),
                        accumulated_risk(expert_path, terrain[chosen]),
                        path_length(expert_path),
                        preference[chosen],
                    )
                )
                cursor += count
        return torch.stack(penalties).mean()

    def _integrate_paths(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encode(terrain, start, goal, preference)
        reference = reference_line(start, goal, self.waypoints)

        def velocity_fn(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            return self.velocity(state, reference, encoded, start, goal, preference, time)

        state, _saved = integrate(velocity_fn, noise, self.preference_integrate_steps, "euler")
        return reconstruct(reference, state)

    def regression_loss(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        expert: torch.Tensor,
    ) -> torch.Tensor:
        """Same terrain conditioning, trained to predict the expert residual in one step."""
        encoded = self.encode(terrain, start, goal, preference)
        residual, reference = interior_residual(expert, start, goal)
        zeros = torch.zeros_like(residual[:, 1:-1, :])
        # The 2D head is trained as a residual map at t=0. The lateral baseline
        # still emits the clean residual, which the old regression queried at t=1.
        filled = 0.0 if self.variant == "velocity" else 1.0
        time = torch.full((expert.shape[0], 1), filled, device=expert.device, dtype=expert.dtype)
        predicted = self.clean_residual(zeros, reference, encoded, start, goal, preference, time)
        return (predicted - residual[:, 1:-1, :]).pow(2).mean()

    def _rollout(
        self,
        encoded: tuple[torch.Tensor, torch.Tensor],
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        noise: torch.Tensor,
        steps: int,
    ) -> torch.Tensor:
        """Euler integration from the prior. The encoded map is reused, so this stays differentiable."""
        reference = reference_line(start, goal, self.waypoints)

        def velocity_fn(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            return self.velocity(state, reference, encoded, start, goal, preference, time)

        state, _saved = integrate(velocity_fn, noise, int(steps), "euler")
        return reconstruct(reference, state)

    def _geometric_terms(
        self,
        terminal: torch.Tensor,
        reference: torch.Tensor,
        terrain: torch.Tensor,
        expert: torch.Tensor,
        path: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Unweighted raw terms, normalized terms, and weighted normalized terms.

        Weights multiply the normalized terms. Raw terms stay in the log so a
        weight can be checked against the quantity it scales.
        """
        names = ("oob", "obstacle", "integrated_risk", "excess_length", "smoothness")
        weights = {
            "oob": self.oob_loss_weight,
            "obstacle": self.obstacle_loss_weight,
            "integrated_risk": self.risk_loss_weight,
            "excess_length": self.length_loss_weight,
            "smoothness": self.smoothness_weight,
        }
        zero = terminal.new_zeros(())
        if all(weight == 0.0 for weight in weights.values()):
            terms = {name: zero for name in names}
            terms.update({f"{name}_normalized": zero for name in names})
            terms.update({f"weighted_{name}": zero for name in names})
            terms["weighted_total"] = zero
            return terms
        if path is None:
            path = reconstruct(reference, terminal)
        raw = trajectory_penalties(
            path,
            terrain,
            expert,
            spacing_m=self.pixel_spacing_m,
            clearance_margin_m=self.clearance_margin_m,
        )
        terms: dict[str, torch.Tensor] = {}
        weighted_total = zero
        for name in names:
            terms[name] = raw[name]
            normalized = raw[f"{name}_normalized"]
            terms[f"{name}_normalized"] = normalized
            weighted = weights[name] * normalized
            terms[f"weighted_{name}"] = weighted
            weighted_total = weighted_total + weighted
        terms["weighted_total"] = weighted_total
        return terms

    def _geometric_penalty(
        self,
        terminal: torch.Tensor,
        reference: torch.Tensor,
        terrain: torch.Tensor,
        expert: torch.Tensor,
    ) -> torch.Tensor:
        return self._geometric_terms(terminal, reference, terrain, expert)["weighted_total"]

    def _risk_imitation(
        self,
        clean: torch.Tensor,
        reference: torch.Tensor,
        terrain: torch.Tensor,
        expert: torch.Tensor,
    ) -> torch.Tensor:
        """Match bilinear-sampled risk along the predicted path to the expert path.

        Risk is terrain channel 3 and stays in [0, 1]. Out-of-bounds samples
        are excluded, so a point outside the patch is not treated as zero risk.
        """
        with _autocast_off(clean):
            predicted = reconstruct(reference.float(), clean.float())
            risk_map = terrain.float()[:, 3:4]
            expert_float = expert.float()
            predicted_risk, predicted_inside = sample_local_features(risk_map, predicted)
            expert_risk, expert_inside = sample_local_features(risk_map, expert_float)
            mask = predicted_inside * expert_inside
            return ((predicted_risk - expert_risk).pow(2) * mask).sum() / mask.sum().clamp(min=1.0)

    def predict_residual(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
    ) -> torch.Tensor:
        encoded = self.encode(terrain, start, goal, preference)
        reference = reference_line(start, goal, self.waypoints)
        zeros = terrain.new_zeros(terrain.shape[0], self.waypoints - 2, 2)
        filled = 0.0 if self.variant == "velocity" else 1.0
        time = terrain.new_full((terrain.shape[0], 1), filled)
        predicted = self.clean_residual(zeros, reference, encoded, start, goal, preference, time)
        return reconstruct(reference, predicted)

    @torch.no_grad()
    def generate(
        self,
        terrain: torch.Tensor,
        start: torch.Tensor,
        goal: torch.Tensor,
        preference: torch.Tensor,
        *,
        steps: int,
        method: str,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Integrate from t=0 to t=1. Terrain is encoded once.

        Returns the full 256-point trajectory and interior states at
        t = 0, 0.25, 0.5, 0.75, 1.
        """
        if steps < 1:
            raise ValueError("steps must be positive")
        if method not in {"euler", "heun"}:
            raise ValueError("method must be euler or heun")
        encoded = self.encode(terrain, start, goal, preference)
        reference = reference_line(start, goal, self.waypoints)

        def velocity_fn(state: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            return self.velocity(state, reference, encoded, start, goal, preference, time)

        state, saved = integrate(velocity_fn, noise, steps, method)
        trajectory = reconstruct(reference, state)
        frames = [reconstruct(reference, saved[mark]) for mark in (0.0, 0.25, 0.5, 0.75, 1.0)]
        return trajectory, frames


def integrate(
    velocity_fn,
    state: torch.Tensor,
    steps: int,
    method: str,
) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """Integrate d(state)/dt = velocity from t=0 to t=1.

    velocity_fn receives the current state and a [B, 1] time tensor.
    Heun is used for every step except the last. The last step is Euler, so
    the velocity (f - r_t) / (1 - t) is never evaluated at t=1.
    Snapshots are the actual integrator states at 0, 0.25, 0.5, 0.75, and 1.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if method not in {"euler", "heun"}:
        raise ValueError("method must be euler or heun")
    dt = 1.0 / float(steps)
    saved = {0.0: state.clone()}
    taken: set[float] = set()
    marks = (0.25, 0.5, 0.75)
    for index in range(steps):
        previous = state
        previous_time = index * dt
        time = state.new_full((state.shape[0], 1), previous_time)
        velocity = velocity_fn(state, time)
        if method == "euler" or index == steps - 1:
            state = state + dt * velocity
        else:
            proposed = state + dt * velocity
            next_time = state.new_full((state.shape[0], 1), (index + 1) * dt)
            velocity_next = velocity_fn(proposed, next_time)
            state = state + dt * 0.5 * (velocity + velocity_next)
        reached = (index + 1) * dt
        for mark in marks:
            if mark in taken or mark > reached + 1e-8 or mark <= previous_time:
                continue
            alpha = (mark - previous_time) / max(reached - previous_time, 1e-12)
            saved[mark] = (previous + alpha * (state - previous)).clone()
            taken.add(mark)
    saved[1.0] = state.clone()
    return state, saved


def interpolate_controls(controls: torch.Tensor, length: int) -> torch.Tensor:
    """Linear interpolation from coarse control points onto interior waypoints."""
    count, knots, channels = controls.shape
    if knots == length:
        return controls
    if knots < 2:
        raise ValueError("a correlated prior needs at least two control points")
    positions = torch.linspace(0, knots - 1, length, device=controls.device, dtype=controls.dtype)
    left = positions.floor().long().clamp(max=knots - 1)
    right = (left + 1).clamp(max=knots - 1)
    weight = (positions - left.to(dtype=positions.dtype)).view(1, length, 1)
    return controls[:, left, :] * (1.0 - weight) + controls[:, right, :] * weight


def sample_prior(
    batch: int,
    length: int,
    sigma: float,
    prior: str,
    controls: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Interior residual noise. Correlated draws share the training and inference sampler."""
    if prior not in {"independent", "correlated"}:
        raise ValueError("prior must be independent or correlated")
    if generator is None:
        if prior == "independent":
            noise = torch.randn(batch, length, 2, device=device, dtype=dtype)
        else:
            knots = torch.randn(batch, int(controls), 2, device=device, dtype=dtype)
            noise = interpolate_controls(knots, length)
    else:
        width = length if prior == "independent" else int(controls)
        drawn = torch.randn(batch, width, 2, generator=generator, dtype=torch.float32)
        drawn = drawn.to(device=device, dtype=dtype)
        noise = drawn if prior == "independent" else interpolate_controls(drawn, length)
    return noise * float(sigma)


def pair_noise_seed(base_seed: int, patch_id: str, pair_id: str) -> int:
    """One seed per start-goal pair, shared by every beta."""
    import hashlib

    digest = hashlib.sha256(f"{int(base_seed)}:{patch_id}:{pair_id}".encode()).digest()
    return int.from_bytes(digest[:4], "little") % (2**31 - 1)


HIERARCHY_PREFIXES = ("encoder.levels.", "encoder.hierarchy.")


def load_matching_state_dict(model: torch.nn.Module, state: dict) -> list[str]:
    """Load a checkpoint, allowing the newer hierarchical encoder layers to be absent.

    A geometry checkpoint saved before the stride-2 maps has no ``encoder.levels``
    or ``encoder.hierarchy`` tensors. Those layers stay at initialization, and
    the hierarchy convolution is zero, so the loaded local map matches the
    checkpoint. Any other missing or unexpected key is an error.
    """
    incompatible = model.load_state_dict(state, strict=False)
    missing = [key for key in incompatible.missing_keys if not key.startswith(HIERARCHY_PREFIXES)]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the model. missing={missing} unexpected={unexpected}")
    return list(incompatible.missing_keys)


def initial_noise(
    batch: int,
    waypoints: int,
    sigma: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    prior: str = "independent",
    controls: int = 16,
) -> torch.Tensor:
    """CPU-seeded prior so the same seed matches across devices."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    return sample_prior(
        batch,
        int(waypoints) - 2,
        sigma,
        prior,
        controls,
        device=device,
        dtype=dtype,
        generator=generator,
    )
