"""Offline perturbation and feedback for registered RGB and 3D grids."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from model import EPS


@dataclass
class SpatialMutation:
    residual_maps: torch.Tensor
    defect_masks: torch.Tensor
    image_ids: torch.Tensor
    stats: dict


def _blob_templates() -> tuple[list[list[tuple[int, int]]], list[int]]:
    """Pinpoints and connected spots or cracks of at most eight patches."""
    compact = [(0, 0), (0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1)]
    straight = [(0, 0)] + [(0, (index + 1) // 2 * (-1)**index) for index in range(1, 8)]
    kinked = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (1, 4), (2, 4), (2, 5)]
    groups = (
        [straight[:1]],
        [straight[:2], straight[:3], compact[:3]],
        [compact[:size] for size in range(4, 9)],
        [path[:size] for path in (straight, kinked) for size in range(5, 9)],
    )
    footprints, tags = [], []
    for scale, group in enumerate(groups):
        seen = set()
        for path in group:
            for transpose in (False, True):
                for row_sign, column_sign in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                    footprint = [(row_sign * (x if transpose else y), column_sign * (y if transpose else x))
                                 for y, x in path]
                    key = tuple(sorted(footprint))
                    if key not in seen:
                        seen.add(key)
                        footprints.append(footprint)
                        tags.append(scale)
    return footprints, tags


class SpatialBlobFuzzingEngine:
    """Forge localized residual maps using frozen foreground geometry and LOO queries."""

    channels = ("rgb", "xyz", "fused")
    scale_names = ("pinpoint", "small", "medium", "crack")

    def __init__(self, model, features, normal_maps, options, component, seed):
        if component not in {"full_fuzzmad", "open_loop", "no_oracle", "no_desync"}:
            raise ValueError(f"Unknown variant: {component}")
        self.open_loop = component == "open_loop"
        if normal_maps.ndim != 4 or normal_maps.shape[1] != 9 or normal_maps.shape[-1] != normal_maps.shape[-2]:
            raise ValueError("Spatial fuzzing requires nine-channel square LOO residual grids")
        self.model = model
        self.normal_maps = normal_maps.detach()
        self.grid = normal_maps.shape[-1]
        self.patch_count = self.grid**2
        self.device = normal_maps.device
        self.options = options
        self.oracle = component not in {"open_loop", "no_oracle"}
        self.desync = component not in {"open_loop", "no_desync"}
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.features = torch.stack([features[name].detach() for name in self.channels[:2]], dim=2)
        self.paired = self.normal_maps[:, 8].flatten(1).bool()
        self.groups = model.normal_groups
        if self.features.shape[:2] != self.paired.shape or self.groups.shape != self.paired.shape:
            raise ValueError("Spatial fuzzing needs aligned inputs, residual maps, and LOO groups")
        self.locations = self.paired.nonzero()
        if len(self.locations) < 2:
            raise ValueError("Spatial fuzzing requires at least two paired foreground patches")
        self.centers = self._coordinates(self.locations[:, 1])
        self.local = self._local_neighbors()
        self.feature_bounds, self.bounds = self._measure_drift()
        self.proposal_exponent = 1.0

        footprints, tags = _blob_templates()
        self.scales = torch.tensor(tags, device=self.device)
        self.template_lengths = torch.tensor([len(path) for path in footprints], device=self.device)
        extent = int(max(map(len, footprints)))
        padded = [path + [(0, 0)] * (extent - len(path)) for path in footprints]
        self.offsets = torch.tensor(padded, device=self.device)
        self.active = torch.arange(extent, device=self.device) < self.template_lengths[:, None]
        self.feasible = self._feasible_placements()
        placements = [(self.feasible & (self.scales[:, None] == scale)).nonzero()
                      for scale in range(1, len(self.scale_names))]
        self.blob_placements = [rows for rows in placements if len(rows)]

        # Seven sign bits yield 128 buckets over standardized residual shifts and the scale tag.
        self.bits = 2 ** torch.arange(7, device=self.device)
        self.buckets = torch.arange(128, device=self.device)
        self.diagnostic_seed = seed
        diagnostic_rng = torch.Generator(device=self.device).manual_seed(self.diagnostic_seed)
        self.planes = torch.randn((8 + len(self.scale_names), 7), device=self.device, generator=diagnostic_rng,
                                  dtype=normal_maps.dtype)
        # Preserve the original shell proposal stream, which began after this draw.
        self.rng.set_state(diagnostic_rng.get_state())
        self.counts = torch.zeros((3, 128), device=self.device, dtype=torch.long)
        self.coverage_hits = options.get("coverage_hits", 3)
        self.queue = torch.empty((0, 2), device=self.device, dtype=torch.long)
        self.priorities = normal_maps.new_empty(0)
        self.replay = SpatialMutation(normal_maps[:0], self.paired[:0].reshape(0, self.grid, self.grid),
                                      self.locations[:0, 0], {})

    def _coordinates(self, patch: torch.Tensor) -> torch.Tensor:
        return torch.stack((patch // self.grid, patch % self.grid), dim=-1)

    def _local_neighbors(self) -> torch.Tensor:
        image_ids = self.locations[:, 0]
        # Prefer nearby foreground tokens on the same normal image.
        spatial = (self.centers[:, None] - self.centers[None]).square().sum(dim=-1)
        distance = spatial + (image_ids[:, None] != image_ids[None]) * (2 * self.patch_count)
        distance.fill_diagonal_(torch.iinfo(distance.dtype).max)
        count = min(self.options["local_neighbors"], len(self.locations) - 1)
        return distance.topk(count, dim=1, largest=False).indices

    def _measure_drift(self) -> tuple[tuple[float, float], tuple[float, float]]:
        image, patch = self.locations.T
        neighbor_image, neighbor_patch = self.locations[self.local[:, 0]].T
        values = F.normalize(self.features[image, patch], dim=-1, eps=EPS)
        neighbor_values = F.normalize(self.features[neighbor_image, neighbor_patch], dim=-1, eps=EPS)
        chord = torch.linalg.vector_norm(values - neighbor_values, dim=-1).flatten()
        feature_inner = float((0.25 * chord.quantile(0.25)).clamp(0.015, 0.20))
        feature_outer = float((1.75 * chord.quantile(0.95)).clamp(4 * feature_inner, 0.95))

        # Use adjacent normal foreground residuals, already scored out of fold.
        residual = self.normal_maps[:, :8].flatten(2).transpose(1, 2)
        drift = (residual[image, patch] - residual[neighbor_image, neighbor_patch]).square().mean(dim=-1).sqrt()
        inner = float(drift.quantile(0.35).clamp_min(0.04))
        outer = float((1.25 * drift.quantile(0.95)).clamp_min(2.25 * inner))
        return (feature_inner, feature_outer), (inner, outer)

    def _footprint(self, templates: torch.Tensor, centers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = self.centers[centers][..., None, :] + self.offsets[templates]
        inside = ((positions >= 0) & (positions < self.grid)).all(dim=-1)
        safe = positions.clamp(0, self.grid - 1)
        return safe[..., 0] * self.grid + safe[..., 1], inside

    def _feasible_placements(self) -> torch.Tensor:
        templates = torch.arange(len(self.offsets), device=self.device)[:, None]
        centers = torch.arange(len(self.locations), device=self.device)[None, :]
        patches, inside = self._footprint(templates, centers)
        valid = inside & self.paired[self.locations[:, 0][None, :, None], patches]
        return (valid | ~self.active[:, None]).all(dim=-1)

    def _coverage(self) -> torch.Tensor:
        return self.counts.clamp(max=self.coverage_hits).float().mean(dim=-1) / self.coverage_hits

    def _power(self) -> torch.Tensor:
        if not self.desync:
            return self.normal_maps.new_full((2,), 0.5)
        weights = (1 + self.options["power_epsilon"] - self._coverage()[:2]).pow(self.options["power_gamma"])
        return weights / weights.sum()

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self.device, generator=self.rng)

    def _integers(self, bound: int, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randint(bound, shape, device=self.device, generator=self.rng)

    @staticmethod
    def _sphere_step(values: torch.Tensor, direction: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Move by the requested Euclidean chord length on the unit sphere."""
        direction = direction - (direction * values).sum(dim=-1, keepdim=True) * values
        tangent = F.normalize(direction, dim=-1, eps=EPS)
        chord = delta.reshape(len(values), -1, 1).clamp(max=2.0)
        cosine = 1.0 - 0.5 * chord.square()
        sine = chord * (1.0 - 0.25 * chord.square()).clamp_min(0).sqrt()
        return F.normalize(cosine * values + sine * tangent, dim=-1, eps=EPS)

    def _reuse_placements(self, proposals: torch.Tensor, *, pinpoint: bool) -> None:
        if len(self.queue) and len(proposals) > 1:
            family = ((self.queue[:, 0] == 0) == pinpoint).nonzero(as_tuple=True)[0]
            if len(family):
                count = len(proposals) // 2
                sampled = torch.multinomial(self.priorities[family], count, replacement=True, generator=self.rng)
                proposals[:count] = self.queue[family[sampled]]

    def _draw_placements(self, count: int, pinpoint_count: int) -> torch.Tensor:
        centers = self._integers(len(self.locations), (pinpoint_count,))
        pinpoints = torch.stack((torch.zeros_like(centers), centers), dim=1)
        if self.open_loop:
            return pinpoints
        self._reuse_placements(pinpoints, pinpoint=True)
        blob_count = count - pinpoint_count
        if not self.blob_placements or not blob_count:
            return pinpoints
        # Sample only usable scale families. Narrow masks can still support spots.
        scales = self._integers(len(self.blob_placements), (blob_count,))
        blobs = self.blob_placements[0][self._integers(len(self.blob_placements[0]), (blob_count,))]
        for scale, admissible in enumerate(self.blob_placements[1:], 1):
            draw = admissible[self._integers(len(admissible), (blob_count,))]
            blobs = torch.where((scales == scale)[:, None], draw, blobs)
        self._reuse_placements(blobs, pinpoint=False)
        selected = torch.cat((pinpoints, blobs))
        return selected[torch.randperm(count, device=self.device, generator=self.rng)]

    def _splice_donors(
        self, placements: torch.Tensor, target_patches: torch.Tensor, active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        template, center = placements.T
        count = len(center)
        # A translated footprint preserves the spatial relationships within a donor patch.
        candidates = self._integers(len(self.locations), (count, 24))
        donor_patches, _ = self._footprint(template[:, None], candidates)
        donor_images = self.locations[candidates, 0]
        target_images = self.locations[center, 0]
        target_groups = self.groups[target_images[:, None], target_patches]
        donor_groups = self.groups[donor_images[..., None], donor_patches]
        admitted = ((donor_groups != target_groups[:, None]) | ~active[:, None]).all(dim=-1)
        extent = self.offsets[template].abs().amax(dim=(1, 2))
        separated = (self.centers[candidates] - self.centers[center, None]).abs().amax(dim=-1)
        separated = separated > (extent[:, None] + 1).clamp_min(3)
        eligible = self.feasible[template[:, None], candidates] & admitted & separated
        choice = eligible.long().argmax(dim=1)
        rows = torch.arange(count, device=self.device)
        return donor_images[rows, choice], donor_patches[rows, choice], eligible.any(dim=1)

    def _mutate(
        self, placements: torch.Tensor, power: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        count = len(placements)
        templates, centers = placements.T
        images, anchor_patches = self.locations[centers].T
        positions, _ = self._footprint(templates, centers)
        active = self.active[templates]
        image_ids, patch_ids = images[rows], positions[rows, columns]
        values = self.features[image_ids, patch_ids]
        if not count:
            empty = torch.empty(0, device=self.device, dtype=torch.bool)
            return values, image_ids, patch_ids, empty.reshape(0, 2), empty, empty
        # Preserve the cached norm of each DINO layer. Shrinking a concatenated
        # three-layer token to unit norm would itself create a residual anomaly.
        layers = values.unflatten(-1, (3, self.model.channels_per_layer))
        unit = F.normalize(layers, dim=-1, eps=EPS)
        layer_norm = torch.linalg.vector_norm(layers, dim=-1, keepdim=True)
        low, high = self.feature_bounds
        q = self._rand((count,)).pow(self.proposal_exponent)
        amplitude = low * (high / low)**q

        if self.open_loop:
            noise = torch.randn(unit.shape, device=self.device, generator=self.rng, dtype=unit.dtype)
            noise_scale = amplitude[rows, None, None, None] / math.sqrt(unit.shape[-1])
            trial = F.normalize(unit + noise * noise_scale, dim=-1, eps=EPS)
            affected = torch.ones((count, 2), device=self.device, dtype=torch.bool)
            desync = torch.zeros(count, device=self.device, dtype=torch.bool)
            return (trial * layer_norm).flatten(-2), image_ids, patch_ids, affected, desync, desync

        coins = self._rand((count,))
        desync = (coins < 0.5) & self.desync
        sensors = torch.multinomial(power, count, replacement=True, generator=self.rng)
        affected = ~desync[:, None] | (sensors[:, None] == torch.arange(2, device=self.device))
        local_choices = self._integers(self.local.shape[1], (count,))
        locals_ = self.local[centers, local_choices]
        donor_image, donor_patch = self.locations[locals_].T
        donor_layers = self.features[donor_image, donor_patch].unflatten(-1, layers.shape[-2:])
        anchor_layers = self.features[images, anchor_patches].unflatten(-1, layers.shape[-2:])
        direction = F.normalize(donor_layers, dim=-1, eps=EPS) - F.normalize(anchor_layers, dim=-1, eps=EPS)
        sign = 2 * self._integers(2, (count, 1, 1, 1)) - 1
        strength = amplitude[rows]
        signed = (sign * direction)[rows].flatten(1, 2)
        advanced = self._sphere_step(unit.flatten(1, 2), signed, strength[:, None]).unflatten(1, (2, 3))
        advanced = (advanced * layer_norm).flatten(-2)
        splice = torch.zeros_like(desync)
        requested = desync & (self._rand((count,)) < 0.5)
        targets = requested.nonzero(as_tuple=True)[0]
        if len(targets):
            donor_images, donor_patches, eligible = self._splice_donors(placements[targets], positions[targets],
                                                                       active[targets])
            splice[targets] = eligible
            donor_index = torch.full((count,), -1, device=self.device, dtype=torch.long)
            donor_index[targets] = torch.arange(len(targets), device=self.device)
            changing_rows = splice[rows]
            donor_rows = donor_index[rows[changing_rows]]
            donor_cols = columns[changing_rows]
            advanced[changing_rows] = self.features[donor_images[donor_rows], donor_patches[donor_rows, donor_cols]]
        return torch.where(affected[rows, :, None], advanced, values), image_ids, patch_ids, affected, desync, splice

    def _hash(self, signatures: torch.Tensor) -> torch.Tensor:
        return ((signatures @ self.planes >= 0).long() * self.bits).sum(dim=-1)

    def _register(self, channel: int, signatures: torch.Tensor) -> torch.Tensor:
        encoded = self._hash(signatures)
        counts = self.counts[channel]
        novel = counts[encoded] < self.coverage_hits
        counts.add_((encoded[:, None] == self.buckets).sum(dim=0))
        return novel

    def _signatures(self, placements: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
        tags = self.scales[placements[:, 0]]
        spatial_tag = 0.35 * F.one_hot(tags, num_classes=len(self.scale_names)).to(shift.dtype)
        return torch.cat((shift, spatial_tag), dim=-1)

    def _record_coverage(self, placements: torch.Tensor, shift: torch.Tensor, affected: torch.Tensor) -> torch.Tensor:
        signature = self._signatures(placements, shift)
        novel = self._register(2, signature)
        for sensor in range(2):
            branch = signature[affected[:, sensor]].clone()
            other = 1 - sensor
            branch[:, 3 * other:3 * other + 3] = 0
            novel[affected[:, sensor]] |= self._register(sensor, branch)
        return novel

    def _record_feedback(
        self, placements: torch.Tensor, maps: torch.Tensor, masks: torch.Tensor, shift: torch.Tensor,
        affected: torch.Tensor,
    ) -> None:
        novel = self._record_coverage(placements, shift, affected)
        was_training = self.model.training
        self.model.eval()
        try:
            logits = self.model.refiner(maps).squeeze(1)
        finally:
            self.model.train(was_training)
        point_count = masks.sum(dim=(1, 2))
        score = (logits * masks).sum(dim=(1, 2)) / point_count
        temperature = self.options["uncertainty_margin"]
        uncertain = score.abs() <= temperature
        interesting = novel | uncertain
        priority = 1 + novel.float() + (-score.abs() / temperature).exp()
        cap = self.options["queue_size"]
        self.queue = torch.cat((self.queue, placements[interesting]))[-cap:]
        self.priorities = torch.cat((self.priorities, priority[interesting]))[-cap:]

    def retained(self) -> SpatialMutation:
        return self.replay

    @torch.no_grad()
    def explore(self, round_index: int) -> SpatialMutation:
        count = self.options["batch_size"]
        power = self._power()
        pinpoint_count = count
        if not self.open_loop:
            # Reserve the shape quota before filtering or reuse of retained placements.
            fraction = 0.4
            pinpoint_count = round(round_index * count * fraction) - round((round_index - 1) * count * fraction)
        placements = self._draw_placements(count, pinpoint_count)
        placed = len(placements)
        geometry_rejected = count - placed
        templates, centers = placements.T
        active = self.active[templates]
        rows, columns = active.nonzero(as_tuple=True)
        trial, image_ids, patch_ids, affected, desync, splice = self._mutate(
            placements, power, rows, columns
        )
        proposed = self.model.residual_from_tokens(trial[:, 0], trial[:, 1], image_ids, patch_ids)
        base_images = self.locations[centers, 0]
        maps = self.normal_maps[base_images].flatten(2).transpose(1, 2).contiguous()
        original = self.normal_maps[:, :8].flatten(2).transpose(1, 2)[image_ids, patch_ids]
        offset = proposed - original
        shifts = self.normal_maps.new_zeros((placed, active.shape[1], 8))
        shifts[rows, columns] = offset
        sizes = self.template_lengths[templates]
        delta = shifts.square().mean(dim=-1).sqrt().sum(dim=1) / sizes
        inner, outer = self.bounds
        low, high = delta < inner, delta > outer
        accepted = ~(low | high) if self.oracle else torch.ones_like(low)
        inner_rejected, outer_rejected = (int(low.sum()), int(high.sum())) if self.oracle else (0, 0)
        exponent = self.proposal_exponent
        if self.oracle:
            # Bias subsequent tangent strengths toward the under-exercised bound.
            imbalance = (outer_rejected - inner_rejected) / count
            self.proposal_exponent = min(4.0, max(0.25, exponent * math.exp(0.7 * imbalance)))

        maps[rows, patch_ids, :8] = proposed
        masks = torch.zeros((placed, self.patch_count), device=self.device, dtype=torch.bool)
        masks[rows, patch_ids] = True
        maps = maps.transpose(1, 2).reshape(placed, 9, self.grid, self.grid)
        masks = masks.reshape(placed, self.grid, self.grid)
        selected = accepted
        maps = maps[selected].contiguous()
        masks = masks[selected]
        accepted_images = base_images[selected]
        if len(maps):
            if not self.open_loop:
                mean_shift = shifts.sum(dim=1) / sizes[:, None]
                self._record_feedback(placements[selected], maps, masks, mean_shift[selected], affected[selected])
            cap = self.options["queue_size"]
            self.replay = SpatialMutation(torch.cat((self.replay.residual_maps, maps))[-cap:],
                                          torch.cat((self.replay.defect_masks, masks))[-cap:],
                                          torch.cat((self.replay.image_ids, accepted_images))[-cap:], {})

        stats = {
            "round": round_index,
            "proposed": count,
            "geometry_rejected": geometry_rejected,
            "inner_rejected": inner_rejected,
            "outer_rejected": outer_rejected,
            "accepted": len(maps),
            "desync": int(desync[selected].sum()),
            "spliced": int(splice[selected].sum()),
            "bounds": self.bounds,
            "step_exponent": exponent,
            "coverage": dict(zip(self.channels, self._coverage().tolist())),
            "power": dict(zip(self.channels[:2], power.tolist())),
        }
        return SpatialMutation(maps, masks, accepted_images, stats)
