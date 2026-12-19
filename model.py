"""Frozen retrieval, paired residual maps and the two-branch spatial refiner."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-6


def gaussian_kernel(sigma: float) -> torch.Tensor:
    if not sigma:
        return torch.ones(1)
    width = math.ceil(3 * sigma)
    x = torch.arange(-width, width + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    return kernel / kernel.sum()


def _smooth(values: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    pad = kernel.numel() // 2
    if not pad:
        return values
    values = F.conv2d(F.pad(values, (pad, pad, 0, 0), mode="replicate"), kernel[None, None, None, :])
    return F.conv2d(F.pad(values, (0, 0, pad, pad), mode="replicate"), kernel[None, None, :, None])


def fill_background(values, foreground):
    """Fill excluded positions with the minimum valid score in each sample."""
    floor = values.masked_fill(~foreground, torch.inf).amin(dim=1, keepdim=True)
    floor = torch.where(torch.isfinite(floor), floor, values.amin(dim=1, keepdim=True))
    return torch.where(foreground, values, floor)


def score_maps(
    tokens, grid, output_size, kernel, foreground=None, *,
    mask_normalized=False, foreground_feather=None,
):
    """Fill background before smoothing and keep image reductions inside the foreground."""
    maps = tokens.reshape(-1, 1, grid, grid)
    if foreground is None:
        values = F.interpolate(maps, output_size, mode="bilinear", align_corners=False)
        return _smooth(values, kernel)[:, 0], None

    mask = foreground.reshape_as(maps)
    if mask_normalized:
        # Keep the renderer used by existing checkpoints.
        weights = F.interpolate(mask.float(), output_size, mode="bilinear", align_corners=False)
        values = F.interpolate(maps.masked_fill(~mask, 0), output_size, mode="bilinear", align_corners=False)
        heat = _smooth(values, kernel) / _smooth(weights, kernel).clamp_min(1e-6)
    else:
        filled = fill_background(tokens, foreground).reshape_as(maps)
        values = F.interpolate(filled, output_size, mode="bilinear", align_corners=False)
        heat = _smooth(values, kernel)
    eligible = F.interpolate(mask.float(), output_size, mode="nearest").bool()
    floor = heat.masked_fill(~eligible, torch.inf).amin(dim=(-2, -1), keepdim=True)
    floor = torch.where(torch.isfinite(floor), floor, heat.amin(dim=(-2, -1), keepdim=True))
    background = floor
    if foreground_feather is not None:
        # A shared low score reduces false positives when ranking pixels
        # across images. Preserve any already lower signed scores.
        background = floor.clamp_max(-32.0)
        if foreground_feather:
            collar = F.avg_pool2d(
                eligible.to(heat.dtype), 2 * foreground_feather + 1,
                stride=1, padding=foreground_feather, count_include_pad=False,
            )
            background = torch.lerp(background, floor, collar)
    return torch.where(eligible, heat, background)[:, 0], eligible[:, 0]


def image_scores(heatmap, foreground=None, top_fraction=0.01):
    values = heatmap.flatten(1)
    k = max(1, math.ceil(values.shape[1] * top_fraction))
    if foreground is None:
        top = values.topk(k, dim=1).values
        return {"max": top[:, 0], "top1_mean": top.mean(dim=1)}

    keep = foreground.flatten(1)
    count = (keep.sum(dim=1) * top_fraction).ceil().long().clamp_min(1)
    top = values.masked_fill(~keep, -torch.inf).topk(k, dim=1).values
    top = torch.where(torch.isfinite(top), top, torch.zeros_like(top))
    take = torch.arange(k, device=values.device) < count[:, None]
    return {"max": top[:, 0], "top1_mean": (top * take).sum(dim=1) / count}


def squared_l2(queries: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    return (queries.square().sum(-1, keepdim=True) + bank.square().sum(-1)
            - 2.0 * (queries @ bank.T)).clamp_min(0.0)


def nearest_prototypes(
    queries: torch.Tensor, bank: torch.Tensor, block: int = 1024, *,
    exclude: torch.Tensor | None = None, bank_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest Euclidean prototype and index, with bounded pairwise storage."""
    if not len(bank):
        raise ValueError("Nearest-neighbor bank is empty")
    distances, indices = [], []
    if not len(queries):
        return queries.new_empty(0), torch.empty(0, device=queries.device, dtype=torch.long)
    for start in range(0, len(queries), block):
        values = queries[start:start + block]
        matrix = squared_l2(values, bank)
        if bank_mask is not None:
            matrix.masked_fill_(~bank_mask[None, :], torch.inf)
        if exclude is not None:
            excluded = exclude[start:start + block]
            rows = torch.arange(len(values), device=values.device)
            selected = excluded >= 0
            matrix[rows[selected], excluded[selected]] = torch.inf
        index = matrix.argmin(dim=-1)
        distances.append(torch.linalg.vector_norm(values - bank[index], dim=-1))
        indices.append(index)
    return torch.cat(distances), torch.cat(indices)


def normal_distances(images: torch.Tensor, foreground: torch.Tensor | None = None) -> torch.Tensor:
    """Leave one image out, or average distances to five non-self neighbors for K=1."""
    rows = list(images.unbind(0)) if foreground is None else [image[mask] for image, mask in zip(images, foreground)]
    if any(not len(image) for image in rows):
        raise ValueError("Every normal image must have valid foreground tokens for calibration")
    if len(rows) > 1:
        return torch.cat([
            nearest_prototypes(image, torch.cat(rows[:index] + rows[index + 1:]))[0]
            for index, image in enumerate(rows)
        ])
    normal = rows[0]
    if len(normal) < 2:
        raise ValueError("Single-image calibration needs at least two foreground tokens")
    matrix = squared_l2(normal, normal)
    matrix.fill_diagonal_(torch.inf)
    neighbors = matrix.topk(min(5, len(normal) - 1), largest=False).indices
    return torch.linalg.vector_norm(normal[:, None] - normal[neighbors], dim=-1).mean(dim=-1)


def robust_scale(values: torch.Tensor, minimum: float = 1e-2) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = values.mean()
    observed_std = values.std(unbiased=False)
    quartiles = values.quantile(values.new_tensor([0.25, 0.75]))
    used_std = torch.stack((observed_std, (quartiles[1] - quartiles[0]) / 1.349,
                           values.abs().mean() * 0.1)).max().clamp_min(minimum)
    return mean, used_std, observed_std


class FrozenMemory(nn.Module):
    """One fixed-feature bank and leave-one-image-out scale per sensor."""

    def __init__(self, channels: int, robust: bool):
        super().__init__()
        self.robust = robust
        if robust:
            self.register_buffer("raw_std", torch.tensor(1.0))
        self.register_buffer("bank", torch.empty(0, channels))
        self.register_buffer("scale", torch.tensor([0.0, 1.0]))

    @torch.no_grad()
    def fit(self, features: torch.Tensor, foreground: torch.Tensor) -> torch.Tensor:
        distances = normal_distances(features, foreground)
        self.bank = features[foreground].detach()
        if self.robust:
            mean, scale, raw_std = robust_scale(distances)
            self.raw_std.copy_(raw_std)
        else:
            mean, scale = distances.mean(), distances.std(unbiased=False)
        self.scale.copy_(torch.stack((mean, scale)))
        return (distances - mean) / (scale + EPS)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        distance, _ = nearest_prototypes(features.flatten(0, 1), self.bank, block=8192)
        return ((distance - self.scale[0]) / (self.scale[1] + EPS)).view(features.shape[:2])


class ParallelResidualRefiner(nn.Module):
    """Combine per-token and neighborhood evidence before scoring the correction."""

    def __init__(self):
        super().__init__()
        self.pointwise = nn.Conv2d(9, 16, 1)
        self.spatial = nn.Conv2d(9, 16, 3, padding=1)
        self.dropout = nn.Dropout2d(0.1)
        self.output = nn.Conv2d(32, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, residuals: torch.Tensor) -> torch.Tensor:
        branches = torch.cat((F.gelu(self.pointwise(residuals)), F.gelu(self.spatial(residuals))), dim=1)
        return self.output(self.dropout(branches))


class SpatialResidualFuzzMAD(nn.Module):
    """Search in the frozen feature space and refine the memory score on a grid."""

    def __init__(self, feature_dims: dict[str, int], config: dict):
        super().__init__()
        if set(feature_dims) != {"rgb", "xyz"} or feature_dims["rgb"] != feature_dims["xyz"]:
            raise ValueError("Spatial residual maps require equal RGB and XYZ feature dimensions")
        layers = tuple(index + 1 for index in config["backbone"]["image_layers"])
        if len(layers) != 3 or feature_dims["rgb"] % len(layers):
            raise ValueError("Spatial residual maps require three equal-width frozen layer embeddings")
        self.modalities = tuple(feature_dims)
        self.feature_dims = dict(feature_dims)
        self.xyz_index = self.modalities.index("xyz")
        self.grid = config["dataset"]["grid_size"]
        self.eval_options = config["evaluation"]
        self.organized_descriptor = config.get("pointcloud", {}).get("organized_descriptor", "fpfh")
        self.channels_per_layer = feature_dims["rgb"] // len(layers)
        self.residual_channels = tuple(
            f"d_{name}_l{layer}" for name in ("rgb", "xyz") for layer in layers
        ) + ("d_rgb2xyz", "d_xyz2rgb")

        self.frozen_memory = nn.ModuleDict({
            name: FrozenMemory(channels, robust=True) for name, channels in feature_dims.items()
        })
        self.refiner = ParallelResidualRefiner()

        self.register_buffer("fused_memory_scale", torch.tensor([0.0, 1.0, 1.0]))
        self.register_buffer("blur_kernel", gaussian_kernel(self.eval_options["smoothing_sigma"]), persistent=False)
        self.register_buffer("residual_bank", torch.empty(2, 3, 0, self.channels_per_layer))
        self.register_buffer("residual_bank_norms", torch.empty(2, 3, 0), persistent=False)
        self.register_buffer("normal_groups", torch.empty(0, 0, dtype=torch.long), persistent=False)
        self.register_buffer("bank_groups", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("residual_mean", torch.zeros(8))
        self.register_buffer("residual_std", torch.ones(8))
        self.register_buffer("residual_raw_std", torch.ones(8))
        self.register_buffer("calibration_fold_tokens", torch.empty(0, dtype=torch.long))

    def paired_foreground(self, valid: torch.Tensor) -> torch.Tensor:
        return valid.all(dim=-1)

    def _normal_folds(self, paired: torch.Tensor) -> torch.Tensor:
        if not bool(paired.any(dim=-1).all()):
            raise ValueError("Every normal reference image needs paired foreground patches")
        if len(paired) > 1:
            images = torch.arange(len(paired), device=paired.device)[:, None]
            return images.expand_as(paired).masked_fill(~paired, -1)

        patches = torch.arange(paired.shape[-1], device=paired.device)
        rows, columns = patches // self.grid, patches % self.grid
        parity = 2 * (rows % 2) + columns % 2
        if parity[paired[0]].unique().numel() < 2:
            raise ValueError("Checkerboard calibration needs paired foreground in at least two parity folds")
        return parity[None].masked_fill(~paired, -1)

    def _layer_rows(self, rgb: torch.Tensor, xyz: torch.Tensor) -> torch.Tensor:
        # (sensor, layer, patch, channels), with matching patch indices in both banks.
        return torch.stack((rgb, xyz)).unflatten(-1, (3, self.channels_per_layer)).transpose(1, 2).contiguous()

    def _raw_residuals(
        self, rgb: torch.Tensor, xyz: torch.Tensor, groups: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not len(rgb):
            return rgb.new_empty((0, 8))
        bank = self.residual_bank
        if not bank.shape[-2]:
            raise ValueError("Fit the paired retrieval bank before querying residuals")
        # Limit the six pairwise distance matrices to about 32 MiB per chunk in FP32.
        chunk_size = min(2048, max(1, (2**23) // (6 * bank.shape[-2])))
        rows = []
        for start in range(0, len(rgb), chunk_size):
            section = slice(start, start + chunk_size)
            queries = self._layer_rows(rgb[section], xyz[section])
            distances = queries @ bank.transpose(-2, -1)
            distances.mul_(-2).add_(queries.square().sum(-1, keepdim=True))
            distances.add_(self.residual_bank_norms.unsqueeze(-2)).clamp_min_(0)
            if groups is not None:
                excluded = groups[section, None] == self.bank_groups[None, :]
                distances.masked_fill_(excluded, torch.inf)

            nearest_by_layer = distances.argmin(dim=-1)
            selected = bank.gather(-2, nearest_by_layer[..., None].expand_as(queries))
            layer_residuals = torch.linalg.vector_norm(queries - selected, dim=-1).flatten(0, 1).T

            nearest_by_modality = distances.sum(dim=1).argmin(dim=-1)
            cross_indices = nearest_by_modality.flip(0)[:, None, :, None].expand_as(queries)
            retrieved = bank.gather(-2, cross_indices)
            # The first cross residual compares the XYZ value at the RGB-selected index.
            mismatch = torch.linalg.vector_norm(queries - retrieved, dim=(1, 3)).flip(0).T
            rows.append(torch.cat((layer_residuals, mismatch), dim=-1))
        return torch.cat(rows)

    def _map(self, values: torch.Tensor, paired: torch.Tensor) -> torch.Tensor:
        grids = values.new_zeros((*paired.shape, 9))
        grids[..., :8][paired] = (values - self.residual_mean) / self.residual_std
        grids[..., 8] = paired
        return grids.transpose(1, 2).reshape(len(paired), 9, self.grid, self.grid).contiguous()

    @torch.no_grad()
    def fit_residual(self, features: dict[str, torch.Tensor], valid: torch.Tensor) -> torch.Tensor:
        """Store paired prototypes and return eight standardized held-out residuals and validity."""
        paired = self.paired_foreground(valid)
        self.normal_groups = self._normal_folds(paired)
        self.bank_groups = self.normal_groups[paired]
        rgb, xyz = features["rgb"][paired], features["xyz"][paired]
        self.residual_bank = self._layer_rows(rgb, xyz)
        self.residual_bank_norms = self.residual_bank.square().sum(dim=-1)
        raw = self._raw_residuals(rgb, xyz, self.bank_groups)
        if not bool(torch.isfinite(raw).all()):
            raise ValueError("Paired residual calibration requires finite normal features")
        fold_count = 4 if len(paired) == 1 else len(paired)
        self.calibration_fold_tokens = torch.bincount(self.bank_groups, minlength=fold_count)
        self.residual_mean.copy_(raw.mean(dim=0))
        self.residual_raw_std.copy_(raw.std(dim=0, unbiased=False))
        self.residual_std.copy_(self.residual_raw_std.clamp_min(1e-3))
        return self._map(raw, paired)

    @torch.no_grad()
    def residual_from_tokens(
        self, rgb: torch.Tensor, xyz: torch.Tensor, image_ids: torch.Tensor, patch_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Query mutated paired tokens against the same bank folds as their normal contexts."""
        groups = self.normal_groups[image_ids, patch_ids]
        values = self._raw_residuals(rgb, xyz, groups)
        return (values - self.residual_mean) / self.residual_std

    @torch.no_grad()
    def residual_maps(self, features: dict[str, torch.Tensor], valid: torch.Tensor) -> torch.Tensor:
        """Query held-out test patches against the complete paired bank."""
        paired = self.paired_foreground(valid)
        values = self._raw_residuals(features["rgb"][paired], features["xyz"][paired])
        return self._map(values, paired)

    def calibration_report(self) -> dict:
        return {
            "memory_per_modality": {
                name: {"mu_d": float(bank.scale[0]), "std_d": float(bank.scale[1]), "raw_std_d": float(bank.raw_std)}
                for name, bank in self.frozen_memory.items()
            },
            "positive_distance": dict(zip(("mean", "std", "raw_std"), self.fused_memory_scale.tolist())),
            "residual_channels": {
                name: {"mean": mean, "std": std, "raw_std": raw}
                for name, mean, std, raw in zip(self.residual_channels, self.residual_mean.tolist(),
                                                self.residual_std.tolist(), self.residual_raw_std.tolist())
            },
            "calibration_fold_tokens": self.calibration_fold_tokens.tolist(),
            "trainable_parameters": sum(parameter.numel() for parameter in self.refiner.parameters()),
        }

    @torch.inference_mode()
    def inference_components(
        self, features: dict[str, torch.Tensor], valid: torch.Tensor, mode: str | None = None,
    ) -> dict[str, torch.Tensor]:
        scores = self._memory_components(features, valid)
        if mode == "memory_only":
            return scores
        maps = self.residual_maps(features, valid)
        correction = self.refiner(maps).flatten(1).masked_fill(~self.paired_foreground(valid), 0)
        scores.update(residual_maps=maps, s_det=correction, s_std=correction)
        return scores

    @torch.inference_mode()
    def forward_inference(
        self, features: dict[str, torch.Tensor], valid: torch.Tensor, output_size: tuple[int, int],
        score_mode: str | None = None,
    ) -> dict:
        mode = self.eval_options["score_mode"] if score_mode is None else score_mode
        if mode not in {"memory_only", "detector_only", "hybrid"}:
            raise ValueError(f"Unknown score mode {mode!r}")
        components = self.inference_components(features, valid, mode)
        if mode == "hybrid":
            score = components["d_std"] + components["s_std"]
        else:
            score = components["d_std" if mode == "memory_only" else "s_std"]
        return self.render_tokens(score, valid, output_size)

    def foreground(self, valid: torch.Tensor) -> torch.Tensor:
        return valid[..., self.xyz_index] if self.xyz_index is not None else valid.any(dim=-1)

    @torch.no_grad()
    def fit_memory(self, features: dict[str, torch.Tensor], valid: torch.Tensor) -> None:
        foreground = self.foreground(valid)
        sensors = valid[foreground]
        if not len(sensors):
            raise ValueError("Frozen memory calibration requires normal foreground tokens")
        branches = features[self.modalities[0]].new_zeros(sensors.shape)
        for index, name in enumerate(self.modalities):
            present = sensors[:, index]
            memory = self.frozen_memory[name]
            if present.any():
                mask = foreground & valid[..., index]
                available_images = mask.any(dim=1)
                if available_images.all():
                    distances = memory.fit(features[name], mask)
                else:
                    distances = memory.fit(features[name][available_images], mask[available_images])
                branches[present, index] = distances
            else:
                memory.bank = memory.bank[:0]
        distance = branches.sum(dim=1) / sensors.sum(dim=1).clamp_min(1)
        self.fused_memory_scale.copy_(torch.stack(robust_scale(distance)))

    @torch.inference_mode()
    def render_tokens(
        self, scores: torch.Tensor, valid: torch.Tensor, output_size: tuple[int, int],
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        foreground = self.foreground(valid)
        heatmap, eligible = score_maps(
            scores, self.grid, output_size, self.blur_kernel, foreground,
            foreground_feather=math.ceil(self.eval_options["smoothing_sigma"]),
        )
        aggregations = image_scores(heatmap, eligible, self.eval_options["image_top_fraction"])
        return {
            "heatmap": heatmap,
            "image_scores": aggregations[self.eval_options.get("image_aggregation", "max")],
            "image_aggregations": aggregations,
            "token_scores": fill_background(scores, foreground),
        }

    def _memory_components(self, features, valid):
        distances = [
            self.frozen_memory[name](features[name]) if len(self.frozen_memory[name].bank)
            else features[name][..., 0] * 0
            for name in self.modalities
        ]
        available = valid & valid.new_tensor([bool(len(bank.bank)) for bank in self.frozen_memory.values()])
        branches = torch.stack(distances, dim=-1).masked_fill(~available, 0)
        mean, std = self.fused_memory_scale[:2]
        positive = (branches.sum(dim=-1) / available.sum(dim=-1).clamp_min(1) - mean) / (std + EPS)
        return {"d_std": positive, "d_pos_std": positive}
