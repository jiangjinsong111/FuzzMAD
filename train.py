"""Train a spatial refiner on frozen normal support features."""

from __future__ import annotations

from math import isqrt

import torch
from torch.nn import functional as F

from fuzzing import SpatialBlobFuzzingEngine, SpatialMutation
from model import SpatialResidualFuzzMAD


def _focal_bce(logits: torch.Tensor, targets: torch.Tensor, gamma: float) -> torch.Tensor:
    log_loss = F.binary_cross_entropy_with_logits(logits, targets.to(logits.dtype), reduction="none")
    return (-torch.expm1(-log_loss)).pow(gamma) * log_loss


def spatial_refinement_loss(
    normal: torch.Tensor, forged: torch.Tensor, defect: torch.Tensor, foreground: torch.Tensor, *,
    focal_gamma: float, margin: float, ranking_weight: float, border_negative_weight: float,
) -> torch.Tensor:
    """Balance positive pixels with clean context and emphasize normal neighbors of forged defects."""
    normal_loss = _focal_bce(normal, torch.zeros_like(normal), focal_gamma).mean()
    if not len(forged):
        return normal_loss

    unaffected = foreground & ~defect
    dilated = F.max_pool2d(defect[:, None].float(), kernel_size=3, stride=1, padding=1)[:, 0].bool()
    border = dilated & unaffected
    negative_weights = unaffected.to(forged.dtype) + (border_negative_weight - 1) * border
    focal = _focal_bce(forged, defect, focal_gamma)
    defect_count = defect.sum().clamp_min(1)
    positive_loss = (focal * defect).sum() / defect_count
    negative_loss = (focal * negative_weights).sum() / negative_weights.sum().clamp_min(1)

    # Compare with the strongest unaltered foreground score in each forged map.
    reference = forged.masked_fill(~unaffected, -torch.inf).amax(dim=(-2, -1), keepdim=True)
    ranking = (F.relu(margin + reference - forged) * defect).sum() / defect_count
    return 0.25 * (normal_loss + negative_loss) + 0.5 * positive_loss + ranking_weight * ranking


def _update(loss: torch.Tensor, parameters: list[torch.Tensor], optimizer: torch.optim.Optimizer) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=5.0)
    optimizer.step()
    return grad_norm


def _spatial_objective(
    model: SpatialResidualFuzzMAD, normal: torch.Tensor, forged: torch.Tensor, target: torch.Tensor, options: dict,
) -> torch.Tensor:
    clean, scores = model.refiner(torch.cat((normal, forged))).squeeze(1).split((len(normal), len(forged)))
    return spatial_refinement_loss(
        clean[normal[:, 8].bool()], scores, target, forged[:, 8].bool(),
        focal_gamma=options["focal_gamma"], margin=options["margin"], ranking_weight=options["ranking_weight"],
        border_negative_weight=options["border_negative_weight"],
    )


def _train_spatial_refiner(
    model: SpatialResidualFuzzMAD, normal: torch.Tensor, mutation: SpatialMutation,
    optimizer: torch.optim.Optimizer, parameters: list[torch.Tensor], rng: torch.Generator,
    steps: int, options: dict, on_step=None,
) -> None:
    model.train()
    maps, masks = mutation.residual_maps, mutation.defect_masks
    batch = min(len(maps), options["batch_size"])
    indices = torch.randint(len(maps), (steps, batch), device=maps.device, generator=rng) if batch else (
        torch.empty((steps, 0), device=maps.device, dtype=torch.long))
    for rows in indices:
        loss = _spatial_objective(model, normal, maps[rows], masks[rows], options)
        _update(loss, parameters, optimizer)
        if on_step is not None:
            on_step()


def fit(features: dict[str, torch.Tensor], valid: torch.Tensor, *, seed: int = 0,
        component: str = "full_fuzzmad") -> tuple[SpatialResidualFuzzMAD, list[dict]]:
    """Fit on K normal objects and return an evaluation model and per-round records.

    Inputs are frozen RGB and 3D embeddings [K, G*G, 3*D] and boolean validity
    flags [K, G*G, 2] in RGB, XYZ order. Never include test images in this fit.
    """
    if set(features) != {"rgb", "xyz"}:
        raise ValueError("Expected RGB and XYZ features")
    if valid.ndim != 3 or valid.shape[2] != 2 or valid.dtype != torch.bool:
        raise ValueError("Expected a boolean mask [K, G*G, 2]")
    grid = isqrt(valid.shape[1])
    if grid * grid != valid.shape[1] or not len(valid):
        raise ValueError("Expected a nonempty batch of square token grids")
    features = {key: features[key].detach() for key in ("rgb", "xyz")}
    for x in features.values():
        if x.ndim != 3 or x.shape[:2] != valid.shape[:2] or x.device != valid.device or x.dtype != torch.float32:
            raise ValueError("Expected aligned float32 features on the same device as the masks")
    config = {
        "dataset": {"grid_size": grid},
        "backbone": {"image_layers": [3, 7, 11]},
        "pointcloud": {"organized_descriptor": "dinov2_normal_v1"},
        "evaluation": {"score_mode": "hybrid", "smoothing_sigma": 4.0,
                       "image_top_fraction": 0.01, "image_aggregation": "max"},
    }
    options = {"learning_rate": 0.001, "weight_decay": 0.01, "batch_size": 16,
               "focal_gamma": 2.0, "margin": 0.5, "ranking_weight": 0.5, "border_negative_weight": 3.0}
    fuzz = {"batch_size": 128, "coverage_hits": 3, "queue_size": 2048, "uncertainty_margin": 0.25,
            "power_gamma": 2.0, "power_epsilon": 0.05, "local_neighbors": 8}

    device = valid.device
    torch.manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + 391)
    model = SpatialResidualFuzzMAD({name: values.shape[-1] for name, values in features.items()}, config).to(device)
    model.eval().fit_memory(features, valid)
    normal = model.fit_residual(features, valid)
    with torch.no_grad():
        memory = model.inference_components(features, valid, "memory_only")["d_std"]
        additive = model.inference_components(features, valid, "hybrid")["s_det"]
        if not torch.equal(memory, memory + additive):
            raise RuntimeError("The initial spatial refiner must reproduce frozen memory scores exactly")
    exploration = SpatialBlobFuzzingEngine(model, features, normal, fuzz, component, seed + 887)
    parameters = list(model.refiner.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=options["learning_rate"], weight_decay=options["weight_decay"],
                                  fused=device.type == "cuda")
    records = []
    for number in range(1, 21):
        model.eval()
        mutation = exploration.explore(number)
        records.append(mutation.stats)
        _train_spatial_refiner(model, normal, mutation, optimizer, parameters, rng, 6, options)

    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=150, eta_min=0.00005)
    _train_spatial_refiner(model, normal, exploration.retained(), optimizer, parameters, rng,
                           150, options, schedule.step)
    return model.eval(), records
