from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


def make_affinity_targets(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create foreground and +z/+y/+x same-instance affinity targets."""
    foreground = (labels > 0).float().unsqueeze(1)
    affinities = torch.zeros(
        (labels.shape[0], 3, *labels.shape[1:]),
        dtype=torch.float32,
        device=labels.device,
    )
    valid = torch.zeros_like(affinities, dtype=torch.bool)

    pairs = (
        (labels[:, :-1], labels[:, 1:], (slice(None), 0, slice(None, -1))),
        (labels[:, :, :-1], labels[:, :, 1:], (slice(None), 1, slice(None), slice(None, -1))),
        (
            labels[:, :, :, :-1],
            labels[:, :, :, 1:],
            (slice(None), 2, slice(None), slice(None), slice(None, -1)),
        ),
    )
    for first, second, target_slice in pairs:
        pair_valid = (first > 0) | (second > 0)
        pair_same = (first == second) & (first > 0)
        affinities[target_slice] = pair_same.float()
        valid[target_slice] = pair_valid
    return foreground, affinities, valid


def soft_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    probability = torch.sigmoid(logits)
    if mask is not None:
        probability = probability * mask
        target = target * mask
    dimensions = tuple(range(2, probability.ndim))
    intersection = (probability * target).sum(dim=dimensions)
    denominator = probability.sum(dim=dimensions) + target.sum(dim=dimensions)
    dice = (2.0 * intersection + epsilon) / (denominator + epsilon)
    return 1.0 - dice.mean()


@dataclass
class LossResult:
    total: torch.Tensor
    foreground_bce: torch.Tensor
    foreground_dice: torch.Tensor
    affinity_bce: torch.Tensor
    affinity_dice: torch.Tensor


class AffinityLoss:
    def __init__(self, config: dict[str, float]) -> None:
        self.config = config

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> LossResult:
        foreground, affinities, valid = make_affinity_targets(labels)
        foreground_logits = logits[:, :1]
        affinity_logits = logits[:, 1:]

        pos_weight = torch.as_tensor(
            [self.config["foreground_pos_weight"]],
            dtype=foreground_logits.dtype,
            device=foreground_logits.device,
        )
        foreground_bce = F.binary_cross_entropy_with_logits(
            foreground_logits, foreground, pos_weight=pos_weight
        )
        foreground_dice = soft_dice_loss(foreground_logits, foreground)

        affinity_raw = F.binary_cross_entropy_with_logits(
            affinity_logits, affinities, reduction="none"
        )
        affinity_weights = torch.where(
            affinities > 0,
            torch.ones_like(affinity_raw),
            torch.full_like(affinity_raw, self.config["affinity_negative_weight"]),
        )
        affinity_weights = affinity_weights * valid
        affinity_bce = (affinity_raw * affinity_weights).sum() / affinity_weights.sum().clamp_min(1)
        affinity_dice = soft_dice_loss(
            affinity_logits, affinities, mask=valid.float()
        )

        total = (
            self.config["foreground_bce_weight"] * foreground_bce
            + self.config["foreground_dice_weight"] * foreground_dice
            + self.config["affinity_bce_weight"] * affinity_bce
            + self.config["affinity_dice_weight"] * affinity_dice
        )
        return LossResult(
            total=total,
            foreground_bce=foreground_bce,
            foreground_dice=foreground_dice,
            affinity_bce=affinity_bce,
            affinity_dice=affinity_dice,
        )

