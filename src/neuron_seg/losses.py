from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.nn import functional as F

# Nearest-neighbour +z/+y/+x offsets; the short-range attractive affinities.
DEFAULT_AFFINITY_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
)


def make_affinity_targets(
    labels: torch.Tensor,
    offsets: Sequence[Sequence[int]] = DEFAULT_AFFINITY_OFFSETS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create foreground and same-instance affinity targets for each offset.

    ``offsets`` are non-negative ``(dz, dy, dx)`` neighbour displacements. The
    affinity for offset k at voxel v is 1 when v and v+offset belong to the same
    instance and valid when either is foreground; it is stored at v (the "first"
    voxel). The default offsets are the three +z/+y/+x nearest neighbours, so a
    call without ``offsets`` reproduces the original short-range behaviour.
    """
    foreground = (labels > 0).float().unsqueeze(1)
    spatial = labels.shape[1:]
    affinities = torch.zeros(
        (labels.shape[0], len(offsets), *spatial),
        dtype=torch.float32,
        device=labels.device,
    )
    valid = torch.zeros_like(affinities, dtype=torch.bool)
    for channel, offset in enumerate(offsets):
        first_slice = tuple(slice(0, size - shift) for size, shift in zip(spatial, offset))
        second_slice = tuple(slice(shift, size) for size, shift in zip(spatial, offset))
        first = labels[(slice(None), *first_slice)]
        second = labels[(slice(None), *second_slice)]
        target_slice = (slice(None), channel, *first_slice)
        affinities[target_slice] = ((first == second) & (first > 0)).float()
        valid[target_slice] = (first > 0) | (second > 0)
    return foreground, affinities, valid


def make_contact_targets(
    labels: torch.Tensor,
    dilation: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create contact-boundary voxel and per-axis contact-edge targets.

    A *contact edge* connects two foreground voxels that belong to different
    instances (i.e. the touching face between two neurons). A *contact-boundary
    voxel* is any foreground voxel that participates in at least one contact edge.

    The raw contact-boundary mask is a one-voxel-thick sheet, which is hard for a
    voxel head to localise (a near miss has zero overlap, so the Dice term gets no
    gradient and the head collapses to a degenerate constant prediction). When
    ``dilation > 0`` the boundary mask is grown by that many voxels with a 3D
    max-pool and re-masked to the foreground, giving a thicker, learnable band.
    Only the boundary voxel target is dilated; ``contact_edges`` stays exact so
    the affinity contact-weighting still targets the true touching faces.

    Returns:
        boundary: ``(B, 1, Z, Y, X)`` float mask of contact-boundary voxels.
        contact_edges: ``(B, 3, Z, Y, X)`` bool mask of +z/+y/+x contact edges,
            aligned with :func:`make_affinity_targets` (stored at the "first"
            voxel of each neighbour pair).
    """
    boundary = torch.zeros_like(labels, dtype=torch.bool)
    contact_edges = torch.zeros(
        (labels.shape[0], 3, *labels.shape[1:]),
        dtype=torch.bool,
        device=labels.device,
    )
    axis_specs = (
        (
            (slice(None), slice(None, -1)),
            (slice(None), slice(1, None)),
            (slice(None), 0, slice(None, -1)),
        ),
        (
            (slice(None), slice(None), slice(None, -1)),
            (slice(None), slice(None), slice(1, None)),
            (slice(None), 1, slice(None), slice(None, -1)),
        ),
        (
            (slice(None), slice(None), slice(None), slice(None, -1)),
            (slice(None), slice(None), slice(None), slice(1, None)),
            (slice(None), 2, slice(None), slice(None), slice(None, -1)),
        ),
    )
    for first_slice, second_slice, edge_slice in axis_specs:
        first = labels[first_slice]
        second = labels[second_slice]
        contact = (first > 0) & (second > 0) & (first != second)
        contact_edges[edge_slice] = contact
        boundary[first_slice] |= contact
        boundary[second_slice] |= contact

    boundary_target = boundary.unsqueeze(1).float()
    if dilation > 0:
        kernel = 2 * dilation + 1
        boundary_target = F.max_pool3d(
            boundary_target, kernel_size=kernel, stride=1, padding=dilation
        )
        foreground = (labels > 0).unsqueeze(1).float()
        boundary_target = boundary_target * foreground
    return boundary_target, contact_edges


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


def balanced_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    positive_weight: float,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Class-balanced BCE that is invariant to positive/negative density.

    The mean BCE over positive voxels and over negative voxels is computed
    separately, then combined as
    ``(positive_weight * mean_pos + mean_neg) / (positive_weight + 1)``.
    Because each class is averaged independently, an extremely rare positive
    class (e.g. contact-boundary voxels at well under 1% occupancy) is not
    washed out by the background majority the way a plain mean BCE is. A plain
    ``pos_weight`` BCE still divides by the total voxel count, so when positives
    are ~0.1% of the volume its gradient signal collapses toward zero; this form
    does not.
    """
    raw = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    positive = target
    negative = 1.0 - target
    mean_positive = (raw * positive).sum() / positive.sum().clamp_min(epsilon)
    mean_negative = (raw * negative).sum() / negative.sum().clamp_min(epsilon)
    return (positive_weight * mean_positive + mean_negative) / (positive_weight + 1.0)


@dataclass
class LossResult:
    total: torch.Tensor
    foreground_bce: torch.Tensor
    foreground_dice: torch.Tensor
    affinity_bce: torch.Tensor
    affinity_dice: torch.Tensor
    boundary_bce: torch.Tensor
    boundary_dice: torch.Tensor


class AffinityLoss:
    def __init__(
        self,
        config: dict[str, float],
        affinity_offsets: Sequence[Sequence[int]] = DEFAULT_AFFINITY_OFFSETS,
    ) -> None:
        self.config = config
        self.affinity_offsets = tuple(tuple(int(c) for c in o) for o in affinity_offsets)
        self.num_affinities = len(self.affinity_offsets)

    def __call__(self, logits: torch.Tensor, labels: torch.Tensor) -> LossResult:
        num_affinities = self.num_affinities
        foreground, affinities, valid = make_affinity_targets(
            labels, self.affinity_offsets
        )
        foreground_logits = logits[:, :1]
        affinity_logits = logits[:, 1 : 1 + num_affinities]
        predict_boundary = logits.shape[1] > 1 + num_affinities

        pos_weight = torch.as_tensor(
            [self.config["foreground_pos_weight"]],
            dtype=foreground_logits.dtype,
            device=foreground_logits.device,
        )
        foreground_bce = F.binary_cross_entropy_with_logits(
            foreground_logits, foreground, pos_weight=pos_weight
        )
        foreground_dice = soft_dice_loss(foreground_logits, foreground)

        contact_weight = float(self.config.get("affinity_contact_weight", 1.0))
        boundary_target: torch.Tensor | None = None
        contact_edges: torch.Tensor | None = None
        if contact_weight != 1.0 or predict_boundary:
            boundary_target, contact_edges = make_contact_targets(
                labels, dilation=int(self.config.get("boundary_dilation", 0))
            )

        affinity_raw = F.binary_cross_entropy_with_logits(
            affinity_logits, affinities, reduction="none"
        )
        affinity_weights = torch.where(
            affinities > 0,
            torch.ones_like(affinity_raw),
            torch.full_like(affinity_raw, self.config["affinity_negative_weight"]),
        )
        if contact_weight != 1.0:
            # Contact-weighting only sharpens the short-range (unit-offset) channels,
            # which are the first up-to-three affinities by convention.
            short_range = min(3, num_affinities)
            multiplier = torch.ones_like(affinity_weights)
            multiplier[:, :short_range] = torch.where(
                contact_edges[:, :short_range],
                torch.full_like(multiplier[:, :short_range], contact_weight),
                torch.ones_like(multiplier[:, :short_range]),
            )
            affinity_weights = affinity_weights * multiplier
        affinity_weights = affinity_weights * valid
        affinity_bce = (affinity_raw * affinity_weights).sum() / affinity_weights.sum().clamp_min(1)
        affinity_dice = soft_dice_loss(
            affinity_logits, affinities, mask=valid.float()
        )

        if predict_boundary:
            boundary_logits = logits[:, 1 + num_affinities : 2 + num_affinities]
            boundary_bce = balanced_bce(
                boundary_logits,
                boundary_target,
                positive_weight=float(self.config.get("boundary_pos_weight", 3.0)),
            )
            boundary_dice = soft_dice_loss(boundary_logits, boundary_target)
        else:
            boundary_bce = foreground_bce.new_zeros(())
            boundary_dice = foreground_bce.new_zeros(())

        total = (
            self.config["foreground_bce_weight"] * foreground_bce
            + self.config["foreground_dice_weight"] * foreground_dice
            + self.config["affinity_bce_weight"] * affinity_bce
            + self.config["affinity_dice_weight"] * affinity_dice
            + float(self.config.get("boundary_bce_weight", 0.0)) * boundary_bce
            + float(self.config.get("boundary_dice_weight", 0.0)) * boundary_dice
        )
        return LossResult(
            total=total,
            foreground_bce=foreground_bce,
            foreground_dice=foreground_dice,
            affinity_bce=affinity_bce,
            affinity_dice=affinity_dice,
            boundary_bce=boundary_bce,
            boundary_dice=boundary_dice,
        )

