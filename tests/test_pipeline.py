import numpy as np
import torch

from neuron_seg.inference import affinities_to_instances, mutex_watershed_instances
from neuron_seg.losses import (
    AffinityLoss,
    balanced_bce,
    make_affinity_targets,
    make_contact_targets,
)
from neuron_seg.metrics import instance_metrics
from neuron_seg.model import AffinityUNet3D


def test_affinity_targets_separate_touching_instances() -> None:
    labels = torch.tensor(
        [[[[1, 1, 2, 2], [1, 1, 2, 2]]]], dtype=torch.int64
    )
    foreground, affinities, valid = make_affinity_targets(labels)
    assert foreground.sum() == 8
    assert valid[:, 2].sum() == 6
    assert affinities[0, 2, 0, 0, 1] == 0
    assert affinities[0, 2, 0, 0, 0] == 1


def test_oracle_affinities_reconstruct_instances() -> None:
    labels = np.zeros((5, 6, 7), dtype=np.uint16)
    labels[1:4, 1:4, 1:3] = 1
    labels[1:4, 1:4, 3:6] = 2
    foreground = labels > 0
    affinities = np.zeros((3, *labels.shape), dtype=np.float32)
    affinities[0, :-1] = (
        (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    )
    affinities[1, :, :-1] = (
        (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    )
    affinities[2, :, :, :-1] = (
        (labels[:, :, :-1] == labels[:, :, 1:]) & (labels[:, :, :-1] > 0)
    )
    prediction = affinities_to_instances(
        foreground.astype(np.float32), affinities, 0.5, 0.5, 1
    )
    metrics = instance_metrics(prediction, labels)
    assert metrics["instance_f1_50"] == 1.0
    assert metrics["aggregated_jaccard_index"] == 1.0


def test_affinity_targets_support_long_range_offset() -> None:
    labels = torch.tensor([[[[1, 1, 1, 2, 2, 2]]]], dtype=torch.int64)
    _, affinities, valid = make_affinity_targets(labels, [(0, 0, 1), (0, 0, 3)])
    assert affinities.shape[1] == 2
    # +x offset: x2 (id 1) vs x3 (id 2) differ -> 0; x0 vs x1 same -> 1
    assert affinities[0, 0, 0, 0, 2] == 0
    assert affinities[0, 0, 0, 0, 0] == 1
    # +3x offset: x0 (id 1) vs x3 (id 2) differ -> 0, and the pair is valid
    assert affinities[0, 1, 0, 0, 0] == 0
    assert valid[0, 1, 0, 0, 0]


def test_long_range_repulsion_separates_spurious_short_range_merge() -> None:
    # Two instances joined by a spuriously high short-range affinity across the
    # contact. Short-range attraction alone merges them; a long-range offset that
    # correctly reports "different instance" (low affinity) must pull them apart.
    labels = np.zeros((3, 3, 8), dtype=np.uint16)
    labels[..., 1:4] = 1
    labels[..., 4:7] = 2
    foreground = (labels > 0).astype(np.float32)
    offsets = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 3]]
    affinities = np.zeros((4, *labels.shape), dtype=np.float32)
    affinities[0, :-1] = (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    affinities[1, :, :-1] = (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    affinities[2, :, :, :-1] = (labels[:, :, :-1] == labels[:, :, 1:]) & (labels[:, :, :-1] > 0)
    affinities[2, :, :, 3] = 0.95  # spurious short-range merge across the contact
    affinities[3, :, :, :-3] = (labels[:, :, :-3] == labels[:, :, 3:]) & (labels[:, :, :-3] > 0)

    merged = mutex_watershed_instances(
        foreground, affinities, offsets, foreground_threshold=0.5, min_instance_size=1,
        supervoxel_threshold=0.99, long_range_repulsion=0.0,
    )
    assert len(np.unique(merged[merged > 0])) == 1

    separated = mutex_watershed_instances(
        foreground, affinities, offsets, foreground_threshold=0.5, min_instance_size=1,
        supervoxel_threshold=0.99, long_range_repulsion=1.0,
    )
    assert len(np.unique(separated[separated > 0])) == 2


def test_mutex_watershed_separates_touching_instances() -> None:
    labels = np.zeros((5, 6, 8), dtype=np.uint16)
    labels[1:4, 1:4, 1:4] = 1
    labels[1:4, 1:4, 4:7] = 2
    foreground = (labels > 0).astype(np.float32)
    affinities = np.zeros((3, *labels.shape), dtype=np.float32)
    affinities[0, :-1] = (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    affinities[1, :, :-1] = (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    affinities[2, :, :, :-1] = (labels[:, :, :-1] == labels[:, :, 1:]) & (labels[:, :, :-1] > 0)
    boundary = np.zeros(labels.shape, dtype=np.float32)
    boundary[1:4, 1:4, 3] = 1.0  # contact faces
    boundary[1:4, 1:4, 4] = 1.0
    result = mutex_watershed_instances(
        foreground, affinities, foreground_threshold=0.5, min_instance_size=1,
        boundary_probability=boundary, supervoxel_threshold=0.5,
        affinity_repulsion=1.0, boundary_repulsion=1.0,
    )
    assert len(np.unique(result[result > 0])) == 2
    assert instance_metrics(result, labels)["instance_f1_50"] == 1.0


def test_mutex_watershed_boundary_repulsion_heals_seam() -> None:
    # One neuron with a weak-affinity seam but no contact boundary: with
    # affinity_repulsion=0 the only separation signal is the (absent) boundary,
    # so mutex watershed should keep it whole instead of splitting at the seam.
    labels = np.zeros((4, 4, 8), dtype=np.uint16)
    labels[1:3, 1:3, 1:7] = 1
    foreground = (labels > 0).astype(np.float32)
    affinities = np.zeros((3, *labels.shape), dtype=np.float32)
    affinities[0, :-1] = (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    affinities[1, :, :-1] = (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    affinities[2, :, :, :-1] = (labels[:, :, :-1] == labels[:, :, 1:]) & (labels[:, :, :-1] > 0)
    affinities[2, :, :, 3] = 0.2  # weak seam inside the same instance
    boundary = np.zeros(labels.shape, dtype=np.float32)
    result = mutex_watershed_instances(
        foreground, affinities, foreground_threshold=0.5, min_instance_size=1,
        boundary_probability=boundary, supervoxel_threshold=0.9,
        affinity_repulsion=0.0, boundary_repulsion=1.0,
    )
    assert len(np.unique(result[result > 0])) == 1


def test_model_preserves_spatial_shape() -> None:
    model = AffinityUNet3D(base_channels=4, dropout=0.0)
    output = model(torch.randn(1, 1, 32, 40, 48))
    assert output.shape == (1, 4, 32, 40, 48)


def test_boundary_model_has_extra_channel() -> None:
    model = AffinityUNet3D(base_channels=4, dropout=0.0, predict_boundary=True)
    assert model.out_channels == 5
    output = model(torch.randn(1, 1, 32, 40, 48))
    assert output.shape == (1, 5, 32, 40, 48)


def test_boundary_head_kernel_gives_context_head() -> None:
    model = AffinityUNet3D(
        base_channels=4, dropout=0.0, predict_boundary=True, boundary_head_kernel=3
    )
    assert model.boundary_head is not None
    assert model.out_channels == 5  # 1 fg + 3 affinity + 1 boundary
    output = model(torch.randn(1, 1, 16, 16, 16))
    assert output.shape == (1, 5, 16, 16, 16)
    # Default (kernel 1) keeps the fused single 1x1 head for backward compatibility.
    assert AffinityUNet3D(base_channels=4, predict_boundary=True).boundary_head is None


def test_contact_targets_mark_touching_face() -> None:
    labels = torch.tensor(
        [[[[1, 1, 2, 2], [1, 1, 2, 2]]]], dtype=torch.int64
    )
    boundary, contact_edges = make_contact_targets(labels)
    # The +x contact edge sits between column 1 (id 1) and column 2 (id 2).
    assert contact_edges[0, 2, 0, 0, 1] == 1
    assert contact_edges[0, 2, 0, 0, 0] == 0
    # Both voxels of every touching face are flagged as boundary voxels.
    assert boundary[0, 0, 0, 0, 1] == 1
    assert boundary[0, 0, 0, 0, 2] == 1
    # Interior voxels far from the contact are not boundary.
    assert boundary[0, 0, 0, 0, 0] == 0
    assert boundary[0, 0, 0, 0, 3] == 0


def test_contact_target_dilation_thickens_band_within_foreground() -> None:
    labels = torch.tensor(
        [[[[1, 1, 2, 2], [1, 1, 2, 2]]]], dtype=torch.int64
    )
    thin, thin_edges = make_contact_targets(labels, dilation=0)
    thick, thick_edges = make_contact_targets(labels, dilation=1)
    # Dilation grows the boundary band...
    assert thick.sum() > thin.sum()
    # ...but never leaks outside the foreground...
    foreground = (labels > 0).float().unsqueeze(1)
    assert torch.all(thick <= foreground)
    # ...and leaves the exact contact edges (used for affinity weighting) untouched.
    assert torch.equal(thin_edges, thick_edges)


def test_affinity_loss_runs_with_boundary_head() -> None:
    config = {
        "foreground_pos_weight": 4.0,
        "affinity_negative_weight": 2.0,
        "foreground_bce_weight": 1.0,
        "foreground_dice_weight": 1.0,
        "affinity_bce_weight": 1.0,
        "affinity_dice_weight": 0.5,
        "affinity_contact_weight": 3.0,
        "boundary_pos_weight": 3.0,
        "boundary_bce_weight": 1.0,
        "boundary_dice_weight": 1.0,
    }
    labels = torch.tensor(
        [[[[1, 1, 2, 2], [1, 1, 2, 2]]]], dtype=torch.int64
    )
    logits = torch.zeros((1, 5, 1, 2, 4), requires_grad=True)
    result = AffinityLoss(config)(logits, labels)
    assert result.boundary_bce.item() > 0
    result.total.backward()
    assert logits.grad is not None


def test_balanced_bce_is_invariant_to_negative_density() -> None:
    # The collapsed-head bug: a plain pos_weight BCE divides by the total voxel
    # count, so as the background grows the rare-positive gradient vanishes. The
    # balanced form must stay essentially constant.
    def balanced_loss(pad: int) -> float:
        target = torch.zeros((1, 1, 4, 4, 6 + pad))
        target[0, 0, 1:3, 1:3, 2:4] = 1.0  # a few positive voxels
        logits = torch.full((1, 1, 4, 4, 6 + pad), -6.0)  # predicts "all negative"
        return balanced_bce(logits, target, positive_weight=3.0).item()

    def plain_loss(pad: int) -> float:
        target = torch.zeros((1, 1, 4, 4, 6 + pad))
        target[0, 0, 1:3, 1:3, 2:4] = 1.0
        logits = torch.full((1, 1, 4, 4, 6 + pad), -6.0)
        pos_weight = torch.tensor([3.0])
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target, pos_weight=pos_weight
        ).item()

    dense = balanced_loss(0)
    sparse = balanced_loss(400)  # 400 extra all-background columns
    assert dense > 1.0  # missed positives are strongly penalised
    assert abs(dense - sparse) / dense < 0.05  # invariant to background density
    # The plain form it replaces collapses toward zero as negatives dominate.
    assert plain_loss(400) < 0.1 * plain_loss(0)


def test_boundary_gating_prevents_spurious_split() -> None:
    # One solid neuron with a low-affinity seam in the middle and no boundary.
    labels = np.zeros((4, 4, 8), dtype=np.uint16)
    labels[1:3, 1:3, 1:7] = 1
    foreground = (labels > 0).astype(np.float32)
    affinities = np.zeros((3, *labels.shape), dtype=np.float32)
    affinities[0, :-1] = (labels[:-1] == labels[1:]) & (labels[:-1] > 0)
    affinities[1, :, :-1] = (labels[:, :-1] == labels[:, 1:]) & (labels[:, :-1] > 0)
    affinities[2, :, :, :-1] = (labels[:, :, :-1] == labels[:, :, 1:]) & (labels[:, :, :-1] > 0)
    # Drop the +x affinity along a single seam so plain agglomeration splits it.
    affinities[2, :, :, 3] = 0.0
    boundary = np.zeros(labels.shape, dtype=np.float32)  # no contact boundary anywhere

    plain = affinities_to_instances(foreground, affinities, 0.5, 0.5, 1)
    assert len(np.unique(plain[plain > 0])) == 2  # spurious split

    gated = affinities_to_instances(
        foreground, affinities, 0.5, 0.5, 1,
        boundary_probability=boundary, boundary_threshold=0.5,
    )
    assert len(np.unique(gated[gated > 0])) == 1  # gating heals the seam

