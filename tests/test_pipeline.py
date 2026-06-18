import numpy as np
import torch

from neuron_seg.inference import affinities_to_instances
from neuron_seg.losses import AffinityLoss, make_affinity_targets, make_contact_targets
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


def test_model_preserves_spatial_shape() -> None:
    model = AffinityUNet3D(base_channels=4, dropout=0.0)
    output = model(torch.randn(1, 1, 32, 40, 48))
    assert output.shape == (1, 4, 32, 40, 48)


def test_boundary_model_has_extra_channel() -> None:
    model = AffinityUNet3D(base_channels=4, dropout=0.0, predict_boundary=True)
    assert model.out_channels == 5
    output = model(torch.randn(1, 1, 32, 40, 48))
    assert output.shape == (1, 5, 32, 40, 48)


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


def test_affinity_loss_runs_with_boundary_head() -> None:
    config = {
        "foreground_pos_weight": 4.0,
        "affinity_negative_weight": 2.0,
        "foreground_bce_weight": 1.0,
        "foreground_dice_weight": 1.0,
        "affinity_bce_weight": 1.0,
        "affinity_dice_weight": 0.5,
        "affinity_contact_weight": 3.0,
        "boundary_pos_weight": 8.0,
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

