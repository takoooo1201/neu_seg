import numpy as np
import torch

from neuron_seg.inference import affinities_to_instances
from neuron_seg.losses import make_affinity_targets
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

