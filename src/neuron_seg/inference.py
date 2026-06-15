from __future__ import annotations

from itertools import product

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def _window_starts(dimension: int, patch: int, overlap: float) -> list[int]:
    if dimension <= patch:
        return [0]
    stride = max(int(round(patch * (1.0 - overlap))), 1)
    starts = list(range(0, dimension - patch + 1, stride))
    if starts[-1] != dimension - patch:
        starts.append(dimension - patch)
    return starts


def _gaussian_weight(shape: tuple[int, int, int]) -> np.ndarray:
    coordinates = [np.linspace(-1.0, 1.0, size, dtype=np.float32) for size in shape]
    z, y, x = np.meshgrid(*coordinates, indexing="ij")
    weight = np.exp(-2.0 * (z * z + y * y + x * x))
    return np.maximum(weight, 0.01).astype(np.float32)


@torch.inference_mode()
def sliding_window_predict(
    model: torch.nn.Module,
    image: np.ndarray,
    patch_size: tuple[int, int, int],
    overlap: float,
    batch_size: int,
    device: torch.device,
    amp: bool,
) -> np.ndarray:
    """Return sigmoid probabilities with shape (4, z, y, x)."""
    original_shape = image.shape
    pad_width = tuple((0, max(patch - size, 0)) for size, patch in zip(image.shape, patch_size))
    if any(width[1] for width in pad_width):
        image = np.pad(image, pad_width, mode="constant")

    starts = [
        _window_starts(dimension, patch, overlap)
        for dimension, patch in zip(image.shape, patch_size, strict=True)
    ]
    locations = list(product(*starts))
    weight = _gaussian_weight(patch_size)
    probability_sum = np.zeros((4, *image.shape), dtype=np.float32)
    weight_sum = np.zeros(image.shape, dtype=np.float32)

    model.eval()
    for offset in range(0, len(locations), batch_size):
        batch_locations = locations[offset : offset + batch_size]
        patches = []
        for z, y, x in batch_locations:
            patches.append(
                image[
                    z : z + patch_size[0],
                    y : y + patch_size[1],
                    x : x + patch_size[2],
                ]
            )
        tensor = torch.from_numpy(np.stack(patches)[:, None]).to(
            device=device, dtype=torch.float32
        )
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=amp and device.type == "cuda",
        ):
            batch_probability = torch.sigmoid(model(tensor)).float().cpu().numpy()

        for probability, (z, y, x) in zip(
            batch_probability, batch_locations, strict=True
        ):
            slices = (
                slice(z, z + patch_size[0]),
                slice(y, y + patch_size[1]),
                slice(x, x + patch_size[2]),
            )
            probability_sum[(slice(None), *slices)] += probability * weight
            weight_sum[slices] += weight

    probability_sum /= np.maximum(weight_sum[None], 1e-6)
    return probability_sum[
        :,
        : original_shape[0],
        : original_shape[1],
        : original_shape[2],
    ]


def affinities_to_instances(
    foreground_probability: np.ndarray,
    affinity_probability: np.ndarray,
    foreground_threshold: float,
    affinity_threshold: float,
    min_instance_size: int,
) -> np.ndarray:
    foreground = foreground_probability >= foreground_threshold
    foreground_flat = np.flatnonzero(foreground)
    number_of_nodes = len(foreground_flat)
    if number_of_nodes == 0:
        return np.zeros(foreground.shape, dtype=np.uint32)

    node_map = np.full(foreground.shape, -1, dtype=np.int32)
    node_map.ravel()[foreground_flat] = np.arange(number_of_nodes, dtype=np.int32)

    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    edge_specs = (
        (
            foreground[:-1],
            foreground[1:],
            affinity_probability[0, :-1],
            node_map[:-1],
            node_map[1:],
        ),
        (
            foreground[:, :-1],
            foreground[:, 1:],
            affinity_probability[1, :, :-1],
            node_map[:, :-1],
            node_map[:, 1:],
        ),
        (
            foreground[:, :, :-1],
            foreground[:, :, 1:],
            affinity_probability[2, :, :, :-1],
            node_map[:, :, :-1],
            node_map[:, :, 1:],
        ),
    )
    for first_fg, second_fg, affinity, first_node, second_node in edge_specs:
        connected = first_fg & second_fg & (affinity >= affinity_threshold)
        rows.append(first_node[connected])
        columns.append(second_node[connected])

    if rows:
        row = np.concatenate(rows)
        column = np.concatenate(columns)
    else:
        row = np.empty(0, dtype=np.int32)
        column = np.empty(0, dtype=np.int32)
    graph = sparse.csr_matrix(
        (np.ones(len(row), dtype=np.uint8), (row, column)),
        shape=(number_of_nodes, number_of_nodes),
    )
    _, component = connected_components(graph, directed=False)
    component = component.astype(np.int64) + 1

    sizes = np.bincount(component)
    keep = sizes >= min_instance_size
    keep[0] = False
    old_ids = np.flatnonzero(keep)
    remap = np.zeros(len(sizes), dtype=np.uint32)
    remap[old_ids] = np.arange(1, len(old_ids) + 1, dtype=np.uint32)

    output = np.zeros(foreground.shape, dtype=np.uint32)
    output.ravel()[foreground_flat] = remap[component]
    return output

