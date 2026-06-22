from __future__ import annotations

from itertools import product

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import connected_components

# (first_slice, second_slice, affinity_axis) for the +z/+y/+x neighbour pairs.
EDGE_AXES = (
    (np.s_[:-1, :, :], np.s_[1:, :, :], 0),
    (np.s_[:, :-1, :], np.s_[:, 1:, :], 1),
    (np.s_[:, :, :-1], np.s_[:, :, 1:], 2),
)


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
    """Return sigmoid probabilities with shape (C, z, y, x).

    ``C`` is the model's output channel count: 4 for the affinity-only model
    (foreground + 3 affinities) or 5 when a contact-boundary head is present.
    """
    out_channels = int(getattr(model, "out_channels", 4))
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
    probability_sum = np.zeros((out_channels, *image.shape), dtype=np.float32)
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
    boundary_probability: np.ndarray | None = None,
    boundary_threshold: float = 0.5,
) -> np.ndarray:
    """Reconstruct instances by agglomerating high-affinity foreground voxels.

    When ``boundary_probability`` is provided, low-affinity edges are only cut
    where a contact boundary is also predicted: an edge is connected when its
    affinity is high *or* neither endpoint looks like a contact boundary. This
    suppresses spurious splits inside a single neuron while still cutting at
    genuine touching faces.
    """
    foreground = foreground_probability >= foreground_threshold
    foreground_flat = np.flatnonzero(foreground)
    number_of_nodes = len(foreground_flat)
    if number_of_nodes == 0:
        return np.zeros(foreground.shape, dtype=np.uint32)

    node_map = np.full(foreground.shape, -1, dtype=np.int32)
    node_map.ravel()[foreground_flat] = np.arange(number_of_nodes, dtype=np.int32)

    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    for first_slice, second_slice, axis in EDGE_AXES:
        first_fg = foreground[first_slice]
        second_fg = foreground[second_slice]
        affinity = affinity_probability[axis][first_slice]
        first_node = node_map[first_slice]
        second_node = node_map[second_slice]
        connect = affinity >= affinity_threshold
        if boundary_probability is not None:
            no_boundary = (
                np.maximum(
                    boundary_probability[first_slice],
                    boundary_probability[second_slice],
                )
                < boundary_threshold
            )
            connect = connect | no_boundary
        connected = first_fg & second_fg & connect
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


def _supervoxel_labels(
    foreground: np.ndarray,
    affinity_probability: np.ndarray,
    affinity_threshold: float,
) -> np.ndarray:
    """Connected-component oversegmentation of the foreground at a high affinity
    threshold. Returns a label volume (0 = background) with no size filtering."""
    foreground_flat = np.flatnonzero(foreground)
    number_of_nodes = len(foreground_flat)
    if number_of_nodes == 0:
        return np.zeros(foreground.shape, dtype=np.int64)
    node_map = np.full(foreground.shape, -1, dtype=np.int64)
    node_map.ravel()[foreground_flat] = np.arange(number_of_nodes, dtype=np.int64)

    rows: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    for first_slice, second_slice, axis in EDGE_AXES:
        connected = (
            foreground[first_slice]
            & foreground[second_slice]
            & (affinity_probability[axis][first_slice] >= affinity_threshold)
        )
        rows.append(node_map[first_slice][connected])
        columns.append(node_map[second_slice][connected])
    row = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
    column = np.concatenate(columns) if rows else np.empty(0, dtype=np.int64)
    graph = sparse.csr_matrix(
        (np.ones(len(row), dtype=np.uint8), (row, column)),
        shape=(number_of_nodes, number_of_nodes),
    )
    _, component = connected_components(graph, directed=False)
    labels = np.zeros(foreground.shape, dtype=np.int64)
    labels.ravel()[foreground_flat] = component.astype(np.int64) + 1
    return labels


def _mutex_watershed(
    number_of_nodes: int,
    node_u: np.ndarray,
    node_v: np.ndarray,
    attractive_weight: np.ndarray,
    repulsive_weight: np.ndarray,
) -> np.ndarray:
    """Mutex watershed clustering on a graph.

    Each node pair contributes an attractive edge (weight ``attractive_weight``)
    and a repulsive edge (weight ``repulsive_weight``). All edges are processed in
    descending weight order: an attractive edge merges its endpoints' clusters
    unless a mutex constraint forbids it; a repulsive edge adds a mutex constraint.
    Parameter-free given the edge weights. Returns the root id of every node.
    """
    parent = np.arange(number_of_nodes, dtype=np.int64)
    rank = np.zeros(number_of_nodes, dtype=np.int64)
    forbidden: list[set[int]] = [set() for _ in range(number_of_nodes)]

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    edge_count = len(node_u)
    weight = np.concatenate([attractive_weight, repulsive_weight])
    is_repulsive = np.concatenate(
        [np.zeros(edge_count, dtype=bool), np.ones(edge_count, dtype=bool)]
    )
    endpoint_u = np.concatenate([node_u, node_u])
    endpoint_v = np.concatenate([node_v, node_v])
    order = np.argsort(-weight, kind="stable")

    for index in order:
        root_u = find(int(endpoint_u[index]))
        root_v = find(int(endpoint_v[index]))
        if root_u == root_v:
            continue
        if is_repulsive[index]:
            forbidden[root_u].add(root_v)
            forbidden[root_v].add(root_u)
            continue
        if root_v in forbidden[root_u]:
            continue
        if rank[root_u] < rank[root_v]:
            root_u, root_v = root_v, root_u
        parent[root_v] = root_u
        if rank[root_u] == rank[root_v]:
            rank[root_u] += 1
        for other in forbidden[root_v]:
            forbidden[other].discard(root_v)
            forbidden[other].add(root_u)
            forbidden[root_u].add(other)
        forbidden[root_v] = set()

    return np.array([find(node) for node in range(number_of_nodes)], dtype=np.int64)


def mutex_watershed_instances(
    foreground_probability: np.ndarray,
    affinity_probability: np.ndarray,
    foreground_threshold: float,
    min_instance_size: int,
    boundary_probability: np.ndarray | None = None,
    supervoxel_threshold: float = 0.9,
    affinity_repulsion: float = 1.0,
    boundary_repulsion: float = 1.0,
) -> np.ndarray:
    """Reconstruct instances with a supervoxel mutex-watershed agglomeration.

    Foreground voxels are first oversegmented into supervoxels (connected
    components at ``supervoxel_threshold``). A region-adjacency graph is built with
    the mean affinity across each shared face as the attractive weight and
    ``affinity_repulsion * (1 - mean_affinity) + boundary_repulsion * mean_boundary``
    as the repulsive weight. Mutex watershed then partitions the supervoxels with
    global consistency, so a single confident contact (boundary) reliably keeps two
    neurons apart and a single noisy affinity edge cannot split or merge a neuron.
    """
    foreground = foreground_probability >= foreground_threshold
    if not foreground.any():
        return np.zeros(foreground.shape, dtype=np.uint32)

    supervoxels = _supervoxel_labels(
        foreground, affinity_probability, supervoxel_threshold
    )
    number_of_supervoxels = int(supervoxels.max())
    if number_of_supervoxels == 0:
        return np.zeros(foreground.shape, dtype=np.uint32)

    low: list[np.ndarray] = []
    high: list[np.ndarray] = []
    affinity_values: list[np.ndarray] = []
    boundary_values: list[np.ndarray] = []
    for first_slice, second_slice, axis in EDGE_AXES:
        label_first = supervoxels[first_slice]
        label_second = supervoxels[second_slice]
        adjacent = (label_first > 0) & (label_second > 0) & (label_first != label_second)
        if not adjacent.any():
            continue
        first_ids = label_first[adjacent]
        second_ids = label_second[adjacent]
        low.append(np.minimum(first_ids, second_ids))
        high.append(np.maximum(first_ids, second_ids))
        affinity_values.append(affinity_probability[axis][first_slice][adjacent])
        if boundary_probability is not None:
            boundary_values.append(
                np.maximum(
                    boundary_probability[first_slice],
                    boundary_probability[second_slice],
                )[adjacent]
            )

    if not low:
        cluster_of_supervoxel = np.arange(number_of_supervoxels + 1, dtype=np.int64)
    else:
        low_ids = np.concatenate(low)
        high_ids = np.concatenate(high)
        affinity_concat = np.concatenate(affinity_values)
        boundary_concat = (
            np.concatenate(boundary_values)
            if boundary_values
            else np.zeros_like(affinity_concat)
        )
        pair_id = low_ids.astype(np.int64) * (number_of_supervoxels + 1) + high_ids
        unique_pair, inverse = np.unique(pair_id, return_inverse=True)
        inverse = inverse.ravel()
        count = np.bincount(inverse)
        mean_affinity = np.bincount(inverse, weights=affinity_concat) / count
        mean_boundary = np.bincount(inverse, weights=boundary_concat) / count
        edge_u = (unique_pair // (number_of_supervoxels + 1)).astype(np.int64)
        edge_v = (unique_pair % (number_of_supervoxels + 1)).astype(np.int64)
        attractive = mean_affinity
        repulsive = np.clip(
            affinity_repulsion * (1.0 - mean_affinity)
            + boundary_repulsion * mean_boundary,
            0.0,
            None,
        )
        cluster_of_supervoxel = _mutex_watershed(
            number_of_supervoxels + 1, edge_u, edge_v, attractive, repulsive
        )

    instance_of_voxel = cluster_of_supervoxel[supervoxels]
    instance_of_voxel[supervoxels == 0] = 0

    unique_ids, inverse = np.unique(instance_of_voxel, return_inverse=True)
    inverse = inverse.ravel()
    sizes = np.bincount(inverse)
    remap = np.zeros(len(unique_ids), dtype=np.uint32)
    next_id = 1
    for index, (identifier, size) in enumerate(zip(unique_ids, sizes, strict=True)):
        if identifier == 0 or size < min_instance_size:
            continue
        remap[index] = next_id
        next_id += 1
    return remap[inverse].reshape(instance_of_voxel.shape).astype(np.uint32)

