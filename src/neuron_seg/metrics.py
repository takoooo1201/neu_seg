from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from neuron_seg.losses import (
    DEFAULT_AFFINITY_OFFSETS,
    make_affinity_targets,
    make_contact_targets,
)


@dataclass
class BinaryCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    true_negative: int = 0

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        prediction = prediction.bool()
        target = target.bool()
        self.true_positive += int((prediction & target).sum())
        self.false_positive += int((prediction & ~target).sum())
        self.false_negative += int((~prediction & target).sum())
        self.true_negative += int((~prediction & ~target).sum())

    def as_metrics(self, prefix: str = "") -> dict[str, float]:
        tp = self.true_positive
        fp = self.false_positive
        fn = self.false_negative
        tn = self.true_negative
        epsilon = 1e-8
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1 = 2.0 * precision * recall / (precision + recall + epsilon)
        return {
            f"{prefix}accuracy": (tp + tn) / (tp + fp + fn + tn + epsilon),
            f"{prefix}precision": precision,
            f"{prefix}recall": recall,
            f"{prefix}f1": f1,
            f"{prefix}dice": f1,
            f"{prefix}iou": tp / (tp + fp + fn + epsilon),
            f"{prefix}specificity": tn / (tn + fp + epsilon),
        }


def update_batch_counts(
    logits: torch.Tensor,
    labels: torch.Tensor,
    foreground_counts: BinaryCounts,
    affinity_counts: BinaryCounts,
    boundary_counts: BinaryCounts | None = None,
    threshold: float = 0.5,
    boundary_dilation: int = 0,
    affinity_offsets=DEFAULT_AFFINITY_OFFSETS,
) -> None:
    if affinity_offsets is None:
        affinity_offsets = DEFAULT_AFFINITY_OFFSETS
    num_affinities = len(affinity_offsets)
    foreground, affinities, valid = make_affinity_targets(labels, affinity_offsets)
    foreground_prediction = torch.sigmoid(logits[:, :1]) >= threshold
    affinity_prediction = torch.sigmoid(logits[:, 1 : 1 + num_affinities]) >= threshold
    foreground_counts.update(foreground_prediction, foreground)
    affinity_counts.update(affinity_prediction[valid], affinities[valid])
    if boundary_counts is not None and logits.shape[1] > 1 + num_affinities:
        boundary_target, _ = make_contact_targets(labels, dilation=boundary_dilation)
        boundary_prediction = (
            torch.sigmoid(logits[:, 1 + num_affinities : 2 + num_affinities]) >= threshold
        )
        boundary_counts.update(boundary_prediction, boundary_target.bool())


def semantic_metrics(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    counts = BinaryCounts()
    counts.update(torch.from_numpy(prediction), torch.from_numpy(target))
    return counts.as_metrics(prefix="voxel_")


def _counts_by_id(labels: np.ndarray) -> dict[int, int]:
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    return {int(label_id): int(count) for label_id, count in zip(ids, counts, strict=True)}


def _overlap_table(
    truth: np.ndarray, prediction: np.ndarray
) -> tuple[dict[int, int], dict[int, int], list[tuple[float, int, int, int]]]:
    true_counts = _counts_by_id(truth)
    pred_counts = _counts_by_id(prediction)
    mask = (truth > 0) & (prediction > 0)
    if not np.any(mask):
        return true_counts, pred_counts, []

    pairs, intersections = np.unique(
        np.stack([truth[mask], prediction[mask]], axis=1), axis=0, return_counts=True
    )
    candidates = []
    for (true_id, pred_id), intersection in zip(pairs, intersections, strict=True):
        true_id = int(true_id)
        pred_id = int(pred_id)
        intersection = int(intersection)
        union = true_counts[true_id] + pred_counts[pred_id] - intersection
        candidates.append((intersection / union, true_id, pred_id, intersection))
    candidates.sort(reverse=True)
    return true_counts, pred_counts, candidates


def instance_metrics(
    prediction: np.ndarray,
    truth: np.ndarray,
    iou_threshold: float = 0.5,
    overlap_fraction: float = 0.1,
) -> dict[str, float]:
    true_counts, pred_counts, candidates = _overlap_table(truth, prediction)
    matched_true: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[tuple[float, int, int, int]] = []

    for candidate in candidates:
        iou, true_id, pred_id, _ = candidate
        if iou < iou_threshold:
            break
        if true_id not in matched_true and pred_id not in matched_pred:
            matched_true.add(true_id)
            matched_pred.add(pred_id)
            matches.append(candidate)

    true_positive = len(matches)
    false_positive = len(pred_counts) - true_positive
    false_negative = len(true_counts) - true_positive
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    sum_iou = sum(match[0] for match in matches)
    panoptic_quality = sum_iou / max(
        true_positive + 0.5 * false_positive + 0.5 * false_negative, 1e-8
    )

    best_by_true: dict[int, list[tuple[int, int]]] = {}
    best_by_pred: dict[int, list[tuple[int, int]]] = {}
    for _, true_id, pred_id, intersection in candidates:
        best_by_true.setdefault(true_id, []).append((pred_id, intersection))
        best_by_pred.setdefault(pred_id, []).append((true_id, intersection))
    split_count = sum(
        sum(intersection / true_counts[true_id] >= overlap_fraction for _, intersection in overlaps)
        > 1
        for true_id, overlaps in best_by_true.items()
    )
    merge_count = sum(
        sum(intersection / pred_counts[pred_id] >= overlap_fraction for _, intersection in overlaps)
        > 1
        for pred_id, overlaps in best_by_pred.items()
    )

    aji_matched_pred: set[int] = set()
    aji_intersection = 0
    aji_union = 0
    for true_id in true_counts:
        options = [
            item
            for item in candidates
            if item[1] == true_id and item[2] not in aji_matched_pred
        ]
        if options:
            iou, _, pred_id, intersection = max(options)
            if iou > 0:
                aji_matched_pred.add(pred_id)
                aji_intersection += intersection
                aji_union += true_counts[true_id] + pred_counts[pred_id] - intersection
                continue
        aji_union += true_counts[true_id]
    aji_union += sum(
        count for pred_id, count in pred_counts.items() if pred_id not in aji_matched_pred
    )

    suffix = str(int(round(iou_threshold * 100)))
    metrics = {
        "instance_true_count": float(len(true_counts)),
        "instance_pred_count": float(len(pred_counts)),
        f"instance_tp_{suffix}": float(true_positive),
        f"instance_fp_{suffix}": float(false_positive),
        f"instance_fn_{suffix}": float(false_negative),
        f"instance_precision_{suffix}": precision,
        f"instance_recall_{suffix}": recall,
        f"instance_f1_{suffix}": f1,
        f"instance_mean_matched_iou_{suffix}": sum_iou / max(true_positive, 1),
        f"panoptic_quality_{suffix}": panoptic_quality,
    }
    if iou_threshold == 0.5:
        metrics.update(
            {
                "aggregated_jaccard_index": aji_intersection / max(aji_union, 1),
                "split_object_count": float(split_count),
                "merge_object_count": float(merge_count),
            }
        )
    return metrics
