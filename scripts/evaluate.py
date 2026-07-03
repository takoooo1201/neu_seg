#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

from neuron_seg.config import load_config
from neuron_seg.data import (
    PreparedCase,
    choose_roi_start,
    load_split_cases,
    normalize_intensity,
)
from neuron_seg.inference import (
    affinities_to_instances,
    mutex_watershed_instances,
    sliding_window_predict,
)
from neuron_seg.metrics import instance_metrics, semantic_metrics
from neuron_seg.model import AffinityUNet3D
from neuron_seg.visualization import save_prediction_figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--case-id")
    parser.add_argument("--all-cases", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--full-volume", action="store_true")
    parser.add_argument("--foreground-threshold", type=float)
    parser.add_argument("--affinity-threshold", type=float)
    parser.add_argument("--min-instance-size", type=int)
    parser.add_argument("--boundary-threshold", type=float)
    parser.add_argument("--boundary-gating", choices=["on", "off"])
    parser.add_argument(
        "--agglomeration", choices=["connected", "mutex"], default="connected"
    )
    parser.add_argument("--supervoxel-threshold", type=float, default=0.9)
    parser.add_argument("--long-range-repulsion", type=float, default=1.0)
    parser.add_argument("--affinity-repulsion", type=float, default=0.0)
    parser.add_argument("--boundary-repulsion", type=float, default=0.0)
    parser.add_argument("--no-save-probability", action="store_true")
    return parser.parse_args()


def save_nifti(
    data_zyx: np.ndarray,
    affine_xyz: np.ndarray,
    start_zyx: tuple[int, int, int],
    output_path: Path,
) -> None:
    translation = np.eye(4)
    translation[:3, 3] = [start_zyx[2], start_zyx[1], start_zyx[0]]
    cropped_affine = affine_xyz @ translation
    image = nib.Nifti1Image(data_zyx.transpose(2, 1, 0), cropped_affine)
    nib.save(image, output_path)


def semantic_metrics_with_counts(
    prediction_mask: np.ndarray, target_mask: np.ndarray
) -> dict[str, float]:
    metrics = semantic_metrics(prediction_mask, target_mask)
    true_positive = int(np.count_nonzero(prediction_mask & target_mask))
    false_positive = int(np.count_nonzero(prediction_mask & ~target_mask))
    false_negative = int(np.count_nonzero(~prediction_mask & target_mask))
    true_negative = int(np.count_nonzero(~prediction_mask & ~target_mask))
    metrics.update(
        {
            "voxel_tp": float(true_positive),
            "voxel_fp": float(false_positive),
            "voxel_fn": float(false_negative),
            "voxel_tn": float(true_negative),
        }
    )
    return metrics


def choose_roi(
    case: PreparedCase,
    intensity_shape: tuple[int, int, int],
    config: dict,
    full_volume: bool,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if full_volume:
        return (0, 0, 0), tuple(int(value) for value in intensity_shape)

    configured_size = tuple(int(value) for value in config["inference"]["roi_size"])
    roi_size = tuple(
        min(size, dimension)
        for size, dimension in zip(configured_size, intensity_shape, strict=True)
    )
    contact_centers = np.load(case.contact_centers_path)
    if len(contact_centers):
        center = contact_centers[len(contact_centers) // 2]
    else:
        foreground_centers = np.load(case.foreground_centers_path)
        center = foreground_centers[len(foreground_centers) // 2]
    return choose_roi_start(intensity_shape, roi_size, center), roi_size


def evaluate_case(
    *,
    case: PreparedCase,
    split: str,
    config: dict,
    model: AffinityUNet3D,
    device: torch.device,
    output_root: Path,
    full_volume: bool,
    foreground_threshold: float,
    affinity_threshold: float,
    min_instance_size: int,
    boundary_threshold: float | None,
    agglomeration: str,
    supervoxel_threshold: float,
    long_range_repulsion: float,
    affinity_repulsion: float,
    boundary_repulsion: float,
    affinity_offsets: list[list[int]],
    save_probability: bool,
) -> dict[str, float | str | list[int]]:
    intensity = np.load(case.intensity_path, mmap_mode="r")
    truth = np.load(case.labels_path, mmap_mode="r")
    start, roi_size = choose_roi(case, intensity.shape, config, full_volume)
    slices = tuple(
        slice(offset, offset + size)
        for offset, size in zip(start, roi_size, strict=True)
    )
    image_roi = normalize_intensity(np.asarray(intensity[slices]), case.metadata)
    truth_roi = np.asarray(truth[slices])

    probability = sliding_window_predict(
        model,
        image_roi,
        patch_size=tuple(config["inference"]["patch_size"]),
        overlap=float(config["inference"]["overlap"]),
        batch_size=int(config["inference"]["batch_size"]),
        device=device,
        amp=bool(config["training"]["amp"]),
    )
    num_affinities = len(affinity_offsets)
    boundary_index = 1 + num_affinities
    has_boundary = probability.shape[0] > boundary_index
    if agglomeration == "mutex":
        prediction = mutex_watershed_instances(
            probability[0],
            probability[1 : 1 + num_affinities],
            affinity_offsets=affinity_offsets,
            foreground_threshold=foreground_threshold,
            min_instance_size=min_instance_size,
            boundary_probability=probability[boundary_index] if has_boundary else None,
            supervoxel_threshold=supervoxel_threshold,
            long_range_repulsion=long_range_repulsion,
            affinity_repulsion=affinity_repulsion,
            boundary_repulsion=boundary_repulsion,
        )
        use_boundary = has_boundary
    else:
        use_boundary = has_boundary and boundary_threshold is not None
        prediction = affinities_to_instances(
            probability[0],
            probability[1:4],
            foreground_threshold=foreground_threshold,
            affinity_threshold=affinity_threshold,
            min_instance_size=min_instance_size,
            boundary_probability=probability[boundary_index] if use_boundary else None,
            boundary_threshold=boundary_threshold if use_boundary else 0.5,
        )

    metrics = semantic_metrics_with_counts(prediction > 0, truth_roi > 0)
    metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.5))
    metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.75))
    metrics.update(
        {
            "case_id": case.case_id,
            "split": split,
            "roi_start_zyx": list(start),
            "roi_shape_zyx": list(roi_size),
            "agglomeration": agglomeration,
            "foreground_threshold": foreground_threshold,
            "affinity_threshold": affinity_threshold,
            "min_instance_size": min_instance_size,
            "boundary_gating": use_boundary and agglomeration == "connected",
            "boundary_threshold": float(boundary_threshold)
            if (use_boundary and agglomeration == "connected")
            else 0.0,
            "supervoxel_threshold": supervoxel_threshold,
            "long_range_repulsion": long_range_repulsion,
            "affinity_repulsion": affinity_repulsion,
            "boundary_repulsion": boundary_repulsion,
        }
    )

    output_dir = output_root / case.case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    affine = np.asarray(case.metadata["affine"])
    save_nifti(prediction, affine, start, output_dir / "prediction_labels.nii.gz")
    if save_probability:
        save_nifti(
            probability[0].astype(np.float32),
            affine,
            start,
            output_dir / "foreground_probability.nii.gz",
        )
    save_prediction_figure(
        image_roi, truth_roi, prediction, output_dir / "comparison.png"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def write_metrics_csv(rows: list[dict], output_path: Path) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def aggregate_metrics(rows: list[dict]) -> dict[str, object]:
    numeric_keys = [
        key
        for key in sorted({key for row in rows for key in row})
        if all(isinstance(row.get(key), int | float) for row in rows if key in row)
    ]
    mean_metrics = {
        key: float(np.mean([float(row[key]) for row in rows if key in row]))
        for key in numeric_keys
    }

    tp = sum(float(row["voxel_tp"]) for row in rows)
    fp = sum(float(row["voxel_fp"]) for row in rows)
    fn = sum(float(row["voxel_fn"]) for row in rows)
    tn = sum(float(row["voxel_tn"]) for row in rows)
    voxel_precision = safe_ratio(tp, tp + fp)
    voxel_recall = safe_ratio(tp, tp + fn)
    voxel_f1 = safe_ratio(2.0 * voxel_precision * voxel_recall, voxel_precision + voxel_recall)
    voxel_global = {
        "voxel_accuracy": safe_ratio(tp + tn, tp + fp + fn + tn),
        "voxel_precision": voxel_precision,
        "voxel_recall": voxel_recall,
        "voxel_f1": voxel_f1,
        "voxel_dice": voxel_f1,
        "voxel_iou": safe_ratio(tp, tp + fp + fn),
        "voxel_specificity": safe_ratio(tn, tn + fp),
        "voxel_tp": tp,
        "voxel_fp": fp,
        "voxel_fn": fn,
        "voxel_tn": tn,
    }

    instance_global = {}
    for suffix in ("50", "75"):
        inst_tp = sum(float(row[f"instance_tp_{suffix}"]) for row in rows)
        inst_fp = sum(float(row[f"instance_fp_{suffix}"]) for row in rows)
        inst_fn = sum(float(row[f"instance_fn_{suffix}"]) for row in rows)
        matched_iou = sum(
            float(row[f"instance_tp_{suffix}"])
            * float(row[f"instance_mean_matched_iou_{suffix}"])
            for row in rows
        )
        precision = safe_ratio(inst_tp, inst_tp + inst_fp)
        recall = safe_ratio(inst_tp, inst_tp + inst_fn)
        f1 = safe_ratio(2.0 * precision * recall, precision + recall)
        instance_global.update(
            {
                f"instance_tp_{suffix}": inst_tp,
                f"instance_fp_{suffix}": inst_fp,
                f"instance_fn_{suffix}": inst_fn,
                f"instance_precision_{suffix}": precision,
                f"instance_recall_{suffix}": recall,
                f"instance_f1_{suffix}": f1,
                f"instance_mean_matched_iou_{suffix}": safe_ratio(matched_iou, inst_tp),
                f"panoptic_quality_{suffix}": safe_ratio(
                    matched_iou, inst_tp + 0.5 * inst_fp + 0.5 * inst_fn
                ),
            }
        )
    instance_global["instance_true_count"] = sum(
        float(row["instance_true_count"]) for row in rows
    )
    instance_global["instance_pred_count"] = sum(
        float(row["instance_pred_count"]) for row in rows
    )
    instance_global["split_object_count"] = sum(
        float(row["split_object_count"]) for row in rows
    )
    instance_global["merge_object_count"] = sum(
        float(row["merge_object_count"]) for row in rows
    )
    return {
        "case_count": len(rows),
        "mean": mean_metrics,
        "global": {**voxel_global, **instance_global},
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cache_dir = config["data"]["cache_dir"]
    cases = load_split_cases(cache_dir, args.split)
    if args.case_id:
        cases = [case for case in cases if case.case_id == args.case_id]
        if not cases:
            raise ValueError(f"Case {args.case_id} is not in split {args.split}")
    elif not args.all_cases:
        cases = cases[:1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AffinityUNet3D(**config["model"]).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    affinity_offsets = config["model"].get(
        "affinity_offsets", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    foreground_threshold = (
        args.foreground_threshold
        if args.foreground_threshold is not None
        else float(config["inference"]["foreground_threshold"])
    )
    affinity_threshold = (
        args.affinity_threshold
        if args.affinity_threshold is not None
        else float(config["inference"]["affinity_threshold"])
    )
    min_instance_size = (
        args.min_instance_size
        if args.min_instance_size is not None
        else int(config["inference"]["min_instance_size"])
    )
    if args.boundary_gating is not None:
        gating_enabled = args.boundary_gating == "on"
    else:
        gating_enabled = bool(config["inference"].get("use_boundary_gating", False))
    boundary_threshold = (
        (
            args.boundary_threshold
            if args.boundary_threshold is not None
            else float(config["inference"].get("boundary_threshold", 0.5))
        )
        if gating_enabled and int(getattr(model, "out_channels", 4)) >= 5
        else None
    )

    rows = []
    for case in tqdm(cases, desc=f"Evaluate {args.split}"):
        metrics = evaluate_case(
            case=case,
            split=args.split,
            config=config,
            model=model,
            device=device,
            output_root=args.output_dir,
            full_volume=args.full_volume,
            foreground_threshold=foreground_threshold,
            affinity_threshold=affinity_threshold,
            min_instance_size=min_instance_size,
            boundary_threshold=boundary_threshold,
            agglomeration=args.agglomeration,
            supervoxel_threshold=args.supervoxel_threshold,
            long_range_repulsion=args.long_range_repulsion,
            affinity_repulsion=args.affinity_repulsion,
            boundary_repulsion=args.boundary_repulsion,
            affinity_offsets=affinity_offsets,
            save_probability=not args.no_save_probability,
        )
        rows.append(metrics)
        print(json.dumps(metrics, indent=2))

    write_metrics_csv(rows, args.output_dir / "metrics.csv")
    summary = aggregate_metrics(rows)
    summary.update(
        {
            "split": args.split,
            "full_volume": args.full_volume,
            "foreground_threshold": foreground_threshold,
            "affinity_threshold": affinity_threshold,
            "min_instance_size": min_instance_size,
            "boundary_gating": boundary_threshold is not None,
            "boundary_threshold": boundary_threshold,
            "agglomeration": args.agglomeration,
            "supervoxel_threshold": args.supervoxel_threshold,
            "long_range_repulsion": args.long_range_repulsion,
            "affinity_repulsion": args.affinity_repulsion,
            "boundary_repulsion": args.boundary_repulsion,
        }
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
