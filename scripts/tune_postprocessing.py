#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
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


def float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def json_ready(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def choose_roi(
    case: PreparedCase,
    intensity_shape: tuple[int, int, int],
    config: dict,
    full_volume: bool,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    if full_volume:
        return (0, 0, 0), tuple(int(value) for value in intensity_shape)

    roi_size = tuple(
        min(int(size), dimension)
        for size, dimension in zip(
            config["inference"]["roi_size"], intensity_shape, strict=True
        )
    )
    contact_centers = np.load(case.contact_centers_path)
    if len(contact_centers):
        center = contact_centers[len(contact_centers) // 2]
    else:
        foreground_centers = np.load(case.foreground_centers_path)
        center = foreground_centers[len(foreground_centers) // 2]
    return choose_roi_start(intensity_shape, roi_size, center), roi_size


def add_selection_score(metrics: dict[str, float], aji_weight: float = 0.25) -> None:
    metrics["selection_score"] = (
        metrics["instance_f1_50"]
        + aji_weight * metrics["aggregated_jaccard_index"]
        + 0.10 * metrics["voxel_dice"]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/tuning"))
    parser.add_argument("--case-id")
    parser.add_argument("--all-cases", action="store_true")
    parser.add_argument("--full-volume", action="store_true")
    parser.add_argument(
        "--foreground-thresholds", type=float_list, default=[0.45, 0.5, 0.55]
    )
    parser.add_argument(
        "--affinity-thresholds", type=float_list, default=[0.3, 0.4, 0.5]
    )
    parser.add_argument(
        "--min-instance-sizes", type=int_list, default=[30, 100, 300]
    )
    parser.add_argument(
        "--boundary-thresholds", type=float_list, default=[0.5]
    )
    parser.add_argument("--boundary-gating", choices=["on", "off"])
    parser.add_argument(
        "--agglomeration", choices=["connected", "mutex"], default="connected"
    )
    parser.add_argument(
        "--supervoxel-thresholds", type=float_list, default=[0.9]
    )
    parser.add_argument(
        "--long-range-repulsions", type=float_list, default=[1.0]
    )
    parser.add_argument(
        "--affinity-repulsions", type=float_list, default=[0.0]
    )
    parser.add_argument(
        "--boundary-repulsions", type=float_list, default=[0.0]
    )
    parser.add_argument(
        "--aji-weight",
        type=float,
        default=0.25,
        help="Weight of AJI in selection_score; raise to penalise fragmented "
        "(over-segmented) threshold choices that transfer poorly to full volume.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    cases = load_split_cases(config["data"]["cache_dir"], "val")
    if args.case_id:
        cases = [case for case in cases if case.case_id == args.case_id]
        if not cases:
            raise ValueError(f"Case {args.case_id} is not in validation split")
    elif not args.all_cases:
        cases = cases[:1]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AffinityUNet3D(**config["model"]).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])

    affinity_offsets = config["model"].get(
        "affinity_offsets", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    num_affinities = len(affinity_offsets)
    boundary_index = 1 + num_affinities
    has_boundary = int(getattr(model, "out_channels", 4)) > boundary_index
    if args.boundary_gating is not None:
        gating_enabled = args.boundary_gating == "on"
    else:
        gating_enabled = bool(config["inference"].get("use_boundary_gating", False))
    use_boundary = has_boundary and gating_enabled
    boundary_thresholds = args.boundary_thresholds if use_boundary else [None]

    mutex = args.agglomeration == "mutex"
    rows = []
    if mutex:
        combinations = list(
            product(
                args.foreground_thresholds,
                args.supervoxel_thresholds,
                args.long_range_repulsions,
                args.affinity_repulsions,
                args.boundary_repulsions,
                args.min_instance_sizes,
            )
        )
    else:
        combinations = list(
            product(
                args.foreground_thresholds,
                args.affinity_thresholds,
                args.min_instance_sizes,
                boundary_thresholds,
            )
        )
    for case in tqdm(cases, desc="Validation cases"):
        intensity = np.load(case.intensity_path, mmap_mode="r")
        truth = np.load(case.labels_path, mmap_mode="r")
        start, roi_size = choose_roi(case, intensity.shape, config, args.full_volume)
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
        for combination in tqdm(
            combinations, desc=f"Threshold search {case.case_id}", leave=False
        ):
            if mutex:
                (
                    foreground_threshold,
                    supervoxel_threshold,
                    long_range_repulsion,
                    affinity_repulsion,
                    boundary_repulsion,
                    min_instance_size,
                ) = combination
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
                extra = {
                    "foreground_threshold": foreground_threshold,
                    "supervoxel_threshold": supervoxel_threshold,
                    "long_range_repulsion": long_range_repulsion,
                    "affinity_repulsion": affinity_repulsion,
                    "boundary_repulsion": boundary_repulsion,
                    "min_instance_size": min_instance_size,
                }
            else:
                (
                    foreground_threshold,
                    affinity_threshold,
                    min_instance_size,
                    boundary_threshold,
                ) = combination
                prediction = affinities_to_instances(
                    probability[0],
                    probability[1:4],
                    foreground_threshold=foreground_threshold,
                    affinity_threshold=affinity_threshold,
                    min_instance_size=min_instance_size,
                    boundary_probability=(
                        probability[boundary_index]
                        if boundary_threshold is not None
                        else None
                    ),
                    boundary_threshold=(
                        boundary_threshold if boundary_threshold is not None else 0.5
                    ),
                )
                extra = {
                    "foreground_threshold": foreground_threshold,
                    "affinity_threshold": affinity_threshold,
                    "min_instance_size": min_instance_size,
                    "boundary_threshold": (
                        float(boundary_threshold)
                        if boundary_threshold is not None
                        else -1.0
                    ),
                }
            metrics = semantic_metrics(prediction > 0, truth_roi > 0)
            metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.5))
            metrics.update(
                {
                    "case_id": case.case_id,
                    "roi_start_zyx": list(start),
                    "roi_shape_zyx": list(roi_size),
                    **extra,
                }
            )
            add_selection_score(metrics, aji_weight=args.aji_weight)
            rows.append(metrics)
            del prediction
        del probability, image_roi, truth_roi

    args.output_dir.mkdir(parents=True, exist_ok=True)
    case_table = pd.DataFrame(rows)
    case_table.to_csv(args.output_dir / "threshold_search_cases.csv", index=False)
    if mutex:
        group_columns = [
            "foreground_threshold",
            "supervoxel_threshold",
            "long_range_repulsion",
            "affinity_repulsion",
            "boundary_repulsion",
            "min_instance_size",
        ]
    else:
        group_columns = [
            "foreground_threshold",
            "affinity_threshold",
            "min_instance_size",
            "boundary_threshold",
        ]
    metric_columns = [
        column
        for column in case_table.select_dtypes(include="number").columns
        if column not in group_columns
    ]
    table = (
        case_table.groupby(group_columns, as_index=False)[metric_columns]
        .mean()
        .sort_values("selection_score", ascending=False)
    )
    table["case_count"] = len(cases)
    table.to_csv(args.output_dir / "threshold_search.csv", index=False)
    best = {key: json_ready(value) for key, value in table.iloc[0].to_dict().items()}
    best["case_ids"] = [case.case_id for case in cases]
    best["full_volume"] = args.full_volume
    (args.output_dir / "best_thresholds.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8"
    )
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
