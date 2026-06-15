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
from neuron_seg.data import choose_roi_start, load_split_cases, normalize_intensity
from neuron_seg.inference import affinities_to_instances, sliding_window_predict
from neuron_seg.metrics import instance_metrics, semantic_metrics
from neuron_seg.model import AffinityUNet3D


def float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",")]


def int_list(value: str) -> list[int]:
    return [int(item) for item in value.split(",")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/tuning"))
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
    args = parser.parse_args()

    config = load_config(args.config)
    case = load_split_cases(config["data"]["cache_dir"], "val")[0]
    intensity = np.load(case.intensity_path, mmap_mode="r")
    truth = np.load(case.labels_path, mmap_mode="r")
    if args.full_volume:
        roi_size = tuple(int(value) for value in intensity.shape)
        start = (0, 0, 0)
    else:
        roi_size = tuple(
            min(int(size), dimension)
            for size, dimension in zip(
                config["inference"]["roi_size"], intensity.shape, strict=True
            )
        )
        contact_centers = np.load(case.contact_centers_path)
        center = contact_centers[len(contact_centers) // 2]
        start = choose_roi_start(intensity.shape, roi_size, center)
    slices = tuple(
        slice(offset, offset + size)
        for offset, size in zip(start, roi_size, strict=True)
    )
    image_roi = normalize_intensity(np.asarray(intensity[slices]), case.metadata)
    truth_roi = np.asarray(truth[slices])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AffinityUNet3D(**config["model"]).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    probability = sliding_window_predict(
        model,
        image_roi,
        patch_size=tuple(config["inference"]["patch_size"]),
        overlap=float(config["inference"]["overlap"]),
        batch_size=int(config["inference"]["batch_size"]),
        device=device,
        amp=bool(config["training"]["amp"]),
    )

    rows = []
    combinations = list(
        product(
            args.foreground_thresholds,
            args.affinity_thresholds,
            args.min_instance_sizes,
        )
    )
    for foreground_threshold, affinity_threshold, min_instance_size in tqdm(
        combinations, desc="Threshold search"
    ):
        prediction = affinities_to_instances(
            probability[0],
            probability[1:],
            foreground_threshold=foreground_threshold,
            affinity_threshold=affinity_threshold,
            min_instance_size=min_instance_size,
        )
        metrics = semantic_metrics(prediction > 0, truth_roi > 0)
        metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.5))
        metrics.update(
            {
                "foreground_threshold": foreground_threshold,
                "affinity_threshold": affinity_threshold,
                "min_instance_size": min_instance_size,
            }
        )
        metrics["selection_score"] = (
            metrics["instance_f1_50"]
            + 0.25 * metrics["aggregated_jaccard_index"]
            + 0.10 * metrics["voxel_dice"]
        )
        rows.append(metrics)
        del prediction

    table = pd.DataFrame(rows).sort_values("selection_score", ascending=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "threshold_search.csv", index=False)
    best = table.iloc[0].to_dict()
    best["case_id"] = case.case_id
    best["roi_start_zyx"] = list(start)
    best["roi_shape_zyx"] = list(roi_size)
    (args.output_dir / "best_thresholds.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8"
    )
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
