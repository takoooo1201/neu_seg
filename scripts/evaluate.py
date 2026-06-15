#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from neuron_seg.config import load_config
from neuron_seg.data import (
    choose_roi_start,
    load_split_cases,
    normalize_intensity,
)
from neuron_seg.inference import affinities_to_instances, sliding_window_predict
from neuron_seg.metrics import instance_metrics, semantic_metrics
from neuron_seg.model import AffinityUNet3D
from neuron_seg.visualization import save_prediction_figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--case-id")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/evaluation"))
    parser.add_argument("--full-volume", action="store_true")
    parser.add_argument("--foreground-threshold", type=float)
    parser.add_argument("--affinity-threshold", type=float)
    parser.add_argument("--min-instance-size", type=int)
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


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cache_dir = config["data"]["cache_dir"]
    cases = load_split_cases(cache_dir, args.split)
    if args.case_id:
        cases = [case for case in cases if case.case_id == args.case_id]
        if not cases:
            raise ValueError(f"Case {args.case_id} is not in split {args.split}")
    case = cases[0]

    intensity = np.load(case.intensity_path, mmap_mode="r")
    truth = np.load(case.labels_path, mmap_mode="r")
    if args.full_volume:
        start = (0, 0, 0)
        roi_size = tuple(int(value) for value in intensity.shape)
    else:
        configured_size = tuple(int(value) for value in config["inference"]["roi_size"])
        roi_size = tuple(
            min(size, dimension)
            for size, dimension in zip(configured_size, intensity.shape, strict=True)
        )
        contact_centers = np.load(case.contact_centers_path)
        if len(contact_centers):
            center = contact_centers[len(contact_centers) // 2]
        else:
            foreground_centers = np.load(case.foreground_centers_path)
            center = foreground_centers[len(foreground_centers) // 2]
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
    prediction = affinities_to_instances(
        probability[0],
        probability[1:],
        foreground_threshold=foreground_threshold,
        affinity_threshold=affinity_threshold,
        min_instance_size=min_instance_size,
    )

    metrics = semantic_metrics(prediction > 0, truth_roi > 0)
    metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.5))
    metrics.update(instance_metrics(prediction, truth_roi, iou_threshold=0.75))
    metrics.update(
        {
            "case_id": case.case_id,
            "split": args.split,
            "roi_start_zyx": list(start),
            "roi_shape_zyx": list(roi_size),
            "foreground_threshold": foreground_threshold,
            "affinity_threshold": affinity_threshold,
            "min_instance_size": min_instance_size,
        }
    )

    output_dir = args.output_dir / case.case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    affine = np.asarray(case.metadata["affine"])
    save_nifti(prediction, affine, start, output_dir / "prediction_labels.nii.gz")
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
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
