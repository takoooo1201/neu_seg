#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert compressed NIfTI volumes to patch-friendly z/y/x NumPy memmaps."
    )
    parser.add_argument("--input-dir", type=Path, default=Path("output"))
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-foreground-centers", type=int, default=200_000)
    parser.add_argument("--max-contact-centers", type=int, default=100_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sample_rows(
    rows: np.ndarray, maximum: int, rng: np.random.Generator
) -> np.ndarray:
    if len(rows) > maximum:
        rows = rows[rng.choice(len(rows), size=maximum, replace=False)]
    return np.asarray(rows, dtype=np.int32)


def find_contact_centers(labels: np.ndarray) -> np.ndarray:
    contacts = []
    for axis in range(3):
        first_slice = [slice(None)] * 3
        second_slice = [slice(None)] * 3
        first_slice[axis] = slice(None, -1)
        second_slice[axis] = slice(1, None)
        first = labels[tuple(first_slice)]
        second = labels[tuple(second_slice)]
        mask = (first > 0) & (second > 0) & (first != second)
        coordinates = np.argwhere(mask)
        if len(coordinates):
            contacts.append(coordinates)
            neighbor_coordinates = coordinates.copy()
            neighbor_coordinates[:, axis] += 1
            contacts.append(neighbor_coordinates)
    if not contacts:
        return np.empty((0, 3), dtype=np.int32)
    return np.unique(np.concatenate(contacts, axis=0), axis=0).astype(np.int32)


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    case_dirs = sorted(path for path in args.input_dir.glob("output_*") if path.is_dir())
    if len(case_dirs) != 10:
        raise ValueError(f"Expected 10 synthesized brains, found {len(case_dirs)}")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    prepared_cases = []
    for source_dir in tqdm(case_dirs, desc="Preparing brains"):
        case_id = source_dir.name
        target_dir = args.cache_dir / "cases" / case_id
        target_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = target_dir / "metadata.json"
        if metadata_path.exists() and not args.overwrite:
            prepared_cases.append(json.loads(metadata_path.read_text(encoding="utf-8")))
            continue

        intensity_image = nib.load(str(source_dir / "intensity.nii.gz"))
        label_image = nib.load(str(source_dir / "labels.nii.gz"))
        intensity = np.ascontiguousarray(
            np.asarray(intensity_image.dataobj).transpose(2, 1, 0)
        )
        labels = np.ascontiguousarray(np.asarray(label_image.dataobj).transpose(2, 1, 0))

        np.save(target_dir / "intensity.npy", intensity)
        np.save(target_dir / "labels.npy", labels)

        foreground_flat = np.flatnonzero(labels)
        selected_flat = foreground_flat
        if len(selected_flat) > args.max_foreground_centers:
            selected_flat = rng.choice(
                selected_flat, size=args.max_foreground_centers, replace=False
            )
        foreground_centers = np.stack(
            np.unravel_index(selected_flat, labels.shape), axis=1
        ).astype(np.int32)
        contact_centers = sample_rows(
            find_contact_centers(labels), args.max_contact_centers, rng
        )
        np.save(target_dir / "foreground_centers.npy", foreground_centers)
        np.save(target_dir / "contact_centers.npy", contact_centers)

        sample_size = min(intensity.size, 2_000_000)
        intensity_sample = intensity.ravel()[
            rng.choice(intensity.size, size=sample_size, replace=False)
        ]
        instance_counts = np.bincount(labels.ravel().astype(np.int64))[1:]
        instance_counts = instance_counts[instance_counts > 0]
        neuron_table = pd.read_csv(source_dir / "neuron_list.tsv", sep="\t")
        contacts_table = pd.read_csv(source_dir / "contacts.csv")
        metadata = {
            "case_id": case_id,
            "source_dir": str(source_dir),
            "shape_zyx": list(labels.shape),
            "spacing_xyz": [float(value) for value in intensity_image.header.get_zooms()],
            "affine": intensity_image.affine.tolist(),
            "intensity_dtype": str(intensity.dtype),
            "label_dtype": str(labels.dtype),
            "intensity_min": int(intensity.min()),
            "intensity_max": int(intensity.max()),
            "intensity_percentile_01": float(np.quantile(intensity_sample, 0.01)),
            "intensity_percentile_50": float(np.quantile(intensity_sample, 0.50)),
            "intensity_percentile_99": float(np.quantile(intensity_sample, 0.99)),
            "intensity_percentile_999": float(np.quantile(intensity_sample, 0.999)),
            "foreground_voxels": int(len(foreground_flat)),
            "foreground_fraction": float(len(foreground_flat) / labels.size),
            "instance_count": int(len(instance_counts)),
            "instance_voxels_min": int(instance_counts.min()),
            "instance_voxels_median": float(np.median(instance_counts)),
            "instance_voxels_max": int(instance_counts.max()),
            "neuron_table_rows": int(len(neuron_table)),
            "contact_pairs": int(len(contacts_table)),
            "contact_voxels": int(len(contact_centers)),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        prepared_cases.append(metadata)

        del intensity, labels

    case_ids = [case["case_id"] for case in prepared_cases]
    shuffled = list(np.random.default_rng(args.seed).permutation(case_ids))
    splits = {
        "train": shuffled[:8],
        "val": shuffled[8:9],
        "test": shuffled[9:],
    }
    manifest = {
        "format_version": 1,
        "coordinate_order": "zyx",
        "seed": args.seed,
        "cases": prepared_cases,
        "splits": splits,
    }
    (args.cache_dir / "dataset.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    pd.DataFrame(prepared_cases).to_csv(
        args.cache_dir / "dataset_summary.csv", index=False
    )
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()

