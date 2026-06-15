#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm


SPLIT_NAMES = ("train", "val", "test")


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


def load_case_provenance(source_dir: Path) -> tuple[dict, pd.DataFrame]:
    metadata_path = source_dir / "run_metadata.json"
    neuron_table_path = source_dir / "neuron_list.tsv"
    if not metadata_path.exists() or not neuron_table_path.exists():
        raise ValueError(
            f"{source_dir} is missing run_metadata.json or neuron_list.tsv; "
            "legacy unsplit outputs are not holdout-safe"
        )

    run_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    neuron_table = pd.read_csv(neuron_table_path, sep="\t")
    required_columns = {"neuron_identity", "dataset_split"}
    missing_columns = required_columns - set(neuron_table.columns)
    if missing_columns:
        raise ValueError(
            f"{neuron_table_path} is missing columns {sorted(missing_columns)}"
        )

    dataset_split = run_metadata.get("dataset_split")
    if dataset_split not in SPLIT_NAMES:
        raise ValueError(
            f"{metadata_path} has invalid dataset_split {dataset_split!r}"
        )
    row_splits = set(neuron_table["dataset_split"].dropna().astype(str))
    if row_splits != {dataset_split}:
        raise ValueError(
            f"{source_dir} has inconsistent split metadata: "
            f"run={dataset_split!r}, rows={sorted(row_splits)}"
        )

    identities = neuron_table["neuron_identity"].astype(str)
    if identities.duplicated().any():
        duplicate = identities[identities.duplicated()].iloc[0]
        raise ValueError(
            f"{source_dir} contains duplicate source identity {duplicate!r}"
        )
    if run_metadata.get("unique_source_identities") != len(identities):
        raise ValueError(
            f"{source_dir} unique_source_identities does not match neuron_list.tsv"
        )
    if not run_metadata.get("split_manifest_fingerprint"):
        raise ValueError(f"{metadata_path} is missing split_manifest_fingerprint")
    return run_metadata, neuron_table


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
    if not case_dirs:
        raise ValueError(f"No synthesized brains found under {args.input_dir}")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    prepared_cases = []
    for source_dir in tqdm(case_dirs, desc="Preparing brains"):
        case_id = source_dir.name
        run_metadata, neuron_table = load_case_provenance(source_dir)
        target_dir = args.cache_dir / "cases" / case_id
        target_dir.mkdir(parents=True, exist_ok=True)
        metadata_path = target_dir / "metadata.json"
        if metadata_path.exists() and not args.overwrite:
            cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            for key in (
                "dataset_split",
                "split_manifest_fingerprint",
                "neuron_identities",
            ):
                if key not in cached_metadata:
                    raise ValueError(
                        f"{metadata_path} predates leakage-safe metadata; "
                        "rerun with --overwrite"
                    )
            prepared_cases.append(cached_metadata)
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
        contacts_table = pd.read_csv(source_dir / "contacts.csv")
        metadata = {
            "case_id": case_id,
            "source_dir": str(source_dir),
            "dataset_split": run_metadata["dataset_split"],
            "split_manifest_fingerprint": run_metadata[
                "split_manifest_fingerprint"
            ],
            "split_manifest_source_fingerprint": run_metadata[
                "split_manifest_source_fingerprint"
            ],
            "neuron_identities": sorted(
                neuron_table["neuron_identity"].astype(str).tolist()
            ),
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

    manifest_fingerprints = {
        case["split_manifest_fingerprint"] for case in prepared_cases
    }
    if len(manifest_fingerprints) != 1:
        raise ValueError(
            "Prepared brains reference different split manifests: "
            f"{sorted(manifest_fingerprints)}"
        )

    splits = {
        split_name: [
            case["case_id"]
            for case in prepared_cases
            if case["dataset_split"] == split_name
        ]
        for split_name in SPLIT_NAMES
    }
    empty_splits = [name for name, case_ids in splits.items() if not case_ids]
    if empty_splits:
        raise ValueError(f"Dataset has no cases for splits: {empty_splits}")

    identities_by_split = {
        split_name: {
            identity
            for case in prepared_cases
            if case["dataset_split"] == split_name
            for identity in case["neuron_identities"]
        }
        for split_name in SPLIT_NAMES
    }
    for first_index, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[first_index + 1:]:
            overlap = identities_by_split[first] & identities_by_split[second]
            if overlap:
                raise ValueError(
                    f"Source-neuron leakage between {first} and {second}: "
                    f"{len(overlap)} identities; first={sorted(overlap)[0]}"
                )

    manifest = {
        "format_version": 2,
        "coordinate_order": "zyx",
        "seed": args.seed,
        "split_source": "SynthesizeBrain identity manifest",
        "split_manifest_fingerprint": next(iter(manifest_fingerprints)),
        "cases": prepared_cases,
        "splits": splits,
    }
    (args.cache_dir / "dataset.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    summary_rows = [
        {key: value for key, value in case.items() if key != "neuron_identities"}
        for case in prepared_cases
    ]
    pd.DataFrame(summary_rows).to_csv(
        args.cache_dir / "dataset_summary.csv", index=False
    )
    print(json.dumps(splits, indent=2))


if __name__ == "__main__":
    main()
