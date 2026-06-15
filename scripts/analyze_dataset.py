#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path("cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/dataset"))
    args = parser.parse_args()

    summary = pd.read_csv(args.cache_dir / "dataset_summary.csv")
    manifest = json.loads((args.cache_dir / "dataset.json").read_text(encoding="utf-8"))
    split_by_case = {
        case_id: split
        for split, case_ids in manifest["splits"].items()
        for case_id in case_ids
    }
    summary["split"] = summary["case_id"].map(split_by_case)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "dataset_summary.csv", index=False)

    figure, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].bar(summary["case_id"], summary["instance_count"])
    axes[0, 0].set_title("Instances per synthesized brain")
    axes[0, 0].set_ylabel("instances")
    axes[0, 1].bar(summary["case_id"], 100 * summary["foreground_fraction"])
    axes[0, 1].set_title("Foreground occupancy")
    axes[0, 1].set_ylabel("percent of voxels")
    axes[1, 0].bar(summary["case_id"], summary["contact_pairs"])
    axes[1, 0].set_title("Neuron pairs with recorded contact")
    axes[1, 1].boxplot(
        [
            summary["instance_voxels_min"],
            summary["instance_voxels_median"],
            summary["instance_voxels_max"],
        ],
        tick_labels=["minimum", "median", "maximum"],
    )
    axes[1, 1].set_title("Per-brain instance size statistics")
    axes[1, 1].set_ylabel("voxels")
    for axis in axes.ravel()[:3]:
        axis.tick_params(axis="x", rotation=75, labelsize=7)
    figure.savefig(args.output_dir / "dataset_overview.png", dpi=160)
    plt.close(figure)

    numeric = {
        "brain_count": int(len(summary)),
        "total_instances": int(summary["instance_count"].sum()),
        "instances_min": int(summary["instance_count"].min()),
        "instances_max": int(summary["instance_count"].max()),
        "foreground_fraction_mean": float(summary["foreground_fraction"].mean()),
        "contact_pairs_total": int(summary["contact_pairs"].sum()),
        "splits": manifest["splits"],
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(numeric, indent=2), encoding="utf-8"
    )
    print(json.dumps(numeric, indent=2))


if __name__ == "__main__":
    main()

