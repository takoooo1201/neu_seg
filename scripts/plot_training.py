#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    history = pd.read_csv(args.history)
    epoch = history["epoch"] + 1
    has_boundary = "train_boundary_f1" in history.columns
    panel_count = 4 if has_boundary else 3
    figure, axes = plt.subplots(
        1, panel_count, figsize=(5 * panel_count, 4.5), constrained_layout=True
    )
    axes[0].plot(epoch, history["train_loss"], label="train")
    axes[0].plot(epoch, history["val_loss"], label="validation")
    axes[0].set_title("Total loss")
    axes[0].legend()
    axes[1].plot(epoch, history["train_foreground_f1"], label="train")
    axes[1].plot(epoch, history["val_foreground_f1"], label="validation")
    axes[1].set_title("Foreground F1")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[2].plot(epoch, history["train_affinity_f1"], label="train")
    axes[2].plot(epoch, history["val_affinity_f1"], label="validation")
    axes[2].set_title("Affinity F1")
    axes[2].set_ylim(0, 1)
    axes[2].legend()
    if has_boundary:
        axes[3].plot(epoch, history["train_boundary_f1"], label="train")
        axes[3].plot(epoch, history["val_boundary_f1"], label="validation")
        axes[3].set_title("Contact-boundary F1")
        axes[3].set_ylim(0, 1)
        axes[3].legend()
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
