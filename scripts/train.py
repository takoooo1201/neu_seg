#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

from neuron_seg.config import load_config, save_config
from neuron_seg.data import RandomPatchDataset, load_manifest, load_split_cases
from neuron_seg.losses import AffinityLoss
from neuron_seg.metrics import BinaryCounts, update_batch_counts
from neuron_seg.model import AffinityUNet3D


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loader(
    dataset: RandomPatchDataset,
    batch_size: int,
    num_workers: int,
    training: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
        drop_last=training,
    )


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: AffinityLoss,
    device: torch.device,
    amp: bool,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    grad_clip_norm: float,
    description: str,
    track_boundary: bool = False,
    boundary_dilation: int = 0,
    affinity_offsets=None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "foreground_bce_loss": 0.0,
        "foreground_dice_loss": 0.0,
        "affinity_bce_loss": 0.0,
        "affinity_dice_loss": 0.0,
        "boundary_bce_loss": 0.0,
        "boundary_dice_loss": 0.0,
    }
    foreground_counts = BinaryCounts()
    affinity_counts = BinaryCounts()
    boundary_counts = BinaryCounts() if track_boundary else None
    batches = 0

    context = torch.enable_grad if training else torch.no_grad
    with context():
        for batch in tqdm(loader, desc=description, leave=False):
            image = batch["image"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=amp and device.type == "cuda",
            ):
                logits = model(image)
                loss = criterion(logits, labels)

            if training:
                loss.total.backward()
                clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            update_batch_counts(
                logits.detach(),
                labels,
                foreground_counts,
                affinity_counts,
                boundary_counts,
                boundary_dilation=boundary_dilation,
                affinity_offsets=affinity_offsets,
            )
            totals["loss"] += float(loss.total.detach())
            totals["foreground_bce_loss"] += float(loss.foreground_bce.detach())
            totals["foreground_dice_loss"] += float(loss.foreground_dice.detach())
            totals["affinity_bce_loss"] += float(loss.affinity_bce.detach())
            totals["affinity_dice_loss"] += float(loss.affinity_dice.detach())
            totals["boundary_bce_loss"] += float(loss.boundary_bce.detach())
            totals["boundary_dice_loss"] += float(loss.boundary_dice.detach())
            batches += 1

    metrics = {key: value / max(batches, 1) for key, value in totals.items()}
    metrics.update(foreground_counts.as_metrics(prefix="foreground_"))
    metrics.update(affinity_counts.as_metrics(prefix="affinity_"))
    if boundary_counts is not None:
        metrics.update(boundary_counts.as_metrics(prefix="boundary_"))
    return metrics


def load_compatible_weights(
    model: torch.nn.Module, state: dict[str, torch.Tensor]
) -> tuple[int, list[str]]:
    """Load only parameters whose name and shape match the model.

    Lets a contact-boundary model (5 output channels) warm-start its shared
    backbone from an affinity-only checkpoint (4 channels); the mismatched
    output head is left randomly initialised.
    """
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in state.items()
        if key in model_state and value.shape == model_state[key].shape
    }
    skipped = sorted(set(model_state) - set(compatible))
    model.load_state_dict(compatible, strict=False)
    return len(compatible), skipped


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    config: dict,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "config": config,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.output_dir is not None:
        config["training"]["output_dir"] = str(args.output_dir)
    if args.resume is not None:
        config["training"]["resume"] = str(args.resume)
    if args.init_checkpoint is not None:
        config["training"]["init_checkpoint"] = str(args.init_checkpoint)
    if config["training"].get("resume") and config["training"].get("init_checkpoint"):
        raise ValueError("Use either resume or init_checkpoint, not both.")

    seed_everything(int(config["seed"]))
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, output_dir / "config.yaml")

    data_config = config["data"]
    manifest = load_manifest(data_config["cache_dir"])
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    patch_size = tuple(data_config["patch_size"])
    train_cases = load_split_cases(data_config["cache_dir"], "train")
    val_cases = load_split_cases(data_config["cache_dir"], "val")
    train_dataset = RandomPatchDataset(
        train_cases,
        patch_size=patch_size,
        samples_per_epoch=int(data_config["train_samples_per_epoch"]),
        foreground_probability=float(data_config["foreground_probability"]),
        contact_probability=float(data_config["contact_probability"]),
        seed=int(config["seed"]),
        augment=True,
    )
    val_dataset = RandomPatchDataset(
        val_cases,
        patch_size=patch_size,
        samples_per_epoch=int(data_config["val_samples_per_epoch"]),
        foreground_probability=float(data_config["foreground_probability"]),
        contact_probability=float(data_config["contact_probability"]),
        seed=int(config["seed"]) + 10_000,
        augment=False,
    )
    train_loader = make_loader(
        train_dataset,
        int(config["training"]["batch_size"]),
        int(data_config["num_workers"]),
        training=True,
    )
    val_loader = make_loader(
        val_dataset,
        int(config["training"]["batch_size"]),
        int(data_config["num_workers"]),
        training=False,
    )

    model = AffinityUNet3D(**config["model"]).to(device)
    track_boundary = bool(config["model"].get("predict_boundary", False))
    boundary_dilation = int(config["loss"].get("boundary_dilation", 0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    total_steps = int(config["training"]["epochs"]) * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_steps, 1)
    )
    affinity_offsets = config["model"].get(
        "affinity_offsets", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    )
    criterion = AffinityLoss(config["loss"], affinity_offsets=affinity_offsets)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(
        json.dumps(
            {
                "device": str(device),
                "train_cases": len(train_cases),
                "val_cases": len(val_cases),
                "train_samples_per_epoch": len(train_dataset),
                "val_samples_per_epoch": len(val_dataset),
                "patch_size": list(patch_size),
                "batch_size": int(config["training"]["batch_size"]),
                "model_parameters": parameter_count,
                "split_manifest_fingerprint": manifest.get(
                    "split_manifest_fingerprint"
                ),
            }
        )
    )

    start_epoch = 0
    best_val_loss = float("inf")
    resume = config["training"].get("resume")
    init_checkpoint = config["training"].get("init_checkpoint")
    if init_checkpoint:
        checkpoint = torch.load(
            init_checkpoint, map_location=device, weights_only=False
        )
        loaded, skipped = load_compatible_weights(model, checkpoint["model"])
        print(
            json.dumps(
                {
                    "init_checkpoint": str(init_checkpoint),
                    "loaded_tensors": loaded,
                    "skipped_tensors": skipped,
                }
            )
        )
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint["best_val_loss"])

    history_path = output_dir / "history.csv"
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()
    for epoch in range(start_epoch, int(config["training"]["epochs"])):
        train_dataset.set_epoch(epoch)
        val_dataset.set_epoch(0)
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            bool(config["training"]["amp"]),
            optimizer,
            scheduler,
            float(config["training"]["grad_clip_norm"]),
            f"Train {epoch + 1}",
            track_boundary=track_boundary,
            boundary_dilation=boundary_dilation,
            affinity_offsets=affinity_offsets,
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            bool(config["training"]["amp"]),
            None,
            None,
            float(config["training"]["grad_clip_norm"]),
            f"Val {epoch + 1}",
            track_boundary=track_boundary,
            boundary_dilation=boundary_dilation,
            affinity_offsets=affinity_offsets,
        )
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        write_header = not history_path.exists()
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_checkpoint(
                output_dir / "best.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                config,
            )
        save_checkpoint(
            output_dir / "latest.pt",
            model,
            optimizer,
            scheduler,
            epoch,
            best_val_loss,
            config,
        )
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_metrics["loss"],
                    "val_loss": val_metrics["loss"],
                    "val_foreground_f1": val_metrics["foreground_f1"],
                    "val_affinity_f1": val_metrics["affinity_f1"],
                }
            )
        )

    print(f"Training complete. Best checkpoint: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
