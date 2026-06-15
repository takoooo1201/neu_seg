from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class PreparedCase:
    case_id: str
    case_dir: Path
    metadata: dict[str, Any]

    @property
    def intensity_path(self) -> Path:
        return self.case_dir / "intensity.npy"

    @property
    def labels_path(self) -> Path:
        return self.case_dir / "labels.npy"

    @property
    def foreground_centers_path(self) -> Path:
        return self.case_dir / "foreground_centers.npy"

    @property
    def contact_centers_path(self) -> Path:
        return self.case_dir / "contact_centers.npy"


def load_manifest(cache_dir: str | Path) -> dict[str, Any]:
    path = Path(cache_dir) / "dataset.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found at {path}. Run scripts/prepare_data.py first."
        )
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_split_cases(cache_dir: str | Path, split: str) -> list[PreparedCase]:
    cache_dir = Path(cache_dir)
    manifest = load_manifest(cache_dir)
    try:
        case_ids = manifest["splits"][split]
    except KeyError as exc:
        raise KeyError(f"Unknown split {split!r}") from exc

    metadata_by_id = {case["case_id"]: case for case in manifest["cases"]}
    return [
        PreparedCase(
            case_id=case_id,
            case_dir=cache_dir / "cases" / case_id,
            metadata=metadata_by_id[case_id],
        )
        for case_id in case_ids
    ]


def normalize_intensity(image: np.ndarray, metadata: dict[str, Any]) -> np.ndarray:
    low = float(metadata["intensity_percentile_01"])
    high = float(metadata["intensity_percentile_999"])
    scale = max(high - low, 1.0)
    image = (image.astype(np.float32) - low) / scale
    return np.clip(image, 0.0, 1.0)


def choose_roi_start(
    shape: tuple[int, int, int],
    roi_size: tuple[int, int, int],
    center: np.ndarray,
) -> tuple[int, int, int]:
    starts = []
    for dim, size, coordinate in zip(shape, roi_size, center, strict=True):
        size = min(size, dim)
        starts.append(int(np.clip(int(coordinate) - size // 2, 0, dim - size)))
    return tuple(starts)


class RandomPatchDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        cases: list[PreparedCase],
        patch_size: tuple[int, int, int],
        samples_per_epoch: int,
        foreground_probability: float,
        contact_probability: float,
        seed: int,
        augment: bool,
    ) -> None:
        if foreground_probability + contact_probability > 1.0:
            raise ValueError("Sampling probabilities cannot sum to more than 1.")
        self.cases = cases
        self.patch_size = np.asarray(patch_size, dtype=np.int64)
        self.samples_per_epoch = samples_per_epoch
        self.foreground_probability = foreground_probability
        self.contact_probability = contact_probability
        self.seed = seed
        self.augment = augment
        self.epoch = 0
        self._arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _get_arrays(
        self, case: PreparedCase
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if case.case_id not in self._arrays:
            self._arrays[case.case_id] = (
                np.load(case.intensity_path, mmap_mode="r"),
                np.load(case.labels_path, mmap_mode="r"),
                np.load(case.foreground_centers_path, mmap_mode="r"),
                np.load(case.contact_centers_path, mmap_mode="r"),
            )
        return self._arrays[case.case_id]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
        case = self.cases[index % len(self.cases)]
        intensity, labels, foreground_centers, contact_centers = self._get_arrays(case)

        draw = rng.random()
        if draw < self.contact_probability and len(contact_centers):
            center = contact_centers[rng.integers(len(contact_centers))]
            sample_type = 2
        elif draw < self.contact_probability + self.foreground_probability:
            center = foreground_centers[rng.integers(len(foreground_centers))]
            sample_type = 1
        else:
            center = np.asarray(
                [rng.integers(dimension) for dimension in intensity.shape],
                dtype=np.int64,
            )
            sample_type = 0

        start = np.clip(
            center.astype(np.int64) - self.patch_size // 2,
            0,
            np.asarray(intensity.shape) - self.patch_size,
        )
        stop = start + self.patch_size
        slices = tuple(slice(int(a), int(b)) for a, b in zip(start, stop, strict=True))

        image_patch = normalize_intensity(np.asarray(intensity[slices]), case.metadata)
        label_patch = np.asarray(labels[slices], dtype=np.int64)

        if self.augment:
            image_patch, label_patch = self._augment(image_patch, label_patch, rng)

        image_patch = np.ascontiguousarray(image_patch[None], dtype=np.float32)
        label_patch = np.ascontiguousarray(label_patch, dtype=np.int64)
        return {
            "image": torch.from_numpy(image_patch),
            "labels": torch.from_numpy(label_patch),
            "sample_type": torch.tensor(sample_type, dtype=torch.int64),
        }

    @staticmethod
    def _augment(
        image: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        for axis in range(3):
            if rng.random() < 0.5:
                image = np.flip(image, axis=axis)
                labels = np.flip(labels, axis=axis)

        gamma = float(rng.uniform(0.8, 1.2))
        image = np.power(np.clip(image, 0.0, 1.0), gamma)
        image = image * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.03, 0.03))
        if rng.random() < 0.5:
            image = image + rng.normal(0.0, 0.015, size=image.shape)
        return np.clip(image, 0.0, 1.0), labels

