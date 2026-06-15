from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap


def _label_cmap(number_of_colors: int = 256) -> ListedColormap:
    rng = np.random.default_rng(42)
    colors = rng.uniform(0.15, 1.0, size=(number_of_colors, 3))
    colors[0] = 0
    return ListedColormap(colors)


def save_prediction_figure(
    image: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    output_path: str | Path,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    foreground_per_slice = (truth > 0).sum(axis=(1, 2))
    z = int(np.argmax(foreground_per_slice))

    truth_rgb = _label_cmap()(truth[z] % 256)
    prediction_rgb = _label_cmap()(prediction[z] % 256)
    error = np.zeros((*truth[z].shape, 3), dtype=np.float32)
    error[(truth[z] > 0) & (prediction[z] == 0)] = (1.0, 0.15, 0.1)
    error[(truth[z] == 0) & (prediction[z] > 0)] = (0.1, 0.4, 1.0)
    error[(truth[z] > 0) & (prediction[z] > 0)] = (0.2, 0.85, 0.25)

    figure, axes = plt.subplots(2, 4, figsize=(18, 9), constrained_layout=True)
    panels = (
        (image[z], "Intensity, selected z", "gray"),
        (truth_rgb, "Ground truth instances", None),
        (prediction_rgb, "Predicted instances", None),
        (error, "Voxel overlay: FN red, FP blue", None),
        (image.max(axis=0), "Intensity MIP", "gray"),
        (_label_cmap()(truth.max(axis=0) % 256), "Ground truth MIP", None),
        (_label_cmap()(prediction.max(axis=0) % 256), "Prediction MIP", None),
        (
            np.abs((truth > 0).astype(np.float32) - (prediction > 0)).max(axis=0),
            "Semantic error MIP",
            "magma",
        ),
    )
    for axis, (panel, title, cmap) in zip(axes.ravel(), panels, strict=True):
        axis.imshow(panel, cmap=cmap)
        axis.set_title(title)
        axis.axis("off")
    figure.savefig(output_path, dpi=160)
    plt.close(figure)

