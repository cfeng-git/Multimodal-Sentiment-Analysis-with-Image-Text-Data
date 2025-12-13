from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt


def plot_history(
    history: Dict[str, Sequence[float]],
    num_epochs: int,
    save_dir: Path,
    model_key: str,
) -> None:
    """Plot loss/accuracy/precision/recall/F1 curves for train and validation."""
    epochs_range = range(1, num_epochs + 1)
    metric_info = [
        ("loss", "Loss"),
        ("acc", "Accuracy"),
        ("precision", "Precision (macro)"),
        ("recall", "Recall (macro)"),
        ("f1", "F1 (macro)"),
    ]

    for key, title in metric_info:
        plt.figure(figsize=(5, 4))
        plt.plot(epochs_range, history[f"train_{key}"], label="train")
        plt.plot(epochs_range, history[f"val_{key}"], label="val")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.legend()
        plot_path = save_dir / f"{model_key}_{key}.png"
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()
        print(f"Saved {title.lower()} curve to {plot_path}")


def plot_per_class_metrics(
    history: Dict[str, Dict[str, List[List[float]]]],
    num_epochs: int,
    labels: Sequence[str],
    save_dir: Path,
    model_key: str,
) -> None:
    """Plot per-class validation metrics over epochs."""
    epochs_range = range(1, num_epochs + 1)
    metric_keys = [
        ("acc", "Per-Class Accuracy"),
        ("precision", "Per-Class Precision"),
        ("recall", "Per-Class Recall"),
        ("f1", "Per-Class F1"),
    ]

    for key, title in metric_keys:
        plt.figure(figsize=(6, 4))
        per_class_history = history["val_per_class"][key]
        for cls_idx, label in enumerate(labels):
            values = [epoch_vals[cls_idx] for epoch_vals in per_class_history]
            plt.plot(epochs_range, values, label=str(label))
        plt.title(title)
        plt.xlabel("Epoch")
        plt.legend()
        plot_path = save_dir / f"{model_key}_{key}_per_class.png"
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()
        print(f"Saved {title.lower()} to {plot_path}")
