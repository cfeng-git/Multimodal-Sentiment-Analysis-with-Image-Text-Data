import torch
import pandas as pd


def compute_frequency_class_weights(labels, label2id):
    """Return inverse-frequency class weights normalized to mean 1."""
    # Handle both Series and generic iterables.
    counts = labels.value_counts() if hasattr(labels, "value_counts") else pd.Series(labels).value_counts()

    weights = torch.zeros(len(label2id), dtype=torch.float)
    for label, idx in sorted(label2id.items(), key=lambda x: x[1]):
        freq = counts.get(label, 0)
        if freq <= 0:
            raise ValueError(f"No examples found for label '{label}' when computing class weights.")
        weights[idx] = 1.0 / float(freq)

    weights = weights / weights.mean()
    return weights
