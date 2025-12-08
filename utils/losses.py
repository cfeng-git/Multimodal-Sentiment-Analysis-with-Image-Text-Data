import torch
import pandas as pd
import torch.nn.functional as F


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


def focal_loss(logits, targets, weight=None, gamma: float = 2.0):
    """Compute multi-class focal loss.

    Args:
        logits: Tensor of shape (batch, num_classes).
        targets: Long tensor of shape (batch,).
        weight: Optional class weights tensor of shape (num_classes,).
        gamma: Focusing parameter.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    target_logp = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    target_p = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    focal_factor = (1.0 - target_p).pow(gamma)

    loss = -focal_factor * target_logp
    if weight is not None:
        class_w = weight.gather(0, targets)
        loss = loss * class_w

    return loss.mean()
