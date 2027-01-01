"""MCF-Net loss: weighted sum of BCE over the five heads.

Faithful to ``EyeQ/MCF_Net/utils/trainer.py``:
``loss = Σ_i loss_w[i] * BCE(out_i, label)`` over
(out_A, out_B, out_C, out_fusion, combine3), default weights
``[0.1, 0.1, 0.1, 0.1, 0.6]`` (most of the weight on the final fused head).
"""
from typing import Dict, Mapping, Sequence

import numpy as np
import torch


class ImageWeightedBCE(torch.nn.Module):
    """BCE where each image counts by the weight of its true class.

    ``BCELoss(weight=...)`` scales output columns instead: a class's positives and
    negatives grow together, which leaves the probability the head learns unchanged.
    """

    def __init__(self, class_weights: torch.Tensor):
        super().__init__()
        self.register_buffer("class_weights", class_weights)

    def forward(self, probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        per_image = torch.nn.functional.binary_cross_entropy(probs, labels, reduction="none").mean(dim=1)
        return (per_image * (labels @ self.class_weights)).mean()


def quality_criterion(one_hot_labels, class_weighted: bool, device) -> torch.nn.Module:
    """The quality BCE, optionally giving every class the same total weight.

    The weights average 1 over ``one_hot_labels``, so the loss keeps its scale and the
    learning rate its meaning.
    """
    if not class_weighted:
        return torch.nn.BCELoss(reduction="mean")
    counts = np.asarray(one_hot_labels, dtype="float32").reshape(len(one_hot_labels), -1).sum(axis=0)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return ImageWeightedBCE(torch.tensor(weights, dtype=torch.float32, device=device))


def mcf_loss(outputs: Sequence[torch.Tensor], labels: torch.Tensor, loss_w: Sequence[float], criterion) -> torch.Tensor:
    """Weighted multi-head loss. ``outputs`` is the 5-tuple from ``dense121_mcs``."""
    if len(outputs) != len(loss_w):
        raise ValueError(f"expected {len(loss_w)} heads, got {len(outputs)}")
    total = 0.0
    for weight, head in zip(loss_w, outputs):
        total = total + weight * criterion(head, labels)
    return total


def masked_attribute_loss(
    attr_outputs: Mapping[str, torch.Tensor],
    targets: Mapping[str, torch.Tensor],
    present: Sequence[str],
    criterion=None,
) -> torch.Tensor:
    """Mean BCE over only the attributes in ``present`` (the client's annotated set).

    ``attr_outputs`` maps name -> ``(B, 1)`` prob, ``targets`` name -> ``(B,)`` binary.
    Returns a differentiable 0-d tensor, exactly 0 when no listed attribute is available.
    """
    if criterion is None:
        criterion = torch.nn.BCELoss(reduction="mean")
    usable = [a for a in present if a in attr_outputs and a in targets]
    if not usable:
        any_out = next(iter(attr_outputs.values()), None)
        return any_out.sum() * 0.0 if any_out is not None else torch.zeros(())
    total = 0.0
    for name in usable:
        pred = attr_outputs[name].view(-1)
        tgt = targets[name].view(-1).to(pred.dtype)
        total = total + criterion(pred, tgt)
    return total / len(usable)


def good_over_reject(head: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """P(Good) relative to P(Reject) from a ``(B, 3)`` quality head, ignoring Usable."""
    good, reject = head[:, 0], head[:, 2]
    return (good + eps) / (good + reject + 2 * eps)


def overall_quality_loss(outputs: Sequence[torch.Tensor], overall: torch.Tensor,
                         loss_w: Sequence[float]) -> torch.Tensor:
    """Supervise the general heads with a binary adequate/inadequate verdict.

    Datasets draw that line at different points inside EyeQ's Usable class (DeepDRiD
    calls half its images inadequate), so the verdict cannot be mapped to a class. It
    does order Good against Reject, which is all this loss asks for: Usable gets no
    target. Unrated images (NaN) are skipped.
    """
    rated = torch.isfinite(overall)
    if not rated.any():
        return torch.zeros((), device=overall.device)
    target = overall[rated]
    total = 0.0
    for weight, head in zip(loss_w, outputs):
        total = total + weight * torch.nn.functional.binary_cross_entropy(
            good_over_reject(head[rated]), target)
    return total


def multitask_loss(
    outputs: Sequence,
    labels: torch.Tensor,
    attr_targets: Mapping[str, torch.Tensor],
    present: Sequence[str],
    loss_w: Sequence[float],
    criterion,
    attr_weight: float = 1.0,
    attr_criterion=None,
):
    """General MCF loss + ``attr_weight`` * masked attribute loss.

    ``outputs`` is the 6-tuple from ``dense121_mcs_attr`` (last element is the
    attribute dict). Returns ``(total, general_loss, attr_loss)``.
    """
    *general, attr_outputs = outputs
    general_loss = mcf_loss(general, labels, loss_w, criterion)
    attr_loss = masked_attribute_loss(attr_outputs, attr_targets, present, attr_criterion)
    return general_loss + attr_weight * attr_loss, general_loss, attr_loss
