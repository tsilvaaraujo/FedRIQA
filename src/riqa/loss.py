"""MCF-Net loss: weighted sum of BCE over the five heads.

Faithful to ``EyeQ/MCF_Net/utils/trainer.py``:
``loss = Σ_i loss_w[i] * BCE(out_i, label)`` over
(out_A, out_B, out_C, out_fusion, combine3), default weights
``[0.1, 0.1, 0.1, 0.1, 0.6]`` (most of the weight on the final fused head).
"""
from typing import Sequence

import torch


def mcf_loss(outputs: Sequence[torch.Tensor], labels: torch.Tensor, loss_w: Sequence[float], criterion) -> torch.Tensor:
    """Weighted multi-head loss. ``outputs`` is the 5-tuple from ``dense121_mcs``."""
    if len(outputs) != len(loss_w):
        raise ValueError(f"expected {len(loss_w)} heads, got {len(outputs)}")
    total = 0.0
    for weight, head in zip(loss_w, outputs):
        total = total + weight * criterion(head, labels)
    return total
