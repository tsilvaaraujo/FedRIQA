"""Framework-agnostic train/eval loops for MCF-Net (pure PyTorch).

These functions know nothing about Flower or DDP, so they are shared by the
standalone trainer (``riqa.train``) and the federated adapters
(``riqa.federated``). ``train_one_epoch`` optionally adds a FedProx proximal
term, which is a no-op when ``proximal_mu == 0`` (i.e. plain FedAvg / centralised
training).
"""
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from .loss import mcf_loss


def _unpack(batch):
    img_a, img_b, img_c, labels = batch
    return img_a, img_b, img_c, labels


def _proximal_term(model, global_params: Sequence[torch.Tensor]) -> torch.Tensor:
    term = 0.0
    for local_p, global_p in zip(model.parameters(), global_params):
        term = term + (local_p - global_p).norm(2) ** 2
    return term


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    loss_w: Sequence[float],
    device,
    proximal_mu: float = 0.0,
    global_params: Optional[Sequence[torch.Tensor]] = None,
) -> float:
    """One local epoch. Returns the mean per-batch loss.

    When ``proximal_mu > 0`` a FedProx term ``(mu/2) * ||w - w_global||^2`` is
    added, pulling the local weights toward the round's global weights.
    """
    model.train()
    running = 0.0
    n_batches = 0
    for batch in loader:
        img_a, img_b, img_c, labels = _unpack(batch)
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(img_a, img_b, img_c)
        loss = mcf_loss(outputs, labels, loss_w, criterion)
        if proximal_mu > 0 and global_params is not None:
            loss = loss + (proximal_mu / 2.0) * _proximal_term(model, global_params)
        loss.backward()
        optimizer.step()

        running += loss.item()
        n_batches += 1

    return running / max(n_batches, 1)


@torch.no_grad()
def collect_predictions(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    """Run the fused head (``combine3``) over ``loader``.

    Returns ``(pred_probs, gt_argmax)`` as numpy arrays, ready for
    ``metric.compute_metric``.
    """
    model.eval()
    preds: List[torch.Tensor] = []
    gts: List[torch.Tensor] = []
    for batch in loader:
        img_a, img_b, img_c, labels = _unpack(batch)
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        _, _, _, _, fused = model(img_a, img_b, img_c)
        preds.append(fused.cpu())
        gts.append(labels.cpu())

    pred_np = torch.cat(preds, dim=0).numpy() if preds else np.zeros((0, 3))
    gt_onehot = torch.cat(gts, dim=0).numpy() if gts else np.zeros((0, 3))
    gt_argmax = np.argmax(gt_onehot, axis=1) if len(gt_onehot) else np.zeros((0,), dtype=int)
    return pred_np, gt_argmax


@torch.no_grad()
def evaluate(model, loader, criterion, loss_w, device) -> Tuple[float, np.ndarray, np.ndarray]:
    """Mean fused-head loss + (pred_probs, gt_argmax) over ``loader``."""
    model.eval()
    running = 0.0
    n_batches = 0
    preds: List[torch.Tensor] = []
    gts: List[torch.Tensor] = []
    for batch in loader:
        img_a, img_b, img_c, labels = _unpack(batch)
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        _, _, _, _, fused = model(img_a, img_b, img_c)
        running += criterion(fused, labels).item()
        n_batches += 1
        preds.append(fused.cpu())
        gts.append(labels.cpu())

    loss = running / max(n_batches, 1)
    pred_np = torch.cat(preds, dim=0).numpy() if preds else np.zeros((0, 3))
    gt_onehot = torch.cat(gts, dim=0).numpy() if gts else np.zeros((0, 3))
    gt_argmax = np.argmax(gt_onehot, axis=1) if len(gt_onehot) else np.zeros((0,), dtype=int)
    return loss, pred_np, gt_argmax
