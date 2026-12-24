"""Framework-agnostic train/eval loops for MCF-Net (pure PyTorch).

These functions know nothing about Flower or DDP, so they are shared by the
standalone trainer (``riqa.train``) and the federated adapters
(``riqa.federated``). ``train_one_epoch`` optionally adds a FedProx proximal
term, which is a no-op when ``proximal_mu == 0`` (i.e. plain FedAvg / centralised
training).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import f1_score

from . import taxonomy as tax
from .loss import masked_attribute_loss, mcf_loss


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
        # outputs[:5] are the general heads for both dense121_mcs (5-tuple) and
        # dense121_mcs_attr (6-tuple, attribute dict last), so this trains the
        # general head of either model.
        loss = mcf_loss(outputs[: len(loss_w)], labels, loss_w, criterion)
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
        fused = model(img_a, img_b, img_c)[4]  # combine3 for both model variants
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
        fused = model(img_a, img_b, img_c)[4]  # combine3 for both model variants
        running += criterion(fused, labels).item()
        n_batches += 1
        preds.append(fused.cpu())
        gts.append(labels.cpu())

    loss = running / max(n_batches, 1)
    pred_np = torch.cat(preds, dim=0).numpy() if preds else np.zeros((0, 3))
    gt_onehot = torch.cat(gts, dim=0).numpy() if gts else np.zeros((0, 3))
    gt_argmax = np.argmax(gt_onehot, axis=1) if len(gt_onehot) else np.zeros((0,), dtype=int)
    return loss, pred_np, gt_argmax


# --------------------------------------------------------------------------- #
# attribute heads (dense121_mcs_attr on AttributeDataset dict batches)
# --------------------------------------------------------------------------- #
def _attr_views(batch, device):
    return (
        batch["rgb"].to(device, non_blocking=True),
        batch["hsv"].to(device, non_blocking=True),
        batch["lab"].to(device, non_blocking=True),
    )


def _attr_targets(batch, present: Sequence[str], device):
    """Column-sliced targets {name: (B,)} from the canonical ``attr`` tensor."""
    attr = batch["attr"].to(device, non_blocking=True)
    return {name: attr[:, tax.attribute_index(name)] for name in present}


def train_one_epoch_attr(
    model,
    loader,
    optimizer,
    device,
    present: Sequence[str],
    proximal_mu: float = 0.0,
    global_params: Optional[Sequence[torch.Tensor]] = None,
    attr_criterion=None,
) -> float:
    """One local epoch over the attribute heads only (masked to ``present``).

    For an attribute-only client the general head gets no signal; its weights are
    reconciled on the server by masked aggregation. The optional FedProx term is
    the same as :func:`train_one_epoch`.
    """
    model.train()
    running = 0.0
    n_batches = 0
    for batch in loader:
        img_a, img_b, img_c = _attr_views(batch, device)
        targets = _attr_targets(batch, present, device)

        optimizer.zero_grad()
        attr_out = model(img_a, img_b, img_c)[-1]
        loss = masked_attribute_loss(attr_out, targets, present, attr_criterion)
        if proximal_mu > 0 and global_params is not None:
            loss = loss + (proximal_mu / 2.0) * _proximal_term(model, global_params)
        loss.backward()
        optimizer.step()

        running += loss.item()
        n_batches += 1

    return running / max(n_batches, 1)


@torch.no_grad()
def evaluate_attr(model, loader, device, present: Sequence[str]) -> Dict[str, float]:
    """Per-attribute accuracy and F1 (threshold 0.5), plus macro-F1 over ``present``."""
    model.eval()
    probs = {a: [] for a in present}
    gts = {a: [] for a in present}
    for batch in loader:
        img_a, img_b, img_c = _attr_views(batch, device)
        attr_out = model(img_a, img_b, img_c)[-1]
        attr = batch["attr"]
        for a in present:
            probs[a].append(attr_out[a].view(-1).cpu())
            gts[a].append(attr[:, tax.attribute_index(a)].cpu())

    out: Dict[str, float] = {}
    f1s = []
    for a in present:
        if not probs[a]:
            continue
        pred = (torch.cat(probs[a]).numpy() >= 0.5).astype(int)
        true = torch.cat(gts[a]).numpy().astype(int)
        out[f"attr/{a}/acc"] = float((pred == true).mean())
        out[f"attr/{a}/f1"] = float(f1_score(true, pred, zero_division=0))
        f1s.append(out[f"attr/{a}/f1"])
    if f1s:
        out["attr/macro_f1"] = float(np.mean(f1s))
    return out
