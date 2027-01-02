"""Framework-agnostic train/eval loops for MCF-Net.

Shared by the standalone trainer (``riqa.train``) and the federated adapters
(``riqa.federated``); they know nothing about Flower or DDP. ``train_one_epoch``
adds a FedProx proximal term when ``proximal_mu > 0`` (a no-op otherwise).
"""
import contextlib
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from . import taxonomy as tax
from .config import LABEL_IDX
from .loss import good_over_reject, masked_attribute_loss, mcf_loss, severity_attribute_loss

_AMP = {"enabled": False, "dtype": torch.bfloat16}


def set_amp(enabled: bool, dtype=torch.bfloat16) -> None:
    """Toggle bf16 autocast over the forward passes; call once per process.

    Autocast only covers the forward (the three DenseNet branches); the loss and
    any numpy conversion run in fp32, so BCELoss stays valid. Off CUDA this is a
    no-op, which keeps CPU tests in full precision.
    """
    _AMP["enabled"] = bool(enabled)
    _AMP["dtype"] = dtype


def _autocast(device):
    if _AMP["enabled"] and getattr(device, "type", str(device)) == "cuda":
        return torch.autocast(device_type="cuda", dtype=_AMP["dtype"])
    return contextlib.nullcontext()


def _add_proximal_grad(model, global_params: Sequence[torch.Tensor], proximal_mu: float) -> None:
    """Add the FedProx gradient ``mu * (p - p_global)`` to already-trained parameters.

    Only parameters that already carry a gradient from the task loss are touched, so
    a client's untrained heads stay gradient-free and masked aggregation still
    excludes them. Adding the term to the loss instead would give every parameter a
    gradient and break the mask.
    """
    for local_p, global_p in zip(model.parameters(), global_params):
        if local_p.grad is not None:
            local_p.grad.add_(proximal_mu * (local_p.detach() - global_p.to(local_p.grad.device)))


def _clip_grads(model, max_grad_norm: float) -> None:
    """Clip the gradient norm in place; a non-positive ``max_grad_norm`` is a no-op."""
    if max_grad_norm and max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    loss_w: Sequence[float],
    device,
    proximal_mu: float = 0.0,
    global_params: Optional[Sequence[torch.Tensor]] = None,
    max_grad_norm: float = 0.0,
) -> float:
    """One local epoch; returns the mean per-batch loss.

    ``outputs[:len(loss_w)]`` are the general heads of both dense121_mcs (5-tuple)
    and dense121_mcs_attr (6-tuple), so either model trains its general path here.
    """
    model.train()
    running = 0.0
    n_batches = 0
    for img_a, img_b, img_c, labels in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with _autocast(device):
            outputs = model(img_a, img_b, img_c)
        loss = mcf_loss([o.float() for o in outputs[: len(loss_w)]], labels, loss_w, criterion)
        loss.backward()
        if proximal_mu > 0 and global_params is not None:
            _add_proximal_grad(model, global_params, proximal_mu)
        _clip_grads(model, max_grad_norm)
        optimizer.step()

        running += loss.item()
        n_batches += 1

    return running / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, criterion, loss_w, device) -> Tuple[float, np.ndarray, np.ndarray]:
    """Mean fused-head loss and (pred_probs, gt_argmax) over ``loader``."""
    model.eval()
    running = 0.0
    n_batches = 0
    preds: List[torch.Tensor] = []
    gts: List[torch.Tensor] = []
    for img_a, img_b, img_c, labels in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device):
            fused = model(img_a, img_b, img_c)[4]
        fused = fused.float()
        running += criterion(fused, labels).item()
        n_batches += 1
        preds.append(fused.cpu())
        gts.append(labels.cpu())

    loss = running / max(n_batches, 1)
    pred_np = torch.cat(preds, dim=0).numpy() if preds else np.zeros((0, 3))
    gt_onehot = torch.cat(gts, dim=0).numpy() if gts else np.zeros((0, 3))
    gt_argmax = np.argmax(gt_onehot, axis=1) if len(gt_onehot) else np.zeros((0,), dtype=int)
    return loss, pred_np, gt_argmax


def _attr_views(batch, device):
    return (
        batch["rgb"].to(device, non_blocking=True),
        batch["hsv"].to(device, non_blocking=True),
        batch["lab"].to(device, non_blocking=True),
    )


def _attr_targets(batch, present: Sequence[str], device, key: str = "attr"):
    attr = batch[key].to(device, non_blocking=True)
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
    max_grad_norm: float = 0.0,
    freeze_bn: bool = False,
    severity: bool = False,
    graded: bool = False,
) -> float:
    """One local epoch over the attribute heads in ``present`` (masked loss).

    An attribute-only client gives the general head no signal; the server
    reconciles those weights by masked aggregation. ``freeze_bn`` normalises
    with the incoming BN statistics and leaves them untouched. ``severity`` trains the
    severity model's heads, with severe targets when the dataset is ``graded``.
    """
    model.train(not freeze_bn)
    running = 0.0
    n_batches = 0
    for batch in loader:
        img_a, img_b, img_c = _attr_views(batch, device)
        targets = _attr_targets(batch, present, device)

        optimizer.zero_grad()
        with _autocast(device):
            *_, attr_out = model(img_a, img_b, img_c)
        attr_out = {name: value.float() for name, value in attr_out.items()}
        if severity:
            mild = _attr_targets(batch, present, device, key="attr_mild")
            loss = severity_attribute_loss(attr_out, mild, targets, graded)
        else:
            loss = masked_attribute_loss(attr_out, targets, present, attr_criterion)
        loss.backward()
        if proximal_mu > 0 and global_params is not None:
            _add_proximal_grad(model, global_params, proximal_mu)
        _clip_grads(model, max_grad_norm)
        optimizer.step()

        running += loss.item()
        n_batches += 1

    return running / max(n_batches, 1)


@torch.no_grad()
def evaluate_attr(model, loader, device, present: Sequence[str], graded: bool = False) -> Dict[str, float]:
    """Per-attribute AUROC, balanced accuracy, accuracy and F1, plus their macros.

    AUROC is threshold-free (the head's probability) and is reported only where the
    test set holds both classes for that attribute; the macros average over the
    attributes that have each metric. ``overall/auroc`` scores the general head's
    Good-over-Reject odds against the dataset's own overall verdict.

    With ``graded`` (the severity model on a graded dataset) those metrics score the
    severe problems, which is what the plain heads learn there, and
    ``attr/{attribute}/mild_auroc`` scores problems of any severity.
    """
    model.eval()
    probs = {a: [] for a in present}
    gts = {a: [] for a in present}
    mild_probs = {a: [] for a in present}
    mild_gts = {a: [] for a in present}
    odds, verdicts = [], []
    for batch in loader:
        img_a, img_b, img_c = _attr_views(batch, device)
        with _autocast(device):
            *general, attr_out = model(img_a, img_b, img_c)
        odds.append(good_over_reject(general[4].float()).cpu())
        verdicts.append(batch["overall"])
        attr = batch["attr"]
        for a in present:
            prob = attr_out[a].view(-1).float().cpu()
            if graded:
                mild_probs[a].append(prob)
                mild_gts[a].append(batch["attr_mild"][:, tax.attribute_index(a)])
                prob = prob * attr_out[tax.severe_head(a)].view(-1).float().cpu()
            probs[a].append(prob)
            gts[a].append(attr[:, tax.attribute_index(a)].cpu())

    out: Dict[str, float] = {}
    f1s, aurocs, baccs = [], [], []
    for a in present:
        if not probs[a]:
            continue
        score = torch.cat(probs[a]).numpy()
        true = torch.cat(gts[a]).numpy().astype(int)
        pred = (score >= 0.5).astype(int)
        out[f"attr/{a}/acc"] = float((pred == true).mean())
        out[f"attr/{a}/f1"] = float(f1_score(true, pred, zero_division=0))
        out[f"attr/{a}/balanced_acc"] = float(balanced_accuracy_score(true, pred))
        f1s.append(out[f"attr/{a}/f1"])
        baccs.append(out[f"attr/{a}/balanced_acc"])
        if len(np.unique(true)) == 2 and np.isfinite(score).all():
            out[f"attr/{a}/auroc"] = float(roc_auc_score(true, score))
            aurocs.append(out[f"attr/{a}/auroc"])
        if graded:
            score, true = torch.cat(mild_probs[a]).numpy(), torch.cat(mild_gts[a]).numpy()
            if len(np.unique(true)) == 2 and np.isfinite(score).all():
                out[f"attr/{a}/mild_auroc"] = float(roc_auc_score(true, score))
    if odds:
        score, true = torch.cat(odds).numpy(), torch.cat(verdicts).numpy()
        rated = np.isfinite(true)
        if len(np.unique(true[rated])) == 2 and np.isfinite(score[rated]).all():
            out["overall/auroc"] = float(roc_auc_score(true[rated], score[rated]))
    if f1s:
        out["attr/macro_f1"] = float(np.mean(f1s))
    if baccs:
        out["attr/macro_balanced_acc"] = float(np.mean(baccs))
    if aurocs:
        out["attr/macro_auroc"] = float(np.mean(aurocs))
    return out


@torch.no_grad()
def evaluate_fidelity(model, loader, device, attributes: Sequence[str], reject_index: int = 2,
                      good_index: int = 0, threshold: float = 0.5) -> Dict[str, float]:
    """Consistency between the general head's decision and the attribute heads.

    ``attributes`` are the heads some client actually trained. A head nobody annotates
    keeps its random init and fires arbitrarily, so it must not count as a reason; with
    no trained head there is no explanation to measure and the result is empty.

    ``reject_coverage``: of the images the general head rejects, the fraction where at
    least one attribute head flags a problem, so a reject comes with a reason.
    ``good_silence``: of the images it calls Good, the fraction with no attribute flagged.
    ``reject_auroc``: how well the highest attribute probability separates the images it
    rejects from those it calls Good, free of the threshold.
    ``fire_rate/{attribute}/{class}``: how often each head flags the images of each
    predicted class, which exposes a head that always or never fires. The severity
    model's ``other`` cause gets a rate too, but names no reason, so nothing else counts it.
    """
    attributes = list(attributes)
    if not attributes:
        return {}
    model.eval()
    decisions, scores = [], []
    for img_a, img_b, img_c, _ in loader:
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        with _autocast(device):
            outputs = model(img_a, img_b, img_c)
        decisions.append(outputs[4].argmax(dim=1).cpu())
        heads = attributes + [tax.OTHER] * (tax.OTHER in outputs[-1])
        scores.append(torch.stack([outputs[-1][a].view(-1).float().cpu() for a in heads], dim=1))
    if not decisions:
        return {}
    decision = torch.cat(decisions).numpy()
    score = torch.cat(scores).numpy()
    fired = score >= threshold
    score = score[:, :len(attributes)]
    flagged = fired[:, :len(attributes)].any(axis=1)
    good, reject = decision == good_index, decision == reject_index

    out: Dict[str, float] = {}
    if reject.any():
        out["fidelity/reject_coverage"] = float(flagged[reject].mean())
    if good.any():
        out["fidelity/good_silence"] = float((~flagged[good]).mean())
    if good.any() and reject.any() and np.isfinite(score).all():
        extremes = good | reject
        out["fidelity/reject_auroc"] = float(
            roc_auc_score(reject[extremes], score[extremes].max(axis=1)))
    for index, label in enumerate(LABEL_IDX):
        predicted = decision == index
        if predicted.any():
            for i, name in enumerate(heads):
                out[f"fidelity/fire_rate/{name}/{label.lower()}"] = float(fired[predicted, i].mean())
    return out


def general_batch_loss(loss_w: Sequence[float], criterion):
    """Closure ``(model, batch, device) -> loss`` for the general MCF heads."""
    def loss_fn(model, batch, device):
        img_a, img_b, img_c, labels = batch
        img_a = img_a.to(device, non_blocking=True)
        img_b = img_b.to(device, non_blocking=True)
        img_c = img_c.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with _autocast(device):
            outputs = model(img_a, img_b, img_c)
        return mcf_loss([o.float() for o in outputs[: len(loss_w)]], labels, loss_w, criterion)
    return loss_fn


def attr_batch_loss(present: Sequence[str], attr_criterion=None):
    """Closure ``(model, batch, device) -> loss`` for the masked attribute heads."""
    def loss_fn(model, batch, device):
        img_a, img_b, img_c = _attr_views(batch, device)
        targets = _attr_targets(batch, present, device)
        with _autocast(device):
            attr_out = model(img_a, img_b, img_c)[-1]
        attr_out = {name: value.float() for name, value in attr_out.items()}
        return masked_attribute_loss(attr_out, targets, present, attr_criterion)
    return loss_fn
