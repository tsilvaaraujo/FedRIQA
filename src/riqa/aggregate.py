"""Server-side aggregation for federated RIQA (one source of truth).

``fedavg`` is a masked weighted average: a parameter is averaged only over the
clients that actually trained it, so EyeQ's general head and each attribute head
aggregate over just the clients that annotate them, while the shared backbone
aggregates over everyone. The weight policy is a seam; only ``proportional``
(FedAvg's ``n_k`` weighting) ships today.

Both ``riqa.simulate`` and the enerfl-benchmarking server call this, so the two
never diverge.
"""
from collections import OrderedDict
from typing import Dict, List, Optional

import torch

WEIGHT_POLICIES = ("proportional",)


def trained_param_mask(model) -> Dict[str, bool]:
    """Which parameters this client trained, read from the gradients it kept.

    A head that got no loss signal (an attribute head the client does not
    annotate, or the general head on an attribute-only client) has ``grad is
    None`` and is reported False, so aggregation skips that client for it.
    """
    return {name: p.grad is not None for name, p in model.named_parameters()}


def _client_weight(update: dict, policy: str) -> float:
    if policy == "proportional":
        return float(update.get("num_examples", 0))
    raise ValueError(f"unknown weight policy {policy!r}; known: {WEIGHT_POLICIES}")


def _as_tensor(value, ref: torch.Tensor) -> torch.Tensor:
    t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return t.to(ref.device)


def fedavg(
    updates: List[dict],
    base_params: "OrderedDict[str, torch.Tensor]",
    policy: str = "proportional",
) -> "OrderedDict[str, torch.Tensor]":
    """Masked weighted average of client ``params`` onto ``base_params``.

    Each update is ``{"params": state_dict, "num_examples": int, "mask":
    {name: bool} | None}``. A key no client trained keeps its ``base_params``
    value; non-floating buffers (e.g. BN ``num_batches_tracked``) keep theirs too.
    """
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, base in base_params.items():
        if not base.is_floating_point():
            out[key] = base.clone()
            continue

        contributors = [
            (u, _client_weight(u, policy))
            for u in updates
            if (u.get("mask") is None or u["mask"].get(key, True))
        ]
        contributors = [(u, w) for u, w in contributors if w > 0]
        if not contributors:
            out[key] = base.clone()
            continue

        total = sum(w for _, w in contributors)
        acc = torch.zeros_like(base, dtype=torch.float64)
        for u, w in contributors:
            acc += _as_tensor(u["params"][key], base).to(torch.float64) * (w / total)
        out[key] = acc.to(base.dtype)
    return out
