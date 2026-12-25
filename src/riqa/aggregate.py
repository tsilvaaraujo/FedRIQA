"""Server-side aggregation for federated RIQA (one source of truth).

Every rule here is *masked*: a parameter is combined only over the clients that
actually trained it (``trained_param_mask``), so EyeQ's general head and each
attribute head aggregate over just their annotators while the shared backbone
aggregates over everyone. The weight policy is a seam; only ``proportional``
(FedAvg's ``n_k`` weighting) ships today.

- ``fedavg`` is the masked weighted average.
- ``aggregate_delta`` + :class:`ServerOptimizer` are the FedOpt family (Reddi et
  al., 2021): a masked pseudo-gradient fed to a server-side update rule, giving
  FedAvgM and the adaptive FedAdam / FedYogi / FedAdagrad.
- ``fednova`` normalises each client by its local step count (Wang et al., 2020).

Both ``riqa.simulate`` and the enerfl-benchmarking server call these, so the two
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
        contributors = _contributors(updates, key, policy) if base.is_floating_point() else []
        if not contributors:
            out[key] = base.clone()
            continue
        total = sum(w for _, w in contributors)
        acc = torch.zeros_like(base, dtype=torch.float64)
        for u, w in contributors:
            acc += _as_tensor(u["params"][key], base).to(torch.float64) * (w / total)
        out[key] = acc.to(base.dtype)
    return out


def _contributors(updates: List[dict], key: str, policy: str):
    found = [
        (u, _client_weight(u, policy))
        for u in updates
        if (u.get("mask") is None or u["mask"].get(key, True))
    ]
    return [(u, w) for u, w in found if w > 0]


def aggregate_delta(
    updates: List[dict],
    base_params: "OrderedDict[str, torch.Tensor]",
    policy: str = "proportional",
) -> "OrderedDict[str, torch.Tensor]":
    """Masked weighted mean of each client's ``params - base`` (the pseudo-gradient).

    Same masking as :func:`fedavg`; a key no client trained gets a zero delta, so
    a :class:`ServerOptimizer` leaves it untouched.
    """
    delta: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, base in base_params.items():
        contributors = _contributors(updates, key, policy) if base.is_floating_point() else []
        if not contributors:
            delta[key] = torch.zeros_like(base)
            continue
        total = sum(w for _, w in contributors)
        base64 = base.to(torch.float64)
        acc = torch.zeros_like(base64)
        for u, w in contributors:
            acc += (_as_tensor(u["params"][key], base).to(torch.float64) - base64) * (w / total)
        delta[key] = acc.to(base.dtype)
    return delta


class ServerOptimizer:
    """A FedOpt server-side update rule over a masked pseudo-gradient.

    ``avg`` with ``lr=1`` recovers FedAvg (``base + delta``); ``momentum`` is
    FedAvgM; ``adam`` / ``yogi`` / ``adagrad`` are the adaptive rules of Reddi et
    al. (2021). First/second-moment state persists across rounds. Adaptive methods
    usually want a smaller ``lr`` than the ``avg`` / ``momentum`` default of 1.
    """

    METHODS = ("avg", "momentum", "adam", "yogi", "adagrad")

    def __init__(self, method="avg", lr=1.0, momentum=0.9, beta1=0.9, beta2=0.99, tau=1e-3):
        if method not in self.METHODS:
            raise ValueError(f"unknown server optimiser {method!r}; known: {self.METHODS}")
        self.method = method
        self.lr = lr
        self.momentum = momentum
        self.beta1 = beta1
        self.beta2 = beta2
        self.tau = tau
        self._m: Dict[str, torch.Tensor] = {}
        self._v: Dict[str, torch.Tensor] = {}

    def apply(
        self,
        base_params: "OrderedDict[str, torch.Tensor]",
        delta: "OrderedDict[str, torch.Tensor]",
    ) -> "OrderedDict[str, torch.Tensor]":
        out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
        for key, w in base_params.items():
            d = delta.get(key)
            if d is None or not w.is_floating_point():
                out[key] = w.clone()
                continue
            d = d.to(torch.float64)
            w64 = w.to(torch.float64)
            if self.method == "avg":
                new = w64 + self.lr * d
            elif self.method == "momentum":
                m = self.momentum * self._m.get(key, torch.zeros_like(d)) + d
                self._m[key] = m
                new = w64 + self.lr * m
            else:
                m = self.beta1 * self._m.get(key, torch.zeros_like(d)) + (1 - self.beta1) * d
                prev_v = self._v.get(key, torch.zeros_like(d))
                sq = d * d
                if self.method == "adam":
                    v = self.beta2 * prev_v + (1 - self.beta2) * sq
                elif self.method == "yogi":
                    v = prev_v - (1 - self.beta2) * sq * torch.sign(prev_v - sq)
                else:  # adagrad
                    v = prev_v + sq
                self._m[key] = m
                self._v[key] = v
                new = w64 + self.lr * m / (v.sqrt() + self.tau)
            out[key] = new.to(w.dtype)
        return out


def fednova(
    updates: List[dict],
    base_params: "OrderedDict[str, torch.Tensor]",
    policy: str = "proportional",
) -> "OrderedDict[str, torch.Tensor]":
    """FedNova aggregation: normalise each client delta by its local step count.

    Corrects the objective inconsistency when clients run different numbers of
    local steps (e.g. because their shards differ in size). Each update needs a
    positive ``num_steps``; reduces to :func:`fedavg` when all step counts match.
    """
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, base in base_params.items():
        contributors = _contributors(updates, key, policy) if base.is_floating_point() else []
        contributors = [(u, w) for u, w in contributors if u.get("num_steps", 0) > 0]
        if not contributors:
            out[key] = base.clone()
            continue
        total = sum(w for _, w in contributors)
        tau_eff = sum((w / total) * u["num_steps"] for u, w in contributors)
        base64 = base.to(torch.float64)
        acc = torch.zeros_like(base64)
        for u, w in contributors:
            d = _as_tensor(u["params"][key], base).to(torch.float64) - base64
            acc += (w / total) * d / u["num_steps"]
        out[key] = (base64 + tau_eff * acc).to(base.dtype)
    return out
