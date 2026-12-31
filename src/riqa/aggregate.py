"""Server-side aggregation for federated RIQA (one source of truth).

By default every rule is *masked*: a parameter is combined only over the clients
that actually trained it (``trained_param_mask``), so EyeQ's general head and each
attribute head aggregate over just their annotators while the shared backbone
aggregates over everyone. ``masked=False`` is the ablation that averages every head
over every client. The weight ``policy`` is ``proportional`` (FedAvg's ``n_k``) or
``domain_balanced`` (each client's dataset gets equal weight, so a large dataset
does not dominate a small one).

- ``fedavg`` is the masked weighted average.
- ``aggregate_delta`` + :class:`ServerOptimizer` are the FedOpt family (Reddi et
  al., 2021): a masked pseudo-gradient fed to a server-side update rule, giving
  FedAvgM and the adaptive FedAdam.

Both ``riqa.simulate`` and the enerfl-benchmarking server call these, so the two
never diverge.
"""
from collections import OrderedDict, defaultdict
from typing import Dict, List, Optional

import torch

WEIGHT_POLICIES = ("proportional", "domain_balanced")


def trained_param_mask(model) -> Dict[str, bool]:
    """Which parameters this client trained, read from the gradients it kept.

    A head that got no loss signal (an attribute head the client does not
    annotate, or the general head on an attribute-only client) has ``grad is
    None`` and is reported False, so aggregation skips that client for it.

    MCF-Net registers each branch under two names (``featureA`` and ``classA``), and
    both are ``state_dict`` keys, so every alias is reported.
    """
    return {name: p.grad is not None
            for name, p in model.named_parameters(remove_duplicate=False)}


def _weights(updates: List[dict], policy: str) -> List[float]:
    """Weight each update under ``policy``; ``fedavg`` renormalises over the total.

    ``proportional`` is each client's ``num_examples``. ``domain_balanced`` divides
    that by the samples its ``domain`` contributes, so after renormalisation every
    domain carries equal weight regardless of its size.
    """
    sizes = [float(u.get("num_examples", 0)) for u in updates]
    if policy == "proportional":
        return sizes
    if policy == "domain_balanced":
        per_domain: Dict[object, float] = defaultdict(float)
        for u, n in zip(updates, sizes):
            per_domain[u.get("domain")] += n
        return [n / per_domain[u.get("domain")] if per_domain[u.get("domain")] > 0 else 0.0
                for u, n in zip(updates, sizes)]
    raise ValueError(f"unknown weight policy {policy!r}; known: {WEIGHT_POLICIES}")


def _as_tensor(value, ref: torch.Tensor) -> torch.Tensor:
    t = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return t.to(ref.device)


def fedavg(
    updates: List[dict],
    base_params: "OrderedDict[str, torch.Tensor]",
    policy: str = "proportional",
    masked: bool = True,
) -> "OrderedDict[str, torch.Tensor]":
    """Masked weighted average of client ``params`` onto ``base_params``.

    Each update is ``{"params": state_dict, "num_examples": int, "domain": str,
    "mask": {name: bool} | None}``. A key no client trained keeps its ``base_params``
    value; non-floating buffers (e.g. BN ``num_batches_tracked``) keep theirs too.
    ``masked=False`` averages every key over every client.
    """
    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, base in base_params.items():
        contributors = _contributors(updates, key, policy, masked) if base.is_floating_point() else []
        if not contributors:
            out[key] = base.clone()
            continue
        total = sum(w for _, w in contributors)
        acc = torch.zeros_like(base, dtype=torch.float64)
        for u, w in contributors:
            acc += _as_tensor(u["params"][key], base).to(torch.float64) * (w / total)
        out[key] = acc.to(base.dtype)
    return out


def _contributors(updates: List[dict], key: str, policy: str, masked: bool = True):
    found = [
        u for u in updates
        if not masked or u.get("mask") is None or u["mask"].get(key, True)
    ]
    weights = _weights(found, policy)
    return [(u, w) for u, w in zip(found, weights) if w > 0]


def aggregate_delta(
    updates: List[dict],
    base_params: "OrderedDict[str, torch.Tensor]",
    policy: str = "proportional",
    masked: bool = True,
) -> "OrderedDict[str, torch.Tensor]":
    """Masked weighted mean of each client's ``params - base`` (the pseudo-gradient).

    Same masking and weighting as :func:`fedavg`; a key no client trained gets a
    zero delta, so a :class:`ServerOptimizer` leaves it untouched.
    """
    delta: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for key, base in base_params.items():
        contributors = _contributors(updates, key, policy, masked) if base.is_floating_point() else []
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
    FedAvgM; ``adam`` is the adaptive rule of Reddi et al. (2021).
    First/second-moment state persists across rounds. The adaptive method usually
    wants a smaller ``lr`` than the ``avg`` / ``momentum`` default of 1.
    """

    METHODS = ("avg", "momentum", "adam")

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
                v = self.beta2 * prev_v + (1 - self.beta2) * sq
                self._m[key] = m
                self._v[key] = v
                new = w64 + self.lr * m / (v.sqrt() + self.tau)
            out[key] = new.to(w.dtype)
        return out
