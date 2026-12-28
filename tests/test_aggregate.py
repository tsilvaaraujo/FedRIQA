from collections import OrderedDict

import torch
import torch.nn as nn

from riqa.aggregate import (
    ServerOptimizer,
    aggregate_delta,
    fedavg,
    trained_param_mask,
)


def test_fedavg_proportional_weighting():
    base = OrderedDict(w=torch.zeros(2))
    updates = [
        {"params": {"w": torch.tensor([1.0, 1.0])}, "num_examples": 1, "mask": None},
        {"params": {"w": torch.tensor([3.0, 3.0])}, "num_examples": 3, "mask": None},
    ]
    out = fedavg(updates, base)
    # (1*1 + 3*3) / 4 = 2.5
    assert torch.allclose(out["w"], torch.full((2,), 2.5))


def test_fedavg_routes_each_head_to_its_annotators():
    base = OrderedDict(shared=torch.zeros(2), head_a=torch.zeros(1), head_b=torch.zeros(1))
    a = {
        "params": {"shared": torch.tensor([2.0, 2.0]), "head_a": torch.tensor([5.0]), "head_b": torch.tensor([9.0])},
        "num_examples": 1,
        "mask": {"shared": True, "head_a": True, "head_b": False},
    }
    b = {
        "params": {"shared": torch.tensor([4.0, 4.0]), "head_a": torch.tensor([9.0]), "head_b": torch.tensor([7.0])},
        "num_examples": 1,
        "mask": {"shared": True, "head_a": False, "head_b": True},
    }
    out = fedavg([a, b], base)
    assert torch.allclose(out["shared"], torch.tensor([3.0, 3.0]))  # both
    assert torch.allclose(out["head_a"], torch.tensor([5.0]))       # only a
    assert torch.allclose(out["head_b"], torch.tensor([7.0]))       # only b


def test_fedavg_untrained_key_keeps_base():
    base = OrderedDict(x=torch.tensor([42.0]))
    update = {"params": {"x": torch.tensor([1.0])}, "num_examples": 1, "mask": {"x": False}}
    out = fedavg([update], base)
    assert torch.allclose(out["x"], torch.tensor([42.0]))


def test_fedavg_keeps_non_float_buffers():
    base = OrderedDict(n=torch.tensor(5), w=torch.zeros(1))
    update = {"params": {"n": torch.tensor(99), "w": torch.tensor([2.0])}, "num_examples": 1, "mask": None}
    out = fedavg([update], base)
    assert out["n"].item() == 5
    assert torch.allclose(out["w"], torch.tensor([2.0]))


class _TwoHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(4, 4)
        self.head_a = nn.Linear(4, 1)
        self.head_b = nn.Linear(4, 1)

    def forward(self, x, which):
        h = self.shared(x)
        return self.head_a(h) if which == "a" else self.head_b(h)


def test_trained_param_mask_flags_only_the_used_head():
    model = _TwoHeads()
    model.zero_grad(set_to_none=True)
    model(torch.randn(3, 4), "a").sum().backward()

    mask = trained_param_mask(model)
    assert mask["shared.weight"] and mask["shared.bias"]
    assert mask["head_a.weight"] and mask["head_a.bias"]
    assert not mask["head_b.weight"] and not mask["head_b.bias"]


def _two_client_updates():
    base = OrderedDict(w=torch.tensor([1.0, 1.0]))
    updates = [
        {"params": {"w": torch.tensor([2.0, 2.0])}, "num_examples": 1, "num_steps": 5, "mask": None},
        {"params": {"w": torch.tensor([4.0, 4.0])}, "num_examples": 3, "num_steps": 5, "mask": None},
    ]
    return base, updates


def test_unmasked_averages_every_head_over_every_client():
    base = OrderedDict(head_a=torch.zeros(1))
    a = {"params": {"head_a": torch.tensor([5.0])}, "num_examples": 1, "mask": {"head_a": True}}
    b = {"params": {"head_a": torch.tensor([9.0])}, "num_examples": 1, "mask": {"head_a": False}}
    assert torch.allclose(fedavg([a, b], base)["head_a"], torch.tensor([5.0]))               # masked: only a
    assert torch.allclose(fedavg([a, b], base, masked=False)["head_a"], torch.tensor([7.0]))  # unmasked: both


def test_domain_balanced_equalises_datasets():
    base = OrderedDict(w=torch.zeros(1))
    updates = [
        {"params": {"w": torch.tensor([1.0])}, "num_examples": 100, "domain": "A", "mask": None},
        {"params": {"w": torch.tensor([1.0])}, "num_examples": 100, "domain": "A", "mask": None},
        {"params": {"w": torch.tensor([4.0])}, "num_examples": 400, "domain": "B", "mask": None},
    ]
    # proportional: big domain B dominates -> (200*1 + 400*4)/600 = 3.0
    assert torch.allclose(fedavg(updates, base, policy="proportional")["w"], torch.tensor([3.0]))
    # domain_balanced: A and B weigh equally -> (1.0 + 4.0)/2 = 2.5
    assert torch.allclose(fedavg(updates, base, policy="domain_balanced")["w"], torch.tensor([2.5]))


def test_aggregate_delta_is_fedavg_minus_base():
    base, updates = _two_client_updates()
    delta = aggregate_delta(updates, base)
    # fedavg average = (1*2 + 3*4)/4 = 3.5; delta = 3.5 - base(1) = 2.5
    assert torch.allclose(delta["w"], torch.full((2,), 2.5))
    assert torch.allclose(base["w"] + delta["w"], fedavg(updates, base)["w"])


def test_server_avg_equals_fedavg():
    base, updates = _two_client_updates()
    opt = ServerOptimizer(method="avg", lr=1.0)
    out = opt.apply(base, aggregate_delta(updates, base))
    assert torch.allclose(out["w"], fedavg(updates, base)["w"])


def test_server_momentum_accumulates_state():
    opt = ServerOptimizer(method="momentum", lr=1.0, momentum=0.9)
    delta = OrderedDict(w=torch.tensor([1.0]))
    r1 = opt.apply(OrderedDict(w=torch.tensor([0.0])), delta)
    assert torch.allclose(r1["w"], torch.tensor([1.0]))         # m = 1
    r2 = opt.apply(r1, delta)
    assert torch.allclose(r2["w"], torch.tensor([2.9]))         # m = 0.9*1 + 1 = 1.9


def test_server_adam_steps_toward_delta_and_keeps_state():
    opt = ServerOptimizer(method="adam", lr=0.1, beta1=0.9, beta2=0.99, tau=1e-3)
    out = opt.apply(OrderedDict(w=torch.tensor([0.0])), OrderedDict(w=torch.tensor([1.0])))
    # m=0.1, v=0.01 -> 0.1 * 0.1/(0.1+0.001) ~ 0.099
    assert 0.09 < out["w"].item() < 0.11
    assert "w" in opt._m and "w" in opt._v
