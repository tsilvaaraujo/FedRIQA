from collections import OrderedDict

import torch
import torch.nn as nn

from riqa.aggregate import fedavg, trained_param_mask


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
