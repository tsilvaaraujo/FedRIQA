import copy

import torch
import torch.nn as nn

from riqa import simulate
from riqa.engine import train_one_epoch_scaffold


def test_scaffold_correction_shifts_step_by_control_variates():
    torch.manual_seed(0)
    model_a = nn.Linear(3, 1, bias=False)
    model_b = copy.deepcopy(model_a)
    loader = [(torch.randn(4, 3), torch.randn(4, 1))]

    def batch_loss(model, batch, device):
        x, y = batch
        return ((model(x) - y) ** 2).mean()

    lr = 0.1
    c = {"weight": torch.ones(1, 3)}
    c_i = {"weight": torch.zeros(1, 3)}   # correction (c - c_i) = ones
    zero = {"weight": torch.zeros(1, 3)}

    train_one_epoch_scaffold(model_a, loader, torch.optim.SGD(model_a.parameters(), lr=lr), "cpu", c, c_i, batch_loss)
    train_one_epoch_scaffold(model_b, loader, torch.optim.SGD(model_b.parameters(), lr=lr), "cpu", zero, zero, batch_loss)

    # same base gradient; a adds (c - c_i) = ones, so its step is -lr * ones further
    diff = model_a.weight.detach() - model_b.weight.detach()
    assert torch.allclose(diff, torch.full((1, 3), -lr), atol=1e-6)


def test_simulate_scaffold_runs(cfg):
    # two rounds so round 2 trains with a non-zero control variate
    metrics, history = simulate.run_scaffold(cfg, num_clients=2, rounds=2)
    assert metrics["round"] == 2
    assert "accuracy" in metrics
    assert len(history) == 2
