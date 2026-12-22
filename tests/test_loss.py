import torch
import torch.nn as nn

from riqa.loss import mcf_loss


def test_mcf_loss_matches_manual_weighted_sum():
    criterion = nn.BCELoss(reduction="mean")
    labels = torch.eye(3)[[0, 1]]  # two one-hot rows
    heads = [torch.rand(2, 3).clamp(1e-4, 1 - 1e-4) for _ in range(5)]
    loss_w = [0.1, 0.1, 0.1, 0.1, 0.6]

    got = mcf_loss(heads, labels, loss_w, criterion)
    expected = sum(w * criterion(h, labels) for w, h in zip(loss_w, heads))
    assert torch.allclose(got, expected)


def test_mcf_loss_rejects_wrong_arity():
    try:
        mcf_loss([torch.rand(2, 3)], torch.eye(3)[[0, 1]], [0.1, 0.9], nn.BCELoss())
    except ValueError:
        return
    raise AssertionError("expected ValueError on head/weight mismatch")
