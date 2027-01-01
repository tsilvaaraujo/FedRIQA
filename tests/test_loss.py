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


def test_overall_quality_loss_orders_good_against_reject_only():
    from riqa.loss import overall_quality_loss

    head = torch.full((3, 3), 0.5, requires_grad=True)
    overall = torch.tensor([1.0, 0.0, float("nan")])  # adequate, inadequate, unrated
    overall_quality_loss([head], overall, [1.0]).backward()

    descent = -head.grad
    assert descent[0, 0] > 0 > descent[0, 2]  # adequate: Good up, Reject down
    assert descent[1, 2] > 0 > descent[1, 0]  # inadequate: the reverse
    assert torch.all(descent[:, 1] == 0)      # Usable has no target
    assert torch.all(descent[2] == 0)
    assert float(overall_quality_loss([head], overall[2:], [1.0])) == 0.0


def test_class_weighting_balances_what_a_head_learns():
    from riqa.loss import quality_criterion

    labels = torch.eye(3)[[0] * 6 + [1] * 1 + [2] * 3]

    def learned(criterion):
        logits = torch.zeros(3, requires_grad=True)
        optimizer = torch.optim.SGD([logits], lr=5.0)
        for _ in range(500):
            optimizer.zero_grad()
            criterion(torch.sigmoid(logits).expand(10, 3), labels).backward()
            optimizer.step()
        return torch.sigmoid(logits).detach()

    weighted = quality_criterion(labels.numpy(), True, "cpu")
    frequencies = torch.tensor([0.6, 0.1, 0.3])
    assert torch.allclose(learned(quality_criterion(labels.numpy(), False, "cpu")), frequencies, atol=1e-3)
    assert torch.allclose(learned(weighted), torch.full((3,), 1 / 3), atol=1e-3)
    assert torch.isclose((labels @ weighted.class_weights).mean(), torch.tensor(1.0))
