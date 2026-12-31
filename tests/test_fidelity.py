"""Decision-explanation fidelity metrics (engine.evaluate_fidelity)."""
import pytest
import torch

from riqa.engine import evaluate_fidelity


class _FixedModel(torch.nn.Module):
    """Returns preset general probabilities and attribute flags, ignoring the input."""

    def __init__(self, general, attr):
        super().__init__()
        self.general = general
        self.attr = attr

    def forward(self, a, b, c):
        return (None, None, None, None, self.general, self.attr)


def _loader(rows):
    dummy = torch.zeros(rows, 3, 4, 4)
    return [(dummy, dummy, dummy, torch.zeros(rows, 3))]


def test_reject_coverage_and_good_silence():
    # rows: Good + flagged, Reject + not flagged, Reject + flagged
    general = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.1, 0.7]])
    attr = {"focus": torch.tensor([[0.9], [0.2], [0.6]])}
    model = _FixedModel(general, attr)

    out = evaluate_fidelity(model, _loader(3), "cpu", ["focus"])

    assert out["fidelity/reject_coverage"] == 0.5  # 1 of 2 rejects carries a flag
    assert out["fidelity/good_silence"] == 0.0     # the one Good row is flagged


def test_fidelity_omits_keys_without_rejects_or_goods():
    general = torch.tensor([[0.1, 0.8, 0.1]])  # Usable only, no Good or Reject
    attr = {"focus": torch.tensor([[0.9]])}
    out = evaluate_fidelity(_FixedModel(general, attr), _loader(1), "cpu", ["focus"])
    assert "fidelity/reject_coverage" not in out
    assert "fidelity/good_silence" not in out
    assert "fidelity/reject_auroc" not in out


def test_untrained_head_does_not_count_as_a_reason():
    # focus fires on everything, as a randomly initialised head can
    general = torch.tensor([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    attr = {"focus": torch.tensor([[0.9], [0.9]]), "clarity": torch.tensor([[0.1], [0.2]])}
    model = _FixedModel(general, attr)

    out = evaluate_fidelity(model, _loader(2), "cpu", ["clarity"])

    assert out["fidelity/good_silence"] == 1.0
    assert out["fidelity/reject_coverage"] == 0.0
    assert out["fidelity/reject_auroc"] == 1.0  # ranked right although nothing fires
    assert not any("focus" in key for key in out)
    assert evaluate_fidelity(model, _loader(2), "cpu", []) == {}


def test_fire_rate_is_per_attribute_and_predicted_class():
    general = torch.tensor([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])
    attr = {"clarity": torch.tensor([[0.9], [0.1], [0.9]]), "field": torch.tensor([[0.1], [0.1], [0.7]])}

    out = evaluate_fidelity(_FixedModel(general, attr), _loader(3), "cpu", ["clarity", "field"])

    rates = {k.split("fire_rate/")[1]: v for k, v in out.items() if "fire_rate" in k}
    assert rates == {"clarity/good": 0.5, "clarity/reject": 1.0, "field/good": 0.0, "field/reject": 1.0}
    assert out["fidelity/reject_auroc"] == pytest.approx(0.75)  # one Good ties the Reject at 0.9
