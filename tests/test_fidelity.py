"""Decision-explanation fidelity metrics (engine.evaluate_fidelity)."""
import torch

from riqa.engine import evaluate_fidelity


class _FixedModel(torch.nn.Module):
    """Returns preset general probabilities and attribute flags, ignoring the input."""

    def __init__(self, general, attr):
        super().__init__()
        self.general = general
        self.attr = attr
        self.attr_heads = {name: None for name in attr}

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

    out = evaluate_fidelity(model, _loader(3), "cpu")

    assert out["fidelity/reject_coverage"] == 0.5  # 1 of 2 rejects carries a flag
    assert out["fidelity/good_silence"] == 0.0     # the one Good row is flagged


def test_fidelity_omits_keys_without_rejects_or_goods():
    general = torch.tensor([[0.1, 0.8, 0.1]])  # Usable only, no Good or Reject
    attr = {"focus": torch.tensor([[0.9]])}
    out = evaluate_fidelity(_FixedModel(general, attr), _loader(1), "cpu")
    assert "fidelity/reject_coverage" not in out
    assert "fidelity/good_silence" not in out
