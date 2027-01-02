"""Tests for the attribute heads, taxonomy, and masked attribute loss.

Model forward runs on CPU with tiny inputs and ``pretrained=False``.
"""
import torch

from riqa import taxonomy as tax
from riqa.loss import masked_attribute_loss, multitask_loss
from riqa.model import dense121_mcs, dense121_mcs_attr


def test_taxonomy_attributes_and_masks():
    assert tax.ATTRIBUTES == ["focus", "illumination", "contrast", "clarity", "field", "artifact"]
    assert tax.attributes_for("DeepDRiD") == ["artifact", "clarity", "field"]
    assert tax.attributes_for("EyeQ") == []

    assert tax.attribute_mask("MSHF") == [False, True, True, True, False, False]

    assert tax.annotated_attributes(["EyeQ", "DeepDRiD", "MSHF"]) == [
        "illumination", "contrast", "clarity", "field", "artifact"]
    assert tax.annotated_attributes(["EyeQ"]) == []

    shared = tax.shared_attributes(["DeepDRiD", "MSHF"])
    assert "clarity" in shared        # in both
    assert "contrast" not in shared   # MSHF only


def test_deepdrid_binarization():
    b = tax.binarize_problem
    assert [b("DeepDRiD", "artifact", s) for s in (0, 1, 4, 6, 8, 10)] == [0, 0, 0, 1, 1, 1]
    assert [b("DeepDRiD", "clarity", s) for s in (1, 4, 6, 8, 10)] == [1, 1, 0, 0, 0]
    assert [b("DeepDRiD", "field", s) for s in (1, 4, 6, 8, 10)] == [1, 1, 0, 0, 0]
    assert tax.ORDINAL_DATASETS == {"DeepDRiD"}


def test_taxonomy_unknown_dataset_raises():
    import pytest

    with pytest.raises(KeyError):
        tax.attributes_for("NOPE")


def _tiny_batch(size=32, batch=2):
    x = torch.rand(batch, 3, size, size)
    return x, x.clone(), x.clone()


def test_base_model_unchanged_returns_five_heads():
    model = dense121_mcs(n_class=3, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(*_tiny_batch())
    assert len(out) == 5
    for head in out:
        assert head.shape == (2, 3)


def test_attr_model_returns_general_heads_plus_attr_dict():
    attrs = tax.attributes_for("DeepDRiD")
    model = dense121_mcs_attr(n_class=3, attributes=attrs, pretrained=False)
    model.eval()
    with torch.no_grad():
        x1, y1, z1, combine, combine3, attr = model(*_tiny_batch())
    for head in (x1, y1, z1, combine, combine3):
        assert head.shape == (2, 3)
    assert set(attr.keys()) == set(attrs)
    for name in attrs:
        assert attr[name].shape == (2, 1)
        assert torch.all((attr[name] >= 0) & (attr[name] <= 1))


def test_attr_heads_are_separate_submodules():
    model = dense121_mcs_attr(n_class=3, attributes=["artifact", "clarity"], pretrained=False)
    keys = [k for k in model.state_dict() if k.startswith("attr_heads.")]
    assert any("artifact" in k for k in keys)
    assert any("clarity" in k for k in keys)


def test_masked_attribute_loss_only_counts_present():
    outs = {a: torch.full((4, 1), 0.5) for a in ["artifact", "clarity", "field"]}
    tgts = {a: torch.ones(4) for a in ["artifact", "clarity", "field"]}

    loss_one = masked_attribute_loss(outs, tgts, present=["artifact"])
    expected = torch.nn.BCELoss()(outs["artifact"].view(-1), tgts["artifact"])
    assert torch.allclose(loss_one, expected)

    assert float(masked_attribute_loss(outs, tgts, present=[])) == 0.0

    loss_missing = masked_attribute_loss(outs, {"artifact": torch.ones(4)}, present=["artifact", "clarity"])
    assert torch.allclose(loss_missing, expected)


def test_multitask_loss_combines_general_and_attributes():
    attrs = ["artifact", "clarity"]
    model = dense121_mcs_attr(n_class=3, attributes=attrs, pretrained=False)
    out = model(*_tiny_batch())
    labels = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    attr_targets = {"artifact": torch.tensor([1.0, 0.0]), "clarity": torch.tensor([0.0, 1.0])}

    total, general, attr = multitask_loss(
        out, labels, attr_targets, present=attrs,
        loss_w=[0.1, 0.1, 0.1, 0.1, 0.6], criterion=torch.nn.BCELoss(), attr_weight=0.5,
    )
    assert torch.allclose(total, general + 0.5 * attr)
    total.backward()
    assert model.attr_heads["artifact"][0].weight.grad is not None


def test_severity_decision_reads_the_class_off_the_worst_problem():
    from riqa.model import severity_decision

    yes, no = 30.0, -30.0
    problem = torch.tensor([[no, no], [yes, no], [yes, yes]])
    severe = torch.tensor([[yes, yes], [no, yes], [no, yes]])
    assert torch.allclose(severity_decision(problem, severe), torch.eye(3), atol=1e-5)

    problem, severe = torch.randn(50, 6), torch.randn(50, 6)
    p, s = torch.sigmoid(problem), torch.sigmoid(severe)
    good, reject = (1 - p).prod(dim=1), 1 - (1 - p * s).prod(dim=1)
    expected = torch.stack((good, 1 - good - reject, reject), dim=1)
    assert torch.allclose(severity_decision(problem, severe), expected, atol=1e-5)


def test_severity_decision_gradient_survives_saturated_heads():
    from riqa.model import severity_decision

    for scale in (1.0, 20.0, 200.0):
        problem = (torch.randn(200, 6) * scale).requires_grad_()
        severe = (torch.randn(200, 6) * scale).requires_grad_()
        labels = torch.eye(3)[torch.randint(0, 3, (200,))]
        torch.nn.functional.binary_cross_entropy(
            severity_decision(problem, severe), labels, reduction="sum").backward()
        for grad in (problem.grad, severe.grad):
            assert torch.isfinite(grad).all() and grad.abs().max() <= 2

    certain = torch.full((1, 6), 40.0, requires_grad=True)
    good = torch.tensor([[1.0, 0.0, 0.0]])
    torch.nn.functional.binary_cross_entropy(
        severity_decision(certain, torch.zeros(1, 6)), good).backward()
    assert (certain.grad > 0.1).all()  # wrong and saturated, yet still pushed back
