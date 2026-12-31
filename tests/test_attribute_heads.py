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


def test_inform_decision_grows_combine1_and_still_forwards():
    attrs = tax.attributes_for("DeepDRiD")
    plain = dense121_mcs_attr(n_class=3, attributes=attrs, pretrained=False)
    assert plain.inform_decision is False
    assert plain.combine1[0].in_features == 3 * 4

    informed = dense121_mcs_attr(n_class=3, attributes=attrs, pretrained=False, inform_decision=True)
    assert informed.inform_decision is True
    assert informed.combine1[0].in_features == 3 * 4 + len(attrs)

    informed.eval()
    with torch.no_grad():
        x1, y1, z1, combine, combine3, attr = informed(*_tiny_batch())
    for head in (x1, y1, z1, combine, combine3):
        assert head.shape == (2, 3)
    assert set(attr.keys()) == set(attrs)


def test_inform_decision_detaches_attributes_from_the_decision():
    # The quality decision reads the attribute probabilities, but detached: a loss on
    # the decision alone must leave every attribute head gradient-free, so a general
    # client keeps them masked.
    attrs = tax.attributes_for("DeepDRiD")
    model = dense121_mcs_attr(n_class=3, attributes=attrs, pretrained=False, inform_decision=True)
    model.zero_grad(set_to_none=True)
    _, _, _, _, combine3, _ = model(*_tiny_batch())
    combine3.sum().backward()

    assert model.combine1[0].weight.grad is not None
    for name in attrs:
        assert model.attr_heads[name][0].weight.grad is None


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
