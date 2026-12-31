"""Training/eval integration for the attribute heads (dense121_mcs_attr)."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from riqa import federated as F
from riqa import transforms as T
from riqa.config import RiqaConfig
from riqa.data import load_split
from riqa.engine import evaluate, evaluate_attr, train_one_epoch_attr
from riqa.taxonomy import ATTRIBUTES, attributes_for

CROP = 32


def _png(path, seed):
    arr = np.random.default_rng(seed).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)


@pytest.fixture
def deepdrid_dir(tmp_path):
    img = tmp_path / "dd"
    img.mkdir()
    rows = []
    # alternate ok/problem so each attribute has both classes
    for i in range(8):
        stem = f"img{i}"
        _png(img / f"{stem}.png", seed=i)
        bad = i % 2  # even = ok, odd = problem
        rows.append({
            "image_id": stem,
            "Clarity": 4 if bad else 10,            # <=4 problem
            "Field definition": 4 if bad else 8,    # <=4 problem
            "Artifact": 6 if bad else 0,            # >=6 problem
            "Overall quality": 0 if bad else 1,
        })
    csv = tmp_path / "deepdrid.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return {"csv": str(csv), "images": str(img)}


def _attr_cfg(deepdrid_dir):
    return RiqaConfig(
        pretrained=False, batch_size=2, crop_size=CROP, num_workers=0,
        local_epochs=1, seed=0, dataset="DeepDRiD", momentum=0.0, nesterov=False,
        max_grad_norm=1.0,
        attr_train_labels=deepdrid_dir["csv"], attr_train_images_dir=deepdrid_dir["images"],
        attr_test_labels=deepdrid_dir["csv"], attr_test_images_dir=deepdrid_dir["images"],
    )


def test_engine_eval_accepts_attr_model(eyeq_dir):
    # the general path (fused head index 4) must work on the 6-tuple attr model
    model = F.build_model_attr(RiqaConfig(pretrained=False, n_classes=3))
    loader = torch.utils.data.DataLoader(
        load_split(eyeq_dir["test_csv"], eyeq_dir["test_images_dir"],
                   transform1=T.eval_transform1(CROP), transform2=T.tensor_transform2()),
        batch_size=2, num_workers=0,
    )
    loss, pred, gt = evaluate(model, loader, torch.nn.BCELoss(), [0.1, 0.1, 0.1, 0.1, 0.6], "cpu")
    assert pred.shape[1] == 3 and len(gt) == len(pred)


def test_train_one_epoch_attr_updates_only_present_head(deepdrid_dir):
    cfg = _attr_cfg(deepdrid_dir)
    model = F.build_model_attr(cfg)
    loader = F.build_attr_dataloaders(0, 1, cfg)[0]
    present = attributes_for("DeepDRiD")

    before = {a: model.attr_heads[a][0].weight.detach().clone() for a in ATTRIBUTES}
    opt = F.make_optimizer(model, cfg)
    loss = train_one_epoch_attr(model, loader, opt, "cpu", present)
    assert loss >= 0.0

    for a in ATTRIBUTES:
        changed = not torch.allclose(before[a], model.attr_heads[a][0].weight)
        assert changed == (a in present)  # only annotated heads move


def test_evaluate_attr_reports_per_attribute(deepdrid_dir):
    cfg = _attr_cfg(deepdrid_dir)
    model = F.build_model_attr(cfg)
    loader = F.build_attr_dataloaders(0, 1, cfg)[0]
    metrics = evaluate_attr(model, loader, "cpu", attributes_for("DeepDRiD"))
    for a in attributes_for("DeepDRiD"):
        assert f"attr/{a}/acc" in metrics and f"attr/{a}/f1" in metrics
        assert f"attr/{a}/balanced_acc" in metrics
    assert "attr/macro_f1" in metrics and "attr/macro_balanced_acc" in metrics
    for key, value in metrics.items():
        if "auroc" in key:
            assert 0.0 <= value <= 1.0


def test_quality_weight_brings_general_heads_into_the_client_mask(deepdrid_dir):
    for weight, trained in ((0.0, False), (1.0, True)):
        cfg = replace(_attr_cfg(deepdrid_dir), attr_quality_weight=weight)
        model = F.build_model_attr(cfg)
        trainloader, testloader = F.build_attr_dataloaders(0, 1, cfg)
        mask = F.local_train_attr(model, trainloader, cfg, "cpu")["mask"]
        assert mask["combine1.0.weight"] is trained and mask["combine2.0.weight"] is trained
        assert mask["attr_heads.clarity.0.weight"] and not mask["attr_heads.focus.0.weight"]
        assert 0.0 <= F.local_evaluate_attr(model, testloader, cfg, "cpu")["overall/auroc"] <= 1.0


def test_quality_weight_rejects_frozen_backbone():
    with pytest.raises(ValueError):
        RiqaConfig(attr_quality_weight=1.0, attr_backbone_lr_scale=0.0)


def test_federated_attr_roundtrip_with_fedprox(deepdrid_dir):
    cfg = _attr_cfg(deepdrid_dir)
    model = F.build_model_attr(cfg)
    trainloader, testloader = F.build_attr_dataloaders(0, 1, cfg)

    train_out = F.local_train_attr(model, trainloader, cfg, "cpu", proximal_mu=0.1)
    assert train_out["num-examples"] == 8
    assert train_out["train_loss"] >= 0.0

    eval_out = F.local_evaluate_attr(model, testloader, cfg, "cpu")
    assert eval_out["num-examples"] == 8
    assert "attr/macro_f1" in eval_out
