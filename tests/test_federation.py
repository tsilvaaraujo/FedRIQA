"""Multi-dataset federation: one dataset per client on a shared attribute model."""
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from riqa import federated as F
from riqa import simulate
from riqa.config import RiqaConfig
from riqa.repro import seed_everything

CROP = 32


def _png(path, seed):
    arr = np.random.default_rng(seed).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    Image.fromarray(arr, "RGB").save(path)


@pytest.fixture
def deepdrid_dir(tmp_path):
    img = tmp_path / "dd"
    img.mkdir()
    rows = []
    for i in range(8):
        stem = f"img{i}"
        _png(img / f"{stem}.png", seed=i)
        bad = i % 2
        rows.append({
            "image_id": stem,
            "Clarity": 4 if bad else 10,
            "Field definition": 4 if bad else 8,
            "Artifact": 6 if bad else 0,
        })
    csv = tmp_path / "deepdrid.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return {"csv": str(csv), "images": str(img)}


def _federation(eyeq_dir, deepdrid_dir):
    base = RiqaConfig(pretrained=False, batch_size=2, crop_size=CROP, num_workers=0,
                      local_epochs=1, seed=0)
    eyeq = replace(base, dataset="EyeQ",
                   train_csv=eyeq_dir["train_csv"], train_images_dir=eyeq_dir["train_images_dir"],
                   test_csv=eyeq_dir["test_csv"], test_images_dir=eyeq_dir["test_images_dir"])
    deepdrid = replace(base, dataset="DeepDRiD",
                       attr_train_labels=deepdrid_dir["csv"], attr_train_images_dir=deepdrid_dir["images"],
                       attr_test_labels=deepdrid_dir["csv"], attr_test_images_dir=deepdrid_dir["images"])
    return base, [eyeq, deepdrid]


def test_federation_reports_per_dataset_metrics(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    metrics = simulate.run_federation(base, clients, rounds=1)
    assert metrics["round"] == 1
    assert "EyeQ/accuracy" in metrics
    assert "DeepDRiD/attr/macro_f1" in metrics


def test_federation_masks_unannotated_heads(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    seed_everything(base.seed)  # same stable init the model=None path builds after seeding
    model = F.build_model_attr(base)
    focus0 = model.attr_heads["focus"][0].weight.detach().clone()
    clarity0 = model.attr_heads["clarity"][0].weight.detach().clone()

    simulate.run_federation(base, clients, rounds=1, model=model)

    # no client annotates focus -> masked out of aggregation -> unchanged
    assert torch.allclose(model.attr_heads["focus"][0].weight, focus0)
    # DeepDRiD annotates clarity -> its head is trained and aggregated
    assert not torch.allclose(model.attr_heads["clarity"][0].weight, clarity0)


def test_federation_is_deterministic(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    m1 = simulate.run_federation(base, clients, rounds=1)
    m2 = simulate.run_federation(base, clients, rounds=1)
    assert m1["EyeQ/accuracy"] == m2["EyeQ/accuracy"]
    assert m1["DeepDRiD/attr/macro_f1"] == m2["DeepDRiD/attr/macro_f1"]


def test_federation_fedprox_runs(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    metrics = simulate.run_federation(base, clients, rounds=1, proximal_mu=0.1)
    assert "DeepDRiD/attr/macro_f1" in metrics


def test_load_federation_builds_client_cfgs(tmp_path, eyeq_dir, deepdrid_dir):
    spec = [
        {"dataset": "EyeQ", "train_csv": eyeq_dir["train_csv"],
         "train_images_dir": eyeq_dir["train_images_dir"]},
        {"dataset": "DeepDRiD", "attr_train_labels": deepdrid_dir["csv"],
         "attr_train_images_dir": deepdrid_dir["images"]},
    ]
    path = tmp_path / "fed.json"
    path.write_text(json.dumps(spec))
    base = RiqaConfig(pretrained=False, seed=0)
    clients = simulate.load_federation(str(path), base)
    assert [c.dataset for c in clients] == ["EyeQ", "DeepDRiD"]
    assert clients[1].attr_train_labels == deepdrid_dir["csv"]


def test_load_federation_rejects_unknown_field(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"dataset": "EyeQ", "nope": 1}]))
    with pytest.raises(ValueError):
        simulate.load_federation(str(path), RiqaConfig(pretrained=False))
