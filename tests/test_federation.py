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
from riqa.aggregate import trained_param_mask
from riqa.config import RiqaConfig
from riqa.engine import train_one_epoch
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
            "Overall quality": 0 if bad else 1,
        })
    csv = tmp_path / "deepdrid.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return {"csv": str(csv), "images": str(img)}


def _federation(eyeq_dir, deepdrid_dir):
    base = RiqaConfig(pretrained=False, batch_size=2, crop_size=CROP, num_workers=0,
                      local_epochs=1, seed=0, lr=1e-3, momentum=0.0, nesterov=False,
                      max_grad_norm=1.0)
    eyeq = replace(base, dataset="EyeQ",
                   train_csv=eyeq_dir["train_csv"], train_images_dir=eyeq_dir["train_images_dir"],
                   test_csv=eyeq_dir["test_csv"], test_images_dir=eyeq_dir["test_images_dir"])
    deepdrid = replace(base, dataset="DeepDRiD",
                       attr_train_labels=deepdrid_dir["csv"], attr_train_images_dir=deepdrid_dir["images"],
                       attr_test_labels=deepdrid_dir["csv"], attr_test_images_dir=deepdrid_dir["images"])
    return base, [eyeq, deepdrid]


def test_split_less_client_carves_disjoint_test(deepdrid_dir):
    # A client with no official test split (like MSHF) still gets a held-out test,
    # carved disjoint from its train and validation data.
    cfg = RiqaConfig(pretrained=False, batch_size=2, crop_size=CROP, num_workers=0,
                     seed=0, dataset="DeepDRiD", val_frac=0.25, test_frac=0.25,
                     attr_train_labels=deepdrid_dir["csv"], attr_train_images_dir=deepdrid_dir["images"])
    client = simulate._client_runtime(cfg)
    assert client["test_loader"] is not None and client["val_loader"] is not None
    train_idx = set(client["train_ds"].indices)
    val_idx = set(client["val_loader"].dataset.indices)
    test_idx = set(client["test_loader"].dataset.indices)
    assert train_idx and val_idx and test_idx
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)


def test_federation_reports_per_dataset_metrics(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    metrics, _ = simulate.run_federation(base, clients, rounds=1)
    assert metrics["round"] == 1
    assert "EyeQ/accuracy" in metrics
    assert "DeepDRiD/attr/macro_f1" in metrics


def test_recorded_run_saves_model_and_scores_only_annotated_heads(tmp_path, eyeq_dir, deepdrid_dir):
    small = {"batch_size": 2, "crop_size": CROP, "num_workers": 0,
             "momentum": 0.0, "nesterov": False, "max_grad_norm": 1.0}
    spec = [{"dataset": "EyeQ", **eyeq_dir, **small},
            {"dataset": "DeepDRiD", "attr_train_labels": deepdrid_dir["csv"],
             "attr_train_images_dir": deepdrid_dir["images"], **small}]
    federation = tmp_path / "fed.json"
    federation.write_text(json.dumps(spec))
    record = tmp_path / "out" / "run.lr0.1.json"

    metrics = simulate.main(["--federation", str(federation), "--rounds", "1", "--lr", "0.001",
                             "--no-pretrained", "--record", str(record)])

    scored = {k.split("/")[3] for k in metrics if "fire_rate" in k}
    assert scored == {"clarity", "field", "artifact"}
    saved_record = json.loads(record.read_text())
    assert saved_record["annotated_attributes"] == ["clarity", "field", "artifact"]

    cfg = replace(RiqaConfig(pretrained=False), **spec[0])
    model = F.build_model_attr(cfg)
    saved = torch.load(tmp_path / "out" / "run.lr0.1.pth", weights_only=True)
    model.load_state_dict(saved["model"])
    loader = simulate._client_runtime(cfg)["test_loader"]
    again = F.local_evaluate(model, loader, cfg, "cpu", attributes=saved_record["annotated_attributes"])
    assert again["test_logloss"] == pytest.approx(metrics["EyeQ/test_logloss"])
    assert {k: v for k, v in again.items() if "fidelity" in k} == {
        k[len("EyeQ/"):]: v for k, v in metrics.items() if "fidelity" in k}


def test_local_bn_stats_change_evaluation_but_not_training(tmp_path, eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    runs = {}
    for local in (False, True):
        path = tmp_path / f"{local}.pth"
        metrics, _ = simulate.run_federation(replace(base, local_bn_stats=local), clients,
                                             rounds=2, checkpoint=str(path))
        runs[local] = metrics, torch.load(path, weights_only=True)
    (shared, shared_ckpt), (local, local_ckpt) = runs[False], runs[True]

    # same trained model, so the run with local statistics also yields the default arm
    assert all(torch.equal(v, local_ckpt["model"][k]) for k, v in shared_ckpt["model"].items())
    assert {k[len("shared_bn/"):]: v for k, v in local.items() if k.startswith("shared_bn/")} == {
        k: v for k, v in shared.items() if k != "round"}
    assert local["EyeQ/test_logloss"] != shared["EyeQ/test_logloss"]

    eyeq_stats, deepdrid_stats = local_ckpt["client_bn_stats"]
    key = "classA.norm5.running_mean"
    assert not torch.equal(eyeq_stats[key], deepdrid_stats[key])
    assert shared_ckpt["client_bn_stats"] == [{}, {}]

    # EyeQ is evaluated with the aggregated weights under its own statistics
    model = F.build_model_attr(base)
    model.load_state_dict({**local_ckpt["model"], **eyeq_stats})
    loader = simulate._client_runtime(clients[0])["test_loader"]
    again = F.local_evaluate(model, loader, clients[0], "cpu")
    assert again["test_logloss"] == pytest.approx(local["EyeQ/test_logloss"])


def test_frozen_client_uses_shared_bn_stats():
    # it never updates its statistics, so keeping them would pin it to the initial ones
    model = F.build_model_attr(RiqaConfig(pretrained=False))
    withheld = {name: False for name, _ in model.named_buffers(remove_duplicate=False)}
    assert simulate._client_bn_stats(model, withheld) == {}
    assert set(simulate._client_bn_stats(model, {})) == set(withheld)


def test_federation_masks_unannotated_heads(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    seed_everything(base.seed)  # same stable init the model=None path builds after seeding
    model = F.build_model_attr(base)
    focus0 = model.attr_heads["focus"][0].weight.detach().clone()
    clarity0 = model.attr_heads["clarity"][0].weight.detach().clone()

    simulate.run_federation(base, clients, rounds=1, model=model)

    # no client annotates focus -> masked out of aggregation -> bit-for-bit unchanged
    assert torch.equal(model.attr_heads["focus"][0].weight, focus0)
    # DeepDRiD annotates clarity -> its head is trained and aggregated (changed at all)
    assert not torch.equal(model.attr_heads["clarity"][0].weight, clarity0)


def test_attr_optimizer_scales_only_the_shared_lr():
    cfg = RiqaConfig(pretrained=False, lr=0.01, attr_backbone_lr_scale=0.1)
    model = F.build_model_attr(cfg)
    lr_of = {id(p): g["lr"] for g in F.make_attr_optimizer(model, cfg).param_groups for p in g["params"]}
    assert len(lr_of) == len(list(model.parameters()))
    for name, p in model.named_parameters():
        assert lr_of[id(p)] == pytest.approx(0.01 if name.startswith("attr_heads.") else 0.001)


def test_frozen_backbone_client_only_contributes_its_heads(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    cfg = replace(clients[1], attr_backbone_lr_scale=0.0)
    model = F.build_model_attr(cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loader = simulate._client_runtime(cfg)["val_loader"]

    mask = F.local_train_attr(model, loader, cfg, "cpu")["mask"]

    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    trained = {k for k, on in mask.items() if on}
    annotated = {f"attr_heads.{a}.0.{p}" for a in ("artifact", "clarity", "field") for p in ("weight", "bias")}
    assert trained == annotated
    assert changed and changed <= annotated
    assert set(mask) == set(model.state_dict())  # BN statistics are withheld too
    assert all(p.requires_grad for p in model.parameters())


def test_frozen_backbone_federation_takes_backbone_from_quality_client(
        eyeq_dir, deepdrid_dir, monkeypatch):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    clients = [replace(c, attr_backbone_lr_scale=0.0) for c in clients]
    seen = {}
    real_local_train = F.local_train

    def recording_local_train(m, *args, **kwargs):
        stats = real_local_train(m, *args, **kwargs)
        seen.update({k: v.clone() for k, v in m.state_dict().items()})
        return stats

    monkeypatch.setattr(F, "local_train", recording_local_train)
    model = F.build_model_attr(base)
    simulate.run_federation(base, clients, rounds=1, model=model)

    for key, value in model.state_dict().items():
        if value.is_floating_point() and not key.startswith("attr_heads."):
            assert torch.equal(value, seen[key]), key


def test_federation_uses_client_reported_mask(eyeq_dir, deepdrid_dir):
    # The DDP general client trains in a spawned worker, so its gradients never reach
    # the local model here; it reports its trained-parameter mask in stats instead.
    # run_federation must honour that reported mask rather than recompute an all-False
    # one from the gradient-less local model (the bug that dropped EyeQ from aggregation).
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    seed_everything(base.seed)
    model = F.build_model_attr(base)
    frozen_key = "combine1.0.weight"
    frozen0 = model.combine1[0].weight.detach().clone()

    real_local_train = F.local_train

    def reporting_local_train(m, loader, cfg, device, proximal_mu=0.0):
        stats = real_local_train(m, loader, cfg, device, proximal_mu=proximal_mu)
        mask = trained_param_mask(m)
        mask[frozen_key] = False  # the reported mask says this head was not trained
        stats["mask"] = mask
        return stats

    F.local_train = reporting_local_train
    try:
        simulate.run_federation(base, clients, rounds=1, model=model)
    finally:
        F.local_train = real_local_train

    # the reported mask excluded this general-head param -> no client trained it -> unchanged
    assert torch.equal(model.combine1[0].weight, frozen0)


def test_drop_attribute_clients_keeps_general_only(eyeq_dir, deepdrid_dir):
    _, clients = _federation(eyeq_dir, deepdrid_dir)
    general = simulate.drop_attribute_clients(clients)
    assert [c.dataset for c in general] == ["EyeQ"]


def test_no_attr_ablation_trains_general_only(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    metrics, _ = simulate.run_federation(base, simulate.drop_attribute_clients(clients), rounds=1)
    assert any(k.startswith("EyeQ/") for k in metrics)
    assert not any(k.startswith("DeepDRiD/") for k in metrics)
    assert not any("fidelity" in k for k in metrics)  # no trained head, no explanation


def test_federation_is_deterministic(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    m1, _ = simulate.run_federation(base, clients, rounds=1)
    m2, _ = simulate.run_federation(base, clients, rounds=1)
    assert m1["EyeQ/accuracy"] == m2["EyeQ/accuracy"]
    assert m1["DeepDRiD/attr/macro_f1"] == m2["DeepDRiD/attr/macro_f1"]


def test_federation_fedprox_runs(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    metrics, _ = simulate.run_federation(base, clients, rounds=1, proximal_mu=0.1)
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


def test_proximal_keeps_untrained_heads_masked():
    # FedProx must not give a general client's attribute heads a gradient, or masked
    # aggregation would stop excluding them (the bug that made federated fedprox NaN)
    seed_everything(0)
    cfg = RiqaConfig(pretrained=False, n_classes=3)
    model = F.build_model_attr(cfg)
    labels = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    loader = [(torch.randn(2, 3, CROP, CROP), torch.randn(2, 3, CROP, CROP),
               torch.randn(2, 3, CROP, CROP), labels)]
    global_params = [p.detach().clone() for p in model.parameters()]

    model.zero_grad(set_to_none=True)
    train_one_epoch(model, loader, torch.optim.SGD(model.parameters(), lr=1e-3),
                    torch.nn.BCELoss(), cfg.loss_w, "cpu",
                    proximal_mu=0.1, global_params=global_params)

    mask = trained_param_mask(model)
    assert not mask["attr_heads.focus.0.weight"]


def test_grad_clipping_keeps_training_finite_under_large_lr():
    # a large lr would blow an unclipped from-scratch step up to NaN; clipping the
    # gradient norm bounds every update so the weights stay finite
    seed_everything(0)
    cfg = RiqaConfig(pretrained=False, n_classes=3)
    model = F.build_model_attr(cfg)
    labels = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    batch = (torch.randn(2, 3, CROP, CROP), torch.randn(2, 3, CROP, CROP),
             torch.randn(2, 3, CROP, CROP), labels)

    train_one_epoch(model, [batch, batch, batch], torch.optim.SGD(model.parameters(), lr=10.0),
                    torch.nn.BCELoss(), cfg.loss_w, "cpu", max_grad_norm=1.0)

    assert all(torch.isfinite(p).all() for p in model.parameters())


def _severity_federation(eyeq_dir, deepdrid_dir):
    base, clients = _federation(eyeq_dir, deepdrid_dir)
    return replace(base, severity_decision=True), [replace(c, severity_decision=True) for c in clients]


def _changed_heads(model, before):
    return {k.split(".")[1] for k, v in model.state_dict().items()
            if k.startswith("attr_heads.") and not torch.equal(v, before[k])}


def test_severity_decision_keeps_labelled_heads_with_their_annotators(eyeq_dir, deepdrid_dir, monkeypatch):
    base, clients = _severity_federation(eyeq_dir, deepdrid_dir)
    model = F.build_model_attr(base)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    labelled = {"clarity", "field", "artifact", "clarity_severe", "field_severe", "artifact_severe"}
    unlabelled = {"illumination", "contrast", "other",
                  "illumination_severe", "contrast_severe", "other_severe"}
    by_eyeq = {}
    real_local_train = F.local_train

    def recording_local_train(m, *args, **kwargs):
        start = {k: v.clone() for k, v in m.state_dict().items()}
        stats = real_local_train(m, *args, **kwargs)
        by_eyeq["heads"] = _changed_heads(m, start)
        return stats

    monkeypatch.setattr(F, "local_train", recording_local_train)
    metrics, _ = simulate.run_federation(base, clients, rounds=1, model=model)

    assert by_eyeq["heads"] == unlabelled
    assert _changed_heads(model, before) == labelled | unlabelled  # never focus
    assert all(p.requires_grad for p in model.parameters())
    assert "DeepDRiD/attr/clarity/mild_auroc" in metrics
    assert any(k.startswith("EyeQ/fidelity/fire_rate/other/") for k in metrics)


def test_severity_decision_without_attribute_clients_trains_every_cause(eyeq_dir, deepdrid_dir):
    base, clients = _severity_federation(eyeq_dir, deepdrid_dir)
    model = F.build_model_attr(base)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    simulate.run_federation(base, simulate.drop_attribute_clients(clients), rounds=1, model=model)
    assert _changed_heads(model, before) == set(model.attribute_names) - {"focus"}


def test_ddp_worker_leaves_labelled_heads_alone(eyeq_dir, deepdrid_dir):
    base, clients = _severity_federation(eyeq_dir, deepdrid_dir)
    cfg = replace(clients[0], fixed_heads=["clarity", "clarity_severe"])
    model = F.build_model_attr(cfg)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    train_ds = simulate._client_runtime(cfg)["train_ds"]

    mask = F._local_train_ddp(model, train_ds, cfg, proximal_mu=0.0, world_size=2)["mask"]

    trained = set(model.attribute_names) - {"focus", "clarity", "clarity_severe"}
    assert _changed_heads(model, before) == trained
    assert {k.split(".")[1] for k, on in mask.items() if on and k.startswith("attr_heads.")} == trained
