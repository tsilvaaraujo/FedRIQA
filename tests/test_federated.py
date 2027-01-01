import numpy as np
import torch

from riqa import federated as fed


def test_build_dataloaders_partitions_official_train(cfg):
    train0, test0 = fed.build_dataloaders(0, 2, cfg)
    train1, _ = fed.build_dataloaders(1, 2, cfg)
    # 12 official train images split IID across 2 clients (6 + 6), nothing lost.
    assert len(train0.dataset) + len(train1.dataset) == 12
    assert test0 is not None and len(test0.dataset) > 0


def test_params_roundtrip(cfg):
    model = fed.build_model(cfg)
    params = fed.get_params(model)
    # perturb, then restore
    reference = [p.copy() for p in params]
    bumped = [p + 1.0 for p in params]
    fed.set_params(model, bumped)
    fed.set_params(model, reference)
    restored = fed.get_params(model)
    for a, b in zip(reference, restored):
        assert np.allclose(a, b)


def test_local_train_and_evaluate_run(cfg):
    device = torch.device("cpu")
    model = fed.build_model(cfg)
    train_loader, test_loader = fed.build_dataloaders(0, 2, cfg)

    stats = fed.local_train(model, train_loader, cfg, device, proximal_mu=0.0)
    assert stats["num-examples"] == len(train_loader.dataset)
    assert np.isfinite(stats["train_loss"])

    ev = fed.local_evaluate(model, test_loader, cfg, device)
    assert ev["num-examples"] == len(test_loader.dataset)
    assert np.isfinite(ev["test_logloss"])
    assert 0.0 <= ev.get("accuracy", 0.0) <= 1.0


def test_local_train_fedprox_term_runs(cfg):
    device = torch.device("cpu")
    model = fed.build_model(cfg)
    train_loader, _ = fed.build_dataloaders(0, 2, cfg)
    stats = fed.local_train(model, train_loader, cfg, device, proximal_mu=0.1)
    assert np.isfinite(stats["train_loss"])


def test_class_weighted_training_and_per_class_recall(cfg):
    cfg.class_weighted = True
    model = fed.build_model(cfg)
    train_loader, _ = fed.build_dataloaders(0, 1, cfg)
    assert np.isfinite(fed.local_train(model, train_loader, cfg, "cpu")["train_loss"])

    ev = fed.local_evaluate(model, train_loader, cfg, "cpu")
    recalls = [ev[f"recall/{name}"] for name in ("good", "usable", "reject")]
    assert np.isclose(ev["balanced_accuracy"], np.mean(recalls))
