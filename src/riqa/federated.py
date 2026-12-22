"""Adapters that couple RIQA to the enerfl-benchmarking Flower app.

These functions deliberately do **not** import Flower, so ``riqa`` stays usable
without it (standalone training, tests). The benchmark's ``client.py`` /
``server.py`` call them from a thin ``is_riqa_run()`` branch, passing the
partition id, the per-round config, and the FedProx ``proximal_mu`` the
strategy injects.

Parameter (de)serialisation uses the same state_dict<->numpy convention as the
benchmark's ``task.get_model_params`` / ``set_model_params`` so FedAvg/FedProx
aggregation sees MCF-Net tensors in a stable order.
"""
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from . import transforms as T
from .config import RiqaConfig
from .data import iid_partition, load_split
from .engine import evaluate, train_one_epoch
from .metric import compute_metric
from .model import dense121_mcs


# --------------------------------------------------------------------------- #
# model + params
# --------------------------------------------------------------------------- #
def build_model(cfg: RiqaConfig) -> nn.Module:
    return dense121_mcs(n_class=cfg.n_classes, pretrained=cfg.pretrained)


def get_params(model: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_params(model: nn.Module, params: List[np.ndarray]) -> None:
    state_dict = model.state_dict()
    for (name, _), param in zip(state_dict.items(), params):
        state_dict[name] = torch.tensor(param)
    model.load_state_dict(state_dict)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def _class_weights(dataset, indices, n_class: int, device) -> Optional[torch.Tensor]:
    labels = np.array([int(np.argmax(np.asarray(dataset.labels[i]))) for i in indices])
    counts = np.bincount(labels, minlength=n_class).astype("float32")
    inv = counts.sum() / (counts + 1e-6)
    return torch.tensor(inv / inv.mean(), dtype=torch.float32, device=device)


def build_dataloaders(partition_id: int, num_partitions: int, cfg: RiqaConfig):
    """Return (trainloader, testloader) for one client, using official splits.

    Train = IID shard of the official train CSV (with augmentation); test = IID
    shard of the official test CSV (deterministic transforms). No re-division.
    """
    if not cfg.train_csv or not cfg.train_images_dir:
        raise ValueError("train_csv / train_images_dir unset (see EYEQ_* env or RiqaConfig)")

    train_full = load_split(
        cfg.train_csv,
        cfg.train_images_dir,
        transform1=T.train_transform1(cfg.crop_size),
        transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )
    train_idx = iid_partition(len(train_full), num_partitions, partition_id, seed=cfg.seed)
    trainloader = DataLoader(
        Subset(train_full, train_idx),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    testloader = None
    if cfg.test_csv and cfg.test_images_dir:
        test_full = load_split(
            cfg.test_csv,
            cfg.test_images_dir,
            transform1=T.eval_transform1(cfg.crop_size),
            transform2=T.tensor_transform2(),
            n_class=cfg.n_classes,
        )
        test_idx = iid_partition(len(test_full), num_partitions, partition_id, seed=cfg.seed)
        testloader = DataLoader(
            Subset(test_full, test_idx),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

    return trainloader, testloader


# --------------------------------------------------------------------------- #
# local train / evaluate (one FL round on one client)
# --------------------------------------------------------------------------- #
def make_optimizer(model: nn.Module, cfg: RiqaConfig):
    return torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=cfg.nesterov,
    )


def local_train(model, trainloader, cfg: RiqaConfig, device, proximal_mu: float = 0.0) -> Dict:
    """Run ``cfg.local_epochs`` of local training. Returns metrics dict."""
    model.to(device)
    if cfg.class_weighted:
        subset = trainloader.dataset
        base, indices = subset.dataset, subset.indices
        weights = _class_weights(base, indices, cfg.n_classes, device)
        criterion = nn.BCELoss(weight=weights, reduction="mean")
    else:
        criterion = nn.BCELoss(reduction="mean")

    optimizer = make_optimizer(model, cfg)
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None

    last_loss = 0.0
    for _ in range(max(cfg.local_epochs, 1)):
        last_loss = train_one_epoch(
            model, trainloader, optimizer, criterion, cfg.loss_w, device,
            proximal_mu=proximal_mu, global_params=global_params,
        )

    return {"train_loss": last_loss, "num-examples": len(trainloader.dataset)}


def local_evaluate(model, testloader, cfg: RiqaConfig, device) -> Dict:
    """Evaluate the fused head; return loss, accuracy, kappa and Usable-F1."""
    model.to(device)
    criterion = nn.BCELoss(reduction="mean")
    loss, pred_probs, gt = evaluate(model, testloader, criterion, cfg.loss_w, device)

    num = int(len(gt))
    out = {"num-examples": num, "test_logloss": float(loss)}
    if num > 0:
        accuracy = float((np.argmax(pred_probs, axis=1) == gt).mean())
        out["accuracy"] = accuracy
        # Richer RIQA metrics require all classes present in this shard.
        if len(np.unique(gt)) == cfg.n_classes:
            report = compute_metric(gt, pred_probs, target_names=cfg.label_idx)
            out["kappa"] = float(report["Kappa"])
            out["usable_f1"] = float(report["F1"][1].item())  # index 1 == Usable
    return out
