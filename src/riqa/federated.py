"""Adapters coupling RIQA to the enerfl-benchmarking Flower app.

These never import Flower, so ``riqa`` stays usable standalone and in tests; the
benchmark calls them from a thin ``is_riqa_run()`` branch. Params (de)serialise
with the same state_dict<->numpy convention as the benchmark's
``task.get_model_params`` / ``set_model_params``, so FedAvg/FedProx sees MCF-Net
tensors in a stable order.
"""
from dataclasses import replace
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset

from . import distributed as D
from . import transforms as T
from .aggregate import trained_param_mask
from .config import RiqaConfig
from .data import iid_partition, load_deepdrid, load_mshf, load_split
from .engine import evaluate, evaluate_attr, evaluate_fidelity, set_amp, train_one_epoch, train_one_epoch_attr
from .loss import quality_criterion
from .metric import compute_metric
from .model import dense121_mcs, dense121_mcs_attr, dense121_mcs_severity
from .repro import seed_worker, seeded_generator
from .taxonomy import ATTRIBUTES, DECISION_ATTRIBUTES, ORDINAL_DATASETS, attributes_for


def build_model(cfg: RiqaConfig) -> nn.Module:
    return dense121_mcs(n_class=cfg.n_classes, pretrained=cfg.pretrained)


def _general_worker_model(cfg: RiqaConfig) -> nn.Module:
    """What the DDP worker of a general client trains.

    The attribute heads only matter to it when they make the quality decision.
    """
    if cfg.severity_decision:
        return build_model_attr(replace(cfg, pretrained=False))
    return dense121_mcs(n_class=cfg.n_classes, pretrained=False)


def _set_trainable(model: nn.Module, heads: Sequence[str], trainable: bool) -> None:
    """Freeze or release attribute heads; gradients cross a frozen head to the backbone."""
    for name in heads:
        model.attr_heads[name].requires_grad_(trainable)


def get_params(model: nn.Module) -> List[np.ndarray]:
    return [val.cpu().numpy() for _, val in model.state_dict().items()]


def set_params(model: nn.Module, params: List[np.ndarray]) -> None:
    state_dict = model.state_dict()
    for (name, _), param in zip(state_dict.items(), params):
        state_dict[name] = torch.tensor(param)
    model.load_state_dict(state_dict)


def build_dataloaders(partition_id: int, num_partitions: int, cfg: RiqaConfig):
    """Return (trainloader, testloader) for one client from the official splits.

    IID shards of the official train/test CSVs (augmented / deterministic). No
    re-division.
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
        generator=seeded_generator(cfg.seed + partition_id),
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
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
            worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
        )

    return trainloader, testloader


def make_optimizer(model: nn.Module, cfg: RiqaConfig):
    return torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=cfg.nesterov,
    )


def _labels(dataset) -> List:
    if isinstance(dataset, Subset):
        labels = _labels(dataset.dataset)
        return [labels[i] for i in dataset.indices]
    return dataset.labels


def _make_criterion(subset, cfg: RiqaConfig, device):
    return quality_criterion(_labels(subset), cfg.class_weighted, device)


def local_train(model, trainloader, cfg: RiqaConfig, device, proximal_mu: float = 0.0) -> Dict:
    """Run ``cfg.local_epochs`` of local training; returns a metrics dict.

    With several GPUs visible and ``cfg.num_gpus != 1`` the round runs under DDP
    (:func:`_local_train_ddp`) and the trained weights are loaded back into
    ``model``; otherwise it is the single-device path.
    """
    world_size = D.effective_world_size(cfg.num_gpus)
    if world_size > 1:
        return _local_train_ddp(model, trainloader.dataset, cfg, proximal_mu, world_size)

    model.to(device)
    criterion = _make_criterion(trainloader.dataset, cfg, device)
    optimizer = make_optimizer(model, cfg)
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None

    last_loss = 0.0
    _set_trainable(model, cfg.fixed_heads, False)
    for _ in range(max(cfg.local_epochs, 1)):
        last_loss = train_one_epoch(
            model, trainloader, optimizer, criterion, cfg.loss_w, device,
            proximal_mu=proximal_mu, global_params=global_params,
            max_grad_norm=cfg.max_grad_norm,
        )
    _set_trainable(model, cfg.fixed_heads, True)  # the simulation reuses this model

    return {"train_loss": last_loss, "num-examples": len(trainloader.dataset)}


def _ddp_worker(rank, world_size, global_state, subset, cfg: RiqaConfig, proximal_mu: float):
    """One DDP rank of a local FL round (spawned by :func:`_local_train_ddp`).

    Builds MCF-Net from ``global_state``, shards ``subset`` with a
    ``DistributedSampler``, trains the local epochs, and returns the trained CPU
    state_dict plus reduced loss on rank 0.
    """
    device = D.local_device()
    set_amp(cfg.amp)  # the spawned process starts in full precision
    model = _general_worker_model(cfg).to(device)
    set_params(model, global_state)
    _set_trainable(model, cfg.fixed_heads, False)
    global_params = (
        [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None
    )
    ddp_model = DDP(
        model,
        device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=cfg.ddp_find_unused,
    )
    sampler = DistributedSampler(subset, num_replicas=world_size, rank=rank, shuffle=True, seed=cfg.seed)
    loader = DataLoader(
        subset, batch_size=cfg.batch_size, sampler=sampler, drop_last=True,
        num_workers=cfg.num_workers, pin_memory=(device.type == "cuda"),
    )
    criterion = _make_criterion(subset, cfg, device)
    optimizer = make_optimizer(ddp_model, cfg)

    last_loss = 0.0
    for epoch in range(max(cfg.local_epochs, 1)):
        sampler.set_epoch(epoch)
        last_loss = train_one_epoch(
            ddp_model, loader, optimizer, criterion, cfg.loss_w, device,
            proximal_mu=proximal_mu, global_params=global_params,
            max_grad_norm=cfg.max_grad_norm,
        )
    last_loss = D.reduce_mean(last_loss, device)
    if rank == 0:
        D.log_gpu_memory(f"eyeq ddp rank{rank}")
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return {"state_dict": state, "train_loss": last_loss, "mask": trained_param_mask(model)}
    return None


def _local_train_ddp(model, subset, cfg: RiqaConfig, proximal_mu: float, world_size: int) -> Dict:
    global_state = get_params(model)  # numpy arrays, picklable for the spawn
    result = D.ddp_spawn(world_size, _ddp_worker, (global_state, subset, cfg, proximal_mu))
    if result is None:
        raise RuntimeError("DDP local training returned no result from rank 0")
    # The general DDP worker returns only the general heads; attribute heads stay
    # at their incoming global values, which masked aggregation expects.
    model.load_state_dict(result["state_dict"], strict=False)
    # The gradients that say which parameters this client trained live in the spawned
    # worker, not here, so the mask travels back with the result. Any parameter the
    # worker did not name (the attribute heads it may not carry, or never trains) stays
    # masked out.
    worker_mask = result["mask"]
    mask = {name: worker_mask.get(name, False)
            for name, _ in model.named_parameters(remove_duplicate=False)}
    return {"train_loss": float(result["train_loss"]), "num-examples": len(subset), "mask": mask}


def local_evaluate(model, testloader, cfg: RiqaConfig, device, attributes: Sequence[str] = ()) -> Dict:
    """Evaluate the fused head; return loss, accuracy, kappa, Usable-F1 and recalls.

    ``attributes`` names the attribute heads the federation trains; when given, the
    decision-explanation consistency over those heads is reported too.
    """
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
            recalls = report["Sensitivity"].ravel()
            out["balanced_accuracy"] = float(recalls.mean())
            out.update({f"recall/{name.lower()}": float(r) for name, r in zip(cfg.label_idx, recalls)})
    out.update(evaluate_fidelity(model, testloader, device, attributes))
    return out


def build_model_attr(cfg: RiqaConfig) -> nn.Module:
    """The shared federated model: MCF-Net with all canonical attribute heads.

    Every client trains this one architecture (so FedAvg sees a stable parameter
    vector) but updates only the heads it has labels for; masked aggregation
    reconciles the rest on the server.
    """
    if cfg.severity_decision:
        return dense121_mcs_severity(
            n_class=cfg.n_classes, attributes=ATTRIBUTES, causes=DECISION_ATTRIBUTES,
            pretrained=cfg.pretrained)
    return dense121_mcs_attr(
        n_class=cfg.n_classes, attributes=ATTRIBUTES, pretrained=cfg.pretrained)


def _load_attr_dataset(labels_path: str, images_dir: str, cfg: RiqaConfig, train: bool):
    transform1 = T.train_transform1(cfg.crop_size) if train else T.eval_transform1(cfg.crop_size)
    transform2 = T.tensor_transform2()
    if cfg.dataset == "DeepDRiD":
        return load_deepdrid(labels_path, images_dir, transform1=transform1, transform2=transform2)
    if cfg.dataset == "MSHF":
        return load_mshf(labels_path, images_dir, transform1=transform1, transform2=transform2)
    raise ValueError(f"no attribute loader for dataset {cfg.dataset!r}")


def build_attr_dataloaders(partition_id: int, num_partitions: int, cfg: RiqaConfig):
    """Return (trainloader, testloader) for one attribute client, IID-partitioned."""
    if not cfg.attr_train_labels or not cfg.attr_train_images_dir:
        raise ValueError("attr_train_labels / attr_train_images_dir unset (see ATTR_* env)")

    train_full = _load_attr_dataset(cfg.attr_train_labels, cfg.attr_train_images_dir, cfg, train=True)
    train_idx = iid_partition(len(train_full), num_partitions, partition_id, seed=cfg.seed)
    trainloader = DataLoader(
        Subset(train_full, train_idx),
        batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=True,
        generator=seeded_generator(cfg.seed + partition_id),
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
    )

    testloader = None
    if cfg.attr_test_labels and cfg.attr_test_images_dir:
        test_full = _load_attr_dataset(cfg.attr_test_labels, cfg.attr_test_images_dir, cfg, train=False)
        test_idx = iid_partition(len(test_full), num_partitions, partition_id, seed=cfg.seed)
        testloader = DataLoader(
            Subset(test_full, test_idx),
            batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True,
            worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
        )

    return trainloader, testloader


def _shared_params(model: nn.Module) -> List[nn.Parameter]:
    return [p for name, p in model.named_parameters() if not name.startswith("attr_heads.")]


def make_attr_optimizer(model: nn.Module, cfg: RiqaConfig):
    """The client optimiser with the shared parameters' lr scaled by ``attr_backbone_lr_scale``."""
    optimizer = make_optimizer(model, cfg)
    optimizer.param_groups[0]["params"] = list(model.attr_heads.parameters())
    optimizer.add_param_group(
        {"params": _shared_params(model), "lr": cfg.lr * cfg.attr_backbone_lr_scale})
    return optimizer


def local_train_attr(model, trainloader, cfg: RiqaConfig, device, proximal_mu: float = 0.0) -> Dict:
    """Run ``cfg.local_epochs`` of attribute-head training for this client's dataset.

    With ``cfg.attr_backbone_lr_scale == 0`` only the attribute heads train, and the
    returned mask withholds the frozen weights and BN statistics from aggregation:
    averaging in their stale values would pull the quality clients' update back.
    """
    model.to(device)
    present = attributes_for(cfg.dataset)
    optimizer = make_attr_optimizer(model, cfg)
    global_params = [p.detach().clone() for p in model.parameters()] if proximal_mu > 0 else None
    frozen = cfg.attr_backbone_lr_scale == 0
    shared = _shared_params(model)

    last_loss = 0.0
    try:
        for p in shared:
            p.requires_grad_(not frozen)
        for _ in range(max(cfg.local_epochs, 1)):
            last_loss = train_one_epoch_attr(
                model, trainloader, optimizer, device, present,
                proximal_mu=proximal_mu, global_params=global_params,
                max_grad_norm=cfg.max_grad_norm, freeze_bn=frozen,
                severity=cfg.severity_decision, graded=cfg.dataset in ORDINAL_DATASETS,
            )
    finally:
        for p in shared:  # the simulation reuses this model for the quality client
            p.requires_grad_(True)

    mask = trained_param_mask(model)
    if frozen:
        mask.update({name: False for name, _ in model.named_buffers(remove_duplicate=False)})
    return {"train_loss": last_loss, "num-examples": len(trainloader.dataset), "mask": mask}


def local_evaluate_attr(model, testloader, cfg: RiqaConfig, device) -> Dict:
    """Per-attribute accuracy / F1 for this client's annotated attributes."""
    model.to(device)
    graded = cfg.severity_decision and cfg.dataset in ORDINAL_DATASETS
    out = evaluate_attr(model, testloader, device, attributes_for(cfg.dataset), graded=graded)
    out["num-examples"] = len(testloader.dataset)
    return out
