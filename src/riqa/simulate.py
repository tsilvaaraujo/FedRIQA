"""Self-contained federated training for RIQA (no Flower, single process).

Reproduces the FedAvg / FedProx results from this repository alone: it partitions
one dataset IID across ``num_clients`` virtual clients, runs local training with
the same adapters the benchmark uses, aggregates with masked :func:`riqa.aggregate.fedavg`,
and evaluates the global model each round. Deterministic for a given ``--seed``.

    python -m riqa.simulate --rounds 10 --clients 4 --algo fedprox \
                            --train-csv ... --train-images-dir ... \
                            --test-csv  ... --test-images-dir  ...

With ``--federation FILE`` it instead runs the heterogeneous experiment: one
dataset per client (EyeQ the general head, each attribute client its annotated
heads) training a shared attribute model, aggregated head by head over just the
clients that label each head.

The enerfl-benchmarking coupling adds energy profiling on top; the FL maths here
is the shared source of truth.
"""
import argparse
import copy
import json
import math
import os
import time
from collections import OrderedDict
from dataclasses import fields, replace
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from . import engine
from . import explain
from . import federated as fed
from . import transforms as T
from .aggregate import ServerOptimizer, aggregate_delta, fedavg, trained_param_mask
from .distributed import configure_miopen, log_gpu_memory
from .config import RiqaConfig
from .energy import measure_energy
from .data import iid_partition, load_split, patient_split
from .repro import seed_everything, seed_worker, seeded_generator, write_run_record
from .taxonomy import annotated_attributes, attributes_for, supervised_heads


def _is_attr(cfg: RiqaConfig) -> bool:
    return cfg.dataset != "EyeQ"


def drop_attribute_clients(client_cfgs):
    """Keep only the general (quality) clients: the no-attribute arm of the Q4 ablation.

    The attribute sites carry only attribute supervision, so removing them trains the
    general head alone; the gain the full federation shows over this is attributable
    to the attribute mechanism.
    """
    return [c for c in client_cfgs if not _is_attr(c)]


def _load_train(cfg: RiqaConfig):
    if _is_attr(cfg):
        return fed._load_attr_dataset(cfg.attr_train_labels, cfg.attr_train_images_dir, cfg, train=True)
    return load_split(
        cfg.train_csv, cfg.train_images_dir,
        transform1=T.train_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )


def _load_test(cfg: RiqaConfig):
    if _is_attr(cfg):
        if not (cfg.attr_test_labels and cfg.attr_test_images_dir):
            return None
        return fed._load_attr_dataset(cfg.attr_test_labels, cfg.attr_test_images_dir, cfg, train=False)
    if not (cfg.test_csv and cfg.test_images_dir):
        return None
    return load_split(
        cfg.test_csv, cfg.test_images_dir,
        transform1=T.eval_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )


def _load_train_eval(cfg: RiqaConfig):
    """The training split read with evaluation transforms, for the held-out validation rows."""
    if _is_attr(cfg):
        return fed._load_attr_dataset(cfg.attr_train_labels, cfg.attr_train_images_dir, cfg, train=False)
    return load_split(
        cfg.train_csv, cfg.train_images_dir,
        transform1=T.eval_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )


def _stratify_labels(train_ds):
    """Per-row quality class for a general split, or None for an attribute split."""
    labels = getattr(train_ds, "labels", None)
    if labels is None:
        return None
    return [int(np.argmax(np.asarray(label))) for label in labels]


def _split_train_val(cfg: RiqaConfig):
    """Split a client's training data into (train subset, held-out validation subset).

    The validation patients come out of the client's own training data, never the
    official test set, so per-round metrics never touch test. The train subset
    keeps training transforms; the validation subset uses evaluation transforms.
    Returns ``(train_subset, None)`` when ``val_frac`` holds nothing out.
    """
    train_full = _load_train(cfg)
    train_idx, val_idx = patient_split(
        train_full.image_names, cfg.val_frac, cfg.seed, stratify=_stratify_labels(train_full))
    train_ds = Subset(train_full, train_idx)
    if len(val_idx) == 0:
        return train_ds, None
    return train_ds, Subset(_load_train_eval(cfg), val_idx)


def _train_pool_and_val(cfg: RiqaConfig):
    """(training pool to shard across clients, held-out validation loader or None).

    The single-dataset counterpart of :func:`_split_train_val`: the validation
    rows come out of the training data, leaving the official test set for the
    final evaluation only.
    """
    train_ds, val_ds = _split_train_val(cfg)
    val_loader = _loader(val_ds, cfg, shuffle=False, seed=cfg.seed) if val_ds is not None else None
    return train_ds, val_loader


def _client_bn_stats(model, mask) -> dict:
    """The BN running statistics ``model`` holds, empty for a client that withheld them."""
    state = model.state_dict()
    return {name: state[name].detach().cpu().clone()
            for name, _ in model.named_buffers(remove_duplicate=False) if mask.get(name, True)}


def _personalised(model, scratch, bn_stats: dict):
    """``model`` as a client sees it: loaded into ``scratch`` with the client's BN statistics."""
    if not bn_stats:
        return model
    scratch.load_state_dict({**model.state_dict(), **bn_stats})
    return scratch


def _evaluate_clients(clients, loader_key: str, model, device, rnd: int, scratch=None) -> dict:
    """Evaluate every client's ``loader_key`` loader and prefix each metric with its dataset.

    Given a ``scratch`` model, each client is evaluated with its own BN statistics.
    """
    metrics = {"round": rnd}
    for client in clients:
        loader = client[loader_key]
        if loader is None:
            continue
        seen = model if scratch is None else _personalised(model, scratch, client["bn_stats"])
        for k, v in client["local_eval"](seen, loader, client["cfg"], device).items():
            metrics[f"{client['cfg'].dataset}/{k}"] = v
    return metrics


def _loader(subset, cfg: RiqaConfig, shuffle: bool, seed: int, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        subset, batch_size=cfg.batch_size, shuffle=shuffle, drop_last=drop_last,
        num_workers=cfg.num_workers, pin_memory=torch.cuda.is_available(),
        generator=seeded_generator(seed) if shuffle else None,
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
    )


def _snapshot(model) -> "OrderedDict[str, torch.Tensor]":
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in model.state_dict().items())


def _save_checkpoint(model, path: str, client_bn_stats=()) -> None:
    """Save the global model and each client's BN statistics, in federation order."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model": model.state_dict(), "client_bn_stats": list(client_bn_stats)}, path)


_SERVER_METHODS = {"fedavgm": "momentum", "fedadam": "adam"}


def make_aggregator(algo: str, cfg: RiqaConfig, policy: str = "proportional", masked: bool = True):
    """Map an ``--algo`` name to an aggregation callable ``(updates, base) -> params``.

    ``fedavg`` / ``fedprox`` share the masked weighted average (they differ only in
    local training); ``fedavgm`` / ``fedadam`` wrap a stateful
    :class:`ServerOptimizer` over the masked pseudo-gradient. ``policy`` and
    ``masked`` select the weighting and the masked/unmasked ablation.
    """
    if algo in ("fedavg", "fedprox"):
        return lambda updates, base: fedavg(updates, base, policy=policy, masked=masked)
    opt = ServerOptimizer(
        method=_SERVER_METHODS[algo], lr=cfg.server_lr, momentum=cfg.server_momentum,
        beta1=cfg.server_beta1, beta2=cfg.server_beta2, tau=cfg.server_tau,
    )
    return lambda updates, base: opt.apply(
        base, aggregate_delta(updates, base, policy=policy, masked=masked))


def round_lr(cfg: RiqaConfig, rnd: int, rounds: int) -> float:
    """Local learning rate for round ``rnd`` (0-indexed) of ``rounds``.

    ``cfg.round_schedule`` of ``none`` keeps ``cfg.lr`` flat; ``cosine`` warms up
    linearly for ``cfg.round_warmup`` rounds, then decays toward zero.
    """
    if cfg.round_schedule == "none":
        return cfg.lr
    warmup = max(cfg.round_warmup, 0)
    if rnd < warmup:
        return cfg.lr * (rnd + 1) / warmup
    if cfg.round_schedule == "cosine":
        progress = (rnd - warmup) / max(1, rounds - warmup)
        return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f"unknown round_schedule {cfg.round_schedule!r}; known: none, cosine")


def run(cfg: RiqaConfig, num_clients: int, rounds: int, proximal_mu: float = 0.0, aggregator=None,
        checkpoint: str = None):
    """Run ``rounds`` of federated training; returns the final-round metrics.

    ``checkpoint`` is where to save the final global model.
    """
    seed_everything(cfg.seed)
    engine.set_amp(cfg.amp)
    if aggregator is None:
        aggregator = lambda updates, base: fedavg(updates, base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attr = _is_attr(cfg)
    global_model = (fed.build_model_attr(cfg) if attr else fed.build_model(cfg)).to(device)
    local_model = copy.deepcopy(global_model)

    train_pool, val_loader = _train_pool_and_val(cfg)
    shards = [
        Subset(train_pool, iid_partition(len(train_pool), num_clients, cid, seed=cfg.seed))
        for cid in range(num_clients)
    ]
    test_full = _load_test(cfg)
    test_loader = _loader(test_full, cfg, shuffle=False, seed=cfg.seed) if test_full is not None else None

    local_train = fed.local_train_attr if attr else fed.local_train
    local_eval = fed.local_evaluate_attr if attr else fed.local_evaluate

    history = []
    for rnd in range(rounds):
        base = _snapshot(global_model)
        round_cfg = replace(cfg, lr=round_lr(cfg, rnd, rounds))
        updates = []
        for cid, shard in enumerate(shards):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(shard, cfg, shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            stats = local_train(local_model, loader, round_cfg, device, proximal_mu=proximal_mu)
            updates.append({
                "params": _snapshot(local_model),
                "num_examples": stats["num-examples"],
                "domain": cfg.dataset,
                "num_steps": max(cfg.local_epochs, 1) * len(loader),
                "mask": stats.get("mask") or trained_param_mask(local_model),
                "train_loss": stats.get("train_loss"),
            })

        aggregated = aggregator(updates, base)
        global_model.load_state_dict(aggregated)

        val_metrics = {"round": rnd + 1, "train_loss": updates[-1].get("train_loss", None)}
        if val_loader is not None:
            val_metrics.update(local_eval(global_model, val_loader, cfg, device))
        _log_round(val_metrics, attr)
        history.append(val_metrics)

    if checkpoint:
        _save_checkpoint(global_model, checkpoint)
    test_metrics = {"round": rounds}
    if test_loader is not None:
        test_metrics.update(local_eval(global_model, test_loader, cfg, device))
    return test_metrics, history


def load_federation(path: str, base_cfg: RiqaConfig):
    """Build one :class:`RiqaConfig` per client from a JSON federation file.

    Each entry overrides ``base_cfg`` with a ``dataset`` and its data paths, so the
    clients share hyperparameters but carry their own dataset. This is the
    heterogeneous experiment: one dataset per client, not a dataset partitioned.
    """
    valid = {f.name for f in fields(base_cfg)}
    with open(path, encoding="utf-8") as fh:
        specs = json.load(fh)
    if not isinstance(specs, list) or not specs:
        raise ValueError("federation file must be a non-empty JSON list of client specs")
    clients = []
    for i, spec in enumerate(specs):
        unknown = set(spec) - valid
        if unknown:
            raise ValueError(f"client {i}: unknown field(s) {sorted(unknown)}")
        if "dataset" not in spec:
            raise ValueError(f"client {i}: missing 'dataset'")
        clients.append(replace(base_cfg, **spec))
    return clients


def _carve_train_val_test(cfg: RiqaConfig):
    """Train/val/test for a client with no official test split.

    Holds out a deterministic, disjoint ``test_frac`` slice from the client's own
    labelled set, then splits the rest into train and validation, so a dataset
    that ships a single file (e.g. MSHF) still reports final test metrics without
    ever testing on data it trained on.
    """
    train_full = _load_train(cfg)
    eval_full = _load_train_eval(cfg)
    strat = _stratify_labels(train_full)
    names = train_full.image_names
    keep_idx, test_idx = patient_split(names, cfg.test_frac, cfg.seed, stratify=strat)
    keep_strat = [strat[i] for i in keep_idx] if strat is not None else None
    sub_train, sub_val = patient_split([names[i] for i in keep_idx], cfg.val_frac, cfg.seed, stratify=keep_strat)
    train_ds = Subset(train_full, keep_idx[sub_train].tolist())
    val_ds = Subset(eval_full, keep_idx[sub_val].tolist()) if len(sub_val) else None
    test_ds = Subset(eval_full, test_idx.tolist()) if len(test_idx) else None
    return train_ds, val_ds, test_ds


def _client_runtime(client_cfg: RiqaConfig, annotated=()):
    attr = _is_attr(client_cfg)
    test_full = _load_test(client_cfg)
    if test_full is not None:
        train_ds, val_ds = _split_train_val(client_cfg)
        test_ds = test_full
    else:
        train_ds, val_ds, test_ds = _carve_train_val_test(client_cfg)
    if attr:
        batch_loss = engine.attr_batch_loss(attributes_for(client_cfg.dataset))
    else:
        batch_loss = engine.general_batch_loss(client_cfg.loss_w, nn.BCELoss(reduction="mean"))
    return {
        "cfg": client_cfg,
        "train_ds": train_ds,
        "val_loader": _loader(val_ds, client_cfg, shuffle=False, seed=client_cfg.seed)
        if val_ds is not None else None,
        "test_loader": _loader(test_ds, client_cfg, shuffle=False, seed=client_cfg.seed)
        if test_ds is not None else None,
        "local_train": fed.local_train_attr if attr else fed.local_train,
        "local_eval": fed.local_evaluate_attr if attr
        else partial(fed.local_evaluate, attributes=annotated),
        "batch_loss": batch_loss,
        "bn_stats": {},
    }


def run_federation(cfg: RiqaConfig, client_cfgs, rounds: int, proximal_mu: float = 0.0,
                   aggregator=None, model=None, checkpoint: str = None):
    """Federated training with one dataset per client on a shared attribute model.

    Every client trains the same ``dense121_mcs_attr`` but only the heads it has
    labels for (EyeQ the general head, each attribute client its annotated heads),
    so masked aggregation combines each head over just its annotators and the
    backbone over all. Returns the final-round metrics, keyed by dataset.
    ``checkpoint`` is where to save the final global model, so a metric can be
    recomputed later without retraining.

    With ``cfg.local_bn_stats`` every client is evaluated with its own BN statistics.
    They do not influence training, so the same model is also tested with the
    aggregated statistics, reported under ``shared_bn/``: one run yields both arms.

    With ``cfg.severity_decision`` the quality label also supervises the attribute heads.
    Heads some client has labels for keep the meaning those labels give them: the
    general client trains the backbone through them but leaves the heads alone, and
    itself trains only the ones nobody labels.
    """
    seed_everything(cfg.seed)
    engine.set_amp(cfg.amp)
    if aggregator is None:
        aggregator = lambda updates, base: fedavg(updates, base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_model = (model if model is not None else fed.build_model_attr(cfg)).to(device)
    local_model = copy.deepcopy(global_model)
    datasets = [cc.dataset for cc in client_cfgs]
    annotated = annotated_attributes(datasets)
    if cfg.severity_decision:
        labelled = supervised_heads(datasets)
        client_cfgs = [cc if _is_attr(cc) else replace(cc, fixed_heads=labelled) for cc in client_cfgs]
    clients = [_client_runtime(cc, annotated) for cc in client_cfgs]
    num_clients = len(clients)

    history = []
    for rnd in range(rounds):
        round_start = time.perf_counter()
        base = _snapshot(global_model)
        lr_r = round_lr(cfg, rnd, rounds)
        updates = []
        for cid, client in enumerate(clients):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(client["train_ds"], client["cfg"], shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            stats = client["local_train"](local_model, loader, replace(client["cfg"], lr=lr_r), device,
                                          proximal_mu=proximal_mu)
            mask = stats.get("mask") or trained_param_mask(local_model)
            if cfg.local_bn_stats:
                client["bn_stats"] = _client_bn_stats(local_model, mask)
            updates.append({
                "params": _snapshot(local_model),
                "num_examples": stats["num-examples"],
                "domain": client["cfg"].dataset,
                "num_steps": max(client["cfg"].local_epochs, 1) * len(loader),
                "mask": mask,
                "train_loss": stats.get("train_loss"),
            })

        global_model.load_state_dict(aggregator(updates, base))

        val_metrics = _evaluate_clients(clients, "val_loader", global_model, device, rnd + 1,
                                        scratch=local_model)
        _log_federation(val_metrics, f"round {rnd + 1} (val)", datasets)
        log_gpu_memory(f"main round {rnd + 1}")
        print(f"[time] round {rnd + 1}: {time.perf_counter() - round_start:.0f}s", flush=True)
        history.append(val_metrics)

    if checkpoint:
        _save_checkpoint(global_model, checkpoint, [c["bn_stats"] for c in clients])
    test_metrics = _evaluate_clients(clients, "test_loader", global_model, device, rounds,
                                     scratch=local_model)
    _log_federation(test_metrics, "final (test)", datasets)
    if cfg.local_bn_stats:
        shared = _evaluate_clients(clients, "test_loader", global_model, device, rounds)
        _log_federation(shared, "final (test, shared BN statistics)", datasets)
        test_metrics.update({f"shared_bn/{k}": v for k, v in shared.items() if k != "round"})
    return test_metrics, history


def _log_federation(metrics: dict, label: str, datasets) -> None:
    parts = []
    for d in datasets:
        if f"{d}/kappa" in metrics:
            parts.append(f"{d} kappa={metrics[f'{d}/kappa']:.4f} "
                         f"usable_f1={metrics[f'{d}/usable_f1']:.4f} "
                         f"bacc={metrics[f'{d}/balanced_accuracy']:.4f}")
        elif f"{d}/attr/macro_f1" in metrics:
            parts.append(f"{d} macro_f1={metrics[f'{d}/attr/macro_f1']:.4f}")
    tail = " | ".join(parts) if parts else "no eval sets"
    print(f"[federation] {label} | {tail}", flush=True)


def _log_round(metrics: dict, attr: bool) -> None:
    head = f"round {metrics['round']}"
    if attr:
        macro = metrics.get("attr/macro_f1")
        tail = f"macro_f1={macro:.4f}" if macro is not None else "no test set"
    else:
        kappa = metrics.get("kappa")
        tail = f"kappa={kappa:.4f}" if kappa is not None else "no test set"
    print(f"[simulate] {head} | {tail}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Self-contained federated RIQA (FedAvg / FedProx)")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--algo", default="fedavg", choices=[
        "fedavg", "fedprox", "fedavgm", "fedadam",
    ])
    p.add_argument("--proximal-mu", type=float, default=0.1)
    p.add_argument("--server-lr", type=float, default=1.0)
    p.add_argument("--server-momentum", type=float, default=0.9)
    p.add_argument("--server-beta1", type=float, default=0.9)
    p.add_argument("--server-beta2", type=float, default=0.99)
    p.add_argument("--server-tau", type=float, default=1e-3)
    p.add_argument("--dataset", default="EyeQ")
    p.add_argument("--federation", default=None,
                   help="JSON file, one entry per client (dataset + paths); the heterogeneous run")
    p.add_argument("--ablation", choices=["none", "no-attr", "unmasked"], default="none",
                   help="no-attr drops the attribute clients; unmasked averages every head "
                        "over every client instead of only its annotators")
    p.add_argument("--weighting", choices=["proportional", "domain-balanced"], default="proportional",
                   help="proportional weights clients by sample count; domain-balanced gives "
                        "each dataset equal weight regardless of its size")
    p.add_argument("--attr-backbone-lr-scale", type=float, default=RiqaConfig.attr_backbone_lr_scale,
                   help="local lr multiplier for the shared backbone on attribute clients; "
                        "0 freezes it there, so only the quality clients train it")
    p.add_argument("--severity-decision", action="store_true",
                   help="decide Good / Usable / Reject from the severity of the attribute problems "
                        "(none / mild / severe) instead of a black-box head (heterogeneous runs only)")
    p.add_argument("--local-bn-stats", action="store_true",
                   help="evaluate each client with its own BN running statistics; the final test "
                        "also reports the aggregated ones under shared_bn/ (heterogeneous runs only)")
    p.add_argument("--round-schedule", choices=["none", "cosine"], default="none",
                   help="decay the local learning rate across rounds (none keeps it flat)")
    p.add_argument("--round-warmup", type=int, default=0,
                   help="linear warmup rounds before the round schedule decays")
    p.add_argument("--class-weighted", dest="class_weighted", action="store_true",
                   help="weight each image in the quality loss by its class's inverse training frequency")
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-gpus", type=int, default=0,
                   help="GPUs per client for the general head's local DDP (0 = all visible).")
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--train-csv", default=None)
    p.add_argument("--train-images-dir", default=None)
    p.add_argument("--test-csv", default=None)
    p.add_argument("--test-images-dir", default=None)
    p.add_argument("--val-frac", type=float, default=RiqaConfig.val_frac,
                   help="fraction of each client's training data held out for per-round validation")
    p.add_argument("--amp", dest="amp", action="store_true",
                   help="enable bf16 autocast over the forward passes (GPU only)")
    p.add_argument("--record", default=None, help="write a JSON run record to this path, and the final model next to it (.pth)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_miopen("main")
    cfg = RiqaConfig(
        dataset=args.dataset, pretrained=args.pretrained, lr=args.lr,
        batch_size=args.batch_size, local_epochs=args.local_epochs, seed=args.seed,
        num_gpus=args.num_gpus, val_frac=args.val_frac, amp=args.amp,
        class_weighted=args.class_weighted,
        attr_backbone_lr_scale=args.attr_backbone_lr_scale,
        local_bn_stats=args.local_bn_stats, severity_decision=args.severity_decision,
        round_schedule=args.round_schedule, round_warmup=args.round_warmup,
        server_lr=args.server_lr, server_momentum=args.server_momentum,
        server_beta1=args.server_beta1, server_beta2=args.server_beta2, server_tau=args.server_tau,
        train_csv=args.train_csv, test_csv=args.test_csv,
        train_images_dir=args.train_images_dir, test_images_dir=args.test_images_dir,
    )
    masked = args.ablation != "unmasked"
    policy = args.weighting.replace("-", "_")
    checkpoint = os.path.splitext(args.record)[0] + ".pth" if args.record else None
    energy_dir = os.path.splitext(args.record)[0] + "_energy" if args.record else "."
    with measure_energy(energy_dir) as energy_result:
        if args.federation:
            client_cfgs = load_federation(args.federation, cfg)
            if args.ablation == "no-attr":
                client_cfgs = drop_attribute_clients(client_cfgs)
                if not client_cfgs:
                    raise SystemExit("--ablation no-attr left no general client in the federation")
            proximal_mu = args.proximal_mu if args.algo == "fedprox" else 0.0
            aggregator = make_aggregator(args.algo, cfg, policy=policy, masked=masked)
            metrics, history = run_federation(cfg, client_cfgs, rounds=args.rounds,
                                              proximal_mu=proximal_mu, aggregator=aggregator,
                                              checkpoint=checkpoint)
            datasets = [c.dataset for c in client_cfgs]
            extra = {"algo": args.algo, "datasets": datasets,
                     "annotated_attributes": annotated_attributes(datasets),
                     "ablation": args.ablation, "weighting": args.weighting}
        else:
            proximal_mu = args.proximal_mu if args.algo == "fedprox" else 0.0
            aggregator = make_aggregator(args.algo, cfg, policy=policy, masked=masked)
            metrics, history = run(cfg, num_clients=args.clients, rounds=args.rounds,
                                   proximal_mu=proximal_mu, aggregator=aggregator,
                                   checkpoint=checkpoint)
            extra = {"algo": args.algo, "clients": args.clients,
                     "ablation": args.ablation, "weighting": args.weighting}
    extra["val_history"] = history
    if energy_result:
        extra["energy"] = energy_result
    if args.record:
        write_run_record(args.record, cfg, metrics, extra=extra)
    for table in (explain.format_attribute_table(metrics), explain.format_fire_rate_table(metrics)):
        if table:
            print(table, flush=True)
    return metrics


if __name__ == "__main__":
    main()
