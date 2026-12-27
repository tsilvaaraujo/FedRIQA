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
import time
from collections import OrderedDict
from dataclasses import fields, replace

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from . import engine
from . import explain
from . import federated as fed
from . import transforms as T
from .aggregate import ServerOptimizer, aggregate_delta, fedavg, fednova, trained_param_mask
from .distributed import configure_miopen, log_gpu_memory
from .config import RiqaConfig
from .data import iid_partition, load_split, train_val_split
from .repro import seed_everything, seed_worker, seeded_generator, write_run_record
from .taxonomy import attributes_for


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

    The validation rows come out of the client's own training data, never the
    official test set, so per-round metrics never touch test. The train subset
    keeps training transforms; the validation subset uses evaluation transforms.
    Returns ``(train_subset, None)`` when ``val_frac`` holds nothing out.
    """
    train_full = _load_train(cfg)
    train_idx, val_idx = train_val_split(
        len(train_full), cfg.val_frac, cfg.seed, stratify=_stratify_labels(train_full))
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


def _evaluate_clients(clients, loader_key: str, model, device, rnd: int) -> dict:
    """Evaluate every client's ``loader_key`` loader and prefix each metric with its dataset."""
    metrics = {"round": rnd}
    for client in clients:
        loader = client[loader_key]
        if loader is None:
            continue
        for k, v in client["local_eval"](model, loader, client["cfg"], device).items():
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


_SERVER_METHODS = {"fedavgm": "momentum", "fedadam": "adam", "fedyogi": "yogi", "fedadagrad": "adagrad"}


def make_aggregator(algo: str, cfg: RiqaConfig):
    """Map an ``--algo`` name to an aggregation callable ``(updates, base) -> params``.

    ``fedavg`` / ``fedprox`` share the masked weighted average (they differ only in
    local training); ``fednova`` normalises by local steps; the rest wrap a stateful
    :class:`ServerOptimizer` over the masked pseudo-gradient.
    """
    if algo in ("fedavg", "fedprox"):
        return lambda updates, base: fedavg(updates, base)
    if algo == "fednova":
        return lambda updates, base: fednova(updates, base)
    opt = ServerOptimizer(
        method=_SERVER_METHODS[algo], lr=cfg.server_lr, momentum=cfg.server_momentum,
        beta1=cfg.server_beta1, beta2=cfg.server_beta2, tau=cfg.server_tau,
    )
    return lambda updates, base: opt.apply(base, aggregate_delta(updates, base))


def run(cfg: RiqaConfig, num_clients: int, rounds: int, proximal_mu: float = 0.0, aggregator=None):
    """Run ``rounds`` of federated training; returns the final-round metrics."""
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
        updates = []
        for cid, shard in enumerate(shards):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(shard, cfg, shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            stats = local_train(local_model, loader, cfg, device, proximal_mu=proximal_mu)
            updates.append({
                "params": _snapshot(local_model),
                "num_examples": stats["num-examples"],
                "num_steps": max(cfg.local_epochs, 1) * len(loader),
                "mask": trained_param_mask(local_model),
                "train_loss": stats.get("train_loss"),
            })

        aggregated = aggregator(updates, base)
        global_model.load_state_dict(aggregated)

        val_metrics = {"round": rnd + 1, "train_loss": updates[-1].get("train_loss", None)}
        if val_loader is not None:
            val_metrics.update(local_eval(global_model, val_loader, cfg, device))
        _log_round(val_metrics, attr)
        history.append(val_metrics)

    test_metrics = {"round": rounds}
    if test_loader is not None:
        test_metrics.update(local_eval(global_model, test_loader, cfg, device))
    return test_metrics, history


def run_scaffold(cfg: RiqaConfig, num_clients: int, rounds: int):
    """SCAFFOLD: control variates correct client drift. Returns final-round metrics.

    Each client keeps a control variate ``c_i`` and the server keeps the global
    ``c``; local gradients are corrected by ``(c - c_i)``. The global weights still
    update by masked FedAvg of the locals; ``c`` updates by the averaged variate
    deltas. Control variates live on CPU (one per client) to keep GPU memory free.
    """
    seed_everything(cfg.seed)
    engine.set_amp(cfg.amp)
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

    if attr:
        batch_loss = engine.attr_batch_loss(attributes_for(cfg.dataset))
    else:
        batch_loss = engine.general_batch_loss(cfg.loss_w, nn.BCELoss(reduction="mean"))
    local_eval = fed.local_evaluate_attr if attr else fed.local_evaluate

    c = {n: torch.zeros_like(p, device="cpu") for n, p in global_model.named_parameters()}
    c_locals = [{n: t.clone() for n, t in c.items()} for _ in range(num_clients)]

    history = []
    for rnd in range(rounds):
        base = _snapshot(global_model)
        updates = []
        dc_sum = {n: torch.zeros_like(t) for n, t in c.items()}
        for cid, shard in enumerate(shards):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(shard, cfg, shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            optimizer = fed.make_optimizer(local_model, cfg)
            c_i = c_locals[cid]

            steps = 0
            for _ in range(max(cfg.local_epochs, 1)):
                steps += engine.train_one_epoch_scaffold(local_model, loader, optimizer, device, c, c_i,
                                                          batch_loss, max_grad_norm=cfg.max_grad_norm)

            y = _snapshot(local_model)
            mask = trained_param_mask(local_model)
            new_c_i = {}
            for n, ci in c_i.items():
                if steps > 0 and mask.get(n, False):
                    nc = ci - c[n] + (base[n] - y[n]) / (steps * cfg.lr)
                else:
                    nc = ci
                dc_sum[n] += nc - ci
                new_c_i[n] = nc
            c_locals[cid] = new_c_i
            updates.append({"params": y, "num_examples": len(shard), "mask": mask})

        global_model.load_state_dict(fedavg(updates, base))
        for n in c:
            c[n] += dc_sum[n] / num_clients

        val_metrics = {"round": rnd + 1}
        if val_loader is not None:
            val_metrics.update(local_eval(global_model, val_loader, cfg, device))
        _log_round(val_metrics, attr)
        history.append(val_metrics)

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


def _client_runtime(client_cfg: RiqaConfig):
    attr = _is_attr(client_cfg)
    train_ds, val_ds = _split_train_val(client_cfg)
    test_full = _load_test(client_cfg)
    if attr:
        batch_loss = engine.attr_batch_loss(attributes_for(client_cfg.dataset))
    else:
        batch_loss = engine.general_batch_loss(client_cfg.loss_w, nn.BCELoss(reduction="mean"))
    return {
        "cfg": client_cfg,
        "train_ds": train_ds,
        "val_loader": _loader(val_ds, client_cfg, shuffle=False, seed=client_cfg.seed)
        if val_ds is not None else None,
        "test_loader": _loader(test_full, client_cfg, shuffle=False, seed=client_cfg.seed)
        if test_full is not None else None,
        "local_train": fed.local_train_attr if attr else fed.local_train,
        "local_eval": fed.local_evaluate_attr if attr else fed.local_evaluate,
        "batch_loss": batch_loss,
    }


def run_federation(cfg: RiqaConfig, client_cfgs, rounds: int, proximal_mu: float = 0.0,
                   aggregator=None, model=None):
    """Federated training with one dataset per client on a shared attribute model.

    Every client trains the same ``dense121_mcs_attr`` but only the heads it has
    labels for (EyeQ the general head, each attribute client its annotated heads),
    so masked aggregation combines each head over just its annotators and the
    backbone over all. Returns the final-round metrics, keyed by dataset.
    """
    seed_everything(cfg.seed)
    engine.set_amp(cfg.amp)
    if aggregator is None:
        aggregator = lambda updates, base: fedavg(updates, base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_model = (model if model is not None else fed.build_model_attr(cfg)).to(device)
    local_model = copy.deepcopy(global_model)
    clients = [_client_runtime(cc) for cc in client_cfgs]
    num_clients = len(clients)
    datasets = [c["cfg"].dataset for c in clients]

    history = []
    for rnd in range(rounds):
        round_start = time.perf_counter()
        base = _snapshot(global_model)
        updates = []
        for cid, client in enumerate(clients):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(client["train_ds"], client["cfg"], shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            stats = client["local_train"](local_model, loader, client["cfg"], device,
                                          proximal_mu=proximal_mu)
            updates.append({
                "params": _snapshot(local_model),
                "num_examples": stats["num-examples"],
                "num_steps": max(client["cfg"].local_epochs, 1) * len(loader),
                "mask": trained_param_mask(local_model),
                "train_loss": stats.get("train_loss"),
            })

        global_model.load_state_dict(aggregator(updates, base))

        val_metrics = _evaluate_clients(clients, "val_loader", global_model, device, rnd + 1)
        _log_federation(val_metrics, f"round {rnd + 1} (val)", datasets)
        log_gpu_memory(f"main round {rnd + 1}")
        print(f"[time] round {rnd + 1}: {time.perf_counter() - round_start:.0f}s", flush=True)
        history.append(val_metrics)

    test_metrics = _evaluate_clients(clients, "test_loader", global_model, device, rounds)
    _log_federation(test_metrics, "final (test)", datasets)
    return test_metrics, history


def run_scaffold_federation(cfg: RiqaConfig, client_cfgs, rounds: int, model=None):
    """SCAFFOLD over the heterogeneous federation (one dataset per client).

    Like :func:`run_federation` but each client corrects its local gradients with
    the control variates ``(c - c_i)`` and uses its own batch loss (EyeQ the
    general head, each attribute client its annotated heads). The correction only
    touches parameters that have a gradient, so masking still holds: an untrained
    head gets no correction and stays out of the aggregation.
    """
    seed_everything(cfg.seed)
    engine.set_amp(cfg.amp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    global_model = (model if model is not None else fed.build_model_attr(cfg)).to(device)
    local_model = copy.deepcopy(global_model)
    clients = [_client_runtime(cc) for cc in client_cfgs]
    num_clients = len(clients)

    datasets = [c["cfg"].dataset for c in clients]
    c = {n: torch.zeros_like(p, device="cpu") for n, p in global_model.named_parameters()}
    c_locals = [{n: t.clone() for n, t in c.items()} for _ in range(num_clients)]

    history = []
    for rnd in range(rounds):
        round_start = time.perf_counter()
        base = _snapshot(global_model)
        updates = []
        dc_sum = {n: torch.zeros_like(t) for n, t in c.items()}
        for cid, client in enumerate(clients):
            ccfg = client["cfg"]
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(client["train_ds"], ccfg, shuffle=True, drop_last=True,
                             seed=cfg.seed + rnd * num_clients + cid)
            optimizer = fed.make_optimizer(local_model, ccfg)
            c_i = c_locals[cid]

            steps = 0
            for _ in range(max(ccfg.local_epochs, 1)):
                steps += engine.train_one_epoch_scaffold(
                    local_model, loader, optimizer, device, c, c_i, client["batch_loss"],
                    max_grad_norm=ccfg.max_grad_norm)

            y = _snapshot(local_model)
            mask = trained_param_mask(local_model)
            new_c_i = {}
            for n, ci in c_i.items():
                if steps > 0 and mask.get(n, False):
                    nc = ci - c[n] + (base[n] - y[n]) / (steps * ccfg.lr)
                else:
                    nc = ci
                dc_sum[n] += nc - ci
                new_c_i[n] = nc
            c_locals[cid] = new_c_i
            updates.append({"params": y, "num_examples": len(client["train_ds"]), "mask": mask})

        global_model.load_state_dict(fedavg(updates, base))
        for n in c:
            c[n] += dc_sum[n] / num_clients

        val_metrics = _evaluate_clients(clients, "val_loader", global_model, device, rnd + 1)
        _log_federation(val_metrics, f"round {rnd + 1} (val)", datasets)
        log_gpu_memory(f"main round {rnd + 1}")
        print(f"[time] round {rnd + 1}: {time.perf_counter() - round_start:.0f}s", flush=True)
        history.append(val_metrics)

    test_metrics = _evaluate_clients(clients, "test_loader", global_model, device, rounds)
    _log_federation(test_metrics, "final (test)", datasets)
    return test_metrics, history


def _log_federation(metrics: dict, label: str, datasets) -> None:
    parts = []
    for d in datasets:
        if f"{d}/kappa" in metrics:
            parts.append(f"{d} kappa={metrics[f'{d}/kappa']:.4f}")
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
        "fedavg", "fedprox", "fedavgm", "fedadam", "fedyogi", "fedadagrad", "fednova", "scaffold",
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
    p.add_argument("--ablation", choices=["none", "no-attr"], default="none",
                   help="no-attr drops the attribute clients, training the general head alone")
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
    p.add_argument("--record", default=None, help="write a JSON run record to this path")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    configure_miopen("main")
    cfg = RiqaConfig(
        dataset=args.dataset, pretrained=args.pretrained, lr=args.lr,
        batch_size=args.batch_size, local_epochs=args.local_epochs, seed=args.seed,
        num_gpus=args.num_gpus, val_frac=args.val_frac, amp=args.amp,
        server_lr=args.server_lr, server_momentum=args.server_momentum,
        server_beta1=args.server_beta1, server_beta2=args.server_beta2, server_tau=args.server_tau,
        train_csv=args.train_csv, test_csv=args.test_csv,
        train_images_dir=args.train_images_dir, test_images_dir=args.test_images_dir,
    )
    if args.federation:
        client_cfgs = load_federation(args.federation, cfg)
        if args.ablation == "no-attr":
            client_cfgs = drop_attribute_clients(client_cfgs)
            if not client_cfgs:
                raise SystemExit("--ablation no-attr left no general client in the federation")
        if args.algo == "scaffold":
            metrics, history = run_scaffold_federation(cfg, client_cfgs, rounds=args.rounds)
        else:
            proximal_mu = args.proximal_mu if args.algo == "fedprox" else 0.0
            aggregator = make_aggregator(args.algo, cfg)
            metrics, history = run_federation(cfg, client_cfgs, rounds=args.rounds,
                                              proximal_mu=proximal_mu, aggregator=aggregator)
        extra = {"algo": args.algo, "datasets": [c.dataset for c in client_cfgs],
                 "ablation": args.ablation}
    elif args.algo == "scaffold":
        metrics, history = run_scaffold(cfg, num_clients=args.clients, rounds=args.rounds)
        extra = {"algo": args.algo, "clients": args.clients}
    else:
        proximal_mu = args.proximal_mu if args.algo == "fedprox" else 0.0
        aggregator = make_aggregator(args.algo, cfg)
        metrics, history = run(cfg, num_clients=args.clients, rounds=args.rounds,
                               proximal_mu=proximal_mu, aggregator=aggregator)
        extra = {"algo": args.algo, "clients": args.clients}
    extra["val_history"] = history
    if args.record:
        write_run_record(args.record, cfg, metrics, extra=extra)
    table = explain.format_attribute_table(metrics)
    if table:
        print(table, flush=True)
    return metrics


if __name__ == "__main__":
    main()
