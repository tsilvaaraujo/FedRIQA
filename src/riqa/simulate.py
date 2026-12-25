"""Self-contained federated training for RIQA (no Flower, single process).

Reproduces the FedAvg / FedProx results from this repository alone: it partitions
one dataset IID across ``num_clients`` virtual clients, runs local training with
the same adapters the benchmark uses, aggregates with masked :func:`riqa.aggregate.fedavg`,
and evaluates the global model each round. Deterministic for a given ``--seed``.

    python -m riqa.simulate --rounds 10 --clients 4 --algo fedprox \
                            --train-csv ... --train-images-dir ... \
                            --test-csv  ... --test-images-dir  ...

The enerfl-benchmarking coupling adds energy profiling on top; the FL maths here
is the shared source of truth.
"""
import argparse
import copy
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from . import engine
from . import federated as fed
from . import transforms as T
from .aggregate import ServerOptimizer, aggregate_delta, fedavg, fednova, trained_param_mask
from .config import RiqaConfig
from .data import iid_partition, load_split
from .repro import seed_everything, seed_worker, seeded_generator, write_run_record
from .taxonomy import attributes_for


def _is_attr(cfg: RiqaConfig) -> bool:
    return cfg.dataset != "EyeQ"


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


def _loader(subset, cfg: RiqaConfig, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        subset, batch_size=cfg.batch_size, shuffle=shuffle,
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
    if aggregator is None:
        aggregator = lambda updates, base: fedavg(updates, base)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attr = _is_attr(cfg)
    global_model = (fed.build_model_attr(cfg) if attr else fed.build_model(cfg)).to(device)
    local_model = copy.deepcopy(global_model)

    train_full = _load_train(cfg)
    shards = [
        Subset(train_full, iid_partition(len(train_full), num_clients, cid, seed=cfg.seed))
        for cid in range(num_clients)
    ]
    test_full = _load_test(cfg)
    test_loader = _loader(test_full, cfg, shuffle=False, seed=cfg.seed) if test_full is not None else None

    local_train = fed.local_train_attr if attr else fed.local_train
    local_eval = fed.local_evaluate_attr if attr else fed.local_evaluate

    metrics = {}
    for rnd in range(rounds):
        base = _snapshot(global_model)
        updates = []
        for cid, shard in enumerate(shards):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(shard, cfg, shuffle=True, seed=cfg.seed + rnd * num_clients + cid)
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

        metrics = {"round": rnd + 1, "train_loss": updates[-1].get("train_loss", None)}
        if test_loader is not None:
            metrics.update(local_eval(global_model, test_loader, cfg, device))
        _log_round(metrics, attr)

    return metrics


def run_scaffold(cfg: RiqaConfig, num_clients: int, rounds: int):
    """SCAFFOLD: control variates correct client drift. Returns final-round metrics.

    Each client keeps a control variate ``c_i`` and the server keeps the global
    ``c``; local gradients are corrected by ``(c - c_i)``. The global weights still
    update by masked FedAvg of the locals; ``c`` updates by the averaged variate
    deltas. Control variates live on CPU (one per client) to keep GPU memory free.
    """
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attr = _is_attr(cfg)
    global_model = (fed.build_model_attr(cfg) if attr else fed.build_model(cfg)).to(device)
    local_model = copy.deepcopy(global_model)

    train_full = _load_train(cfg)
    shards = [
        Subset(train_full, iid_partition(len(train_full), num_clients, cid, seed=cfg.seed))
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

    metrics = {}
    for rnd in range(rounds):
        base = _snapshot(global_model)
        updates = []
        dc_sum = {n: torch.zeros_like(t) for n, t in c.items()}
        for cid, shard in enumerate(shards):
            local_model.load_state_dict(base)
            local_model.zero_grad(set_to_none=True)
            loader = _loader(shard, cfg, shuffle=True, seed=cfg.seed + rnd * num_clients + cid)
            optimizer = fed.make_optimizer(local_model, cfg)
            c_i = c_locals[cid]

            steps = 0
            for _ in range(max(cfg.local_epochs, 1)):
                steps += engine.train_one_epoch_scaffold(local_model, loader, optimizer, device, c, c_i, batch_loss)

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

        metrics = {"round": rnd + 1}
        if test_loader is not None:
            metrics.update(local_eval(global_model, test_loader, cfg, device))
        _log_round(metrics, attr)

    return metrics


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
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--train-csv", default=None)
    p.add_argument("--train-images-dir", default=None)
    p.add_argument("--test-csv", default=None)
    p.add_argument("--test-images-dir", default=None)
    p.add_argument("--record", default=None, help="write a JSON run record to this path")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = RiqaConfig(
        dataset=args.dataset, pretrained=args.pretrained, lr=args.lr,
        batch_size=args.batch_size, local_epochs=args.local_epochs, seed=args.seed,
        server_lr=args.server_lr, server_momentum=args.server_momentum,
        server_beta1=args.server_beta1, server_beta2=args.server_beta2, server_tau=args.server_tau,
        train_csv=args.train_csv, test_csv=args.test_csv,
        train_images_dir=args.train_images_dir, test_images_dir=args.test_images_dir,
    )
    if args.algo == "scaffold":
        metrics = run_scaffold(cfg, num_clients=args.clients, rounds=args.rounds)
    else:
        proximal_mu = args.proximal_mu if args.algo == "fedprox" else 0.0
        aggregator = make_aggregator(args.algo, cfg)
        metrics = run(cfg, num_clients=args.clients, rounds=args.rounds,
                      proximal_mu=proximal_mu, aggregator=aggregator)
    if args.record:
        write_run_record(args.record, cfg, metrics, extra={"algo": args.algo, "clients": args.clients})
    return metrics


if __name__ == "__main__":
    main()
