"""Standalone (non-federated) MCF-Net training on the official EyeQ splits.

This is the centralised path: it reuses Eduardo's tuned recipe (SGD-nesterov,
cosine schedule with linear warmup, the tuned augmentations and the weighted
multi-head loss) but trains on the **official** EyeQ train/test CSVs with no
re-division, so it doubles as the "central ceiling" baseline for the federated
study. Single-process; run it directly without Flower:

    python -m riqa.train --train-csv .../Label_EyeQ_train.filtered.csv \
                         --train-images-dir .../train \
                         --test-csv  .../Label_EyeQ_test.filtered.csv \
                         --test-images-dir  .../test \
                         --epochs 60 --batch-size 16
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from . import distributed as D
from . import transforms as T
from .config import RiqaConfig
from .data import load_split
from .engine import evaluate, set_amp, train_one_epoch
from .metric import compute_metric
from .model import dense121_mcs
from .repro import seed_everything, seed_worker, seeded_generator


def _warmup_lr(optimizer, epoch, warmup_epochs, base_lr):
    lr = base_lr * (epoch + 1) / warmup_epochs
    for group in optimizer.param_groups:
        group["lr"] = lr


def build_scheduler(optimizer, cfg: RiqaConfig):
    if cfg.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs - cfg.warmup_epochs, eta_min=1e-6
        )
    if cfg.lr_scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma)
    return None


def _class_weights(dataset, n_class, device):
    labels = np.array([int(np.argmax(np.asarray(l))) for l in dataset.labels])
    counts = np.bincount(labels, minlength=n_class).astype("float32")
    inv = counts.sum() / (counts + 1e-6)
    return torch.tensor(inv / inv.mean(), dtype=torch.float32, device=device)


def parse_args(argv=None) -> RiqaConfig:
    p = argparse.ArgumentParser(description="Standalone MCF-Net RIQA training (official splits)")
    p.add_argument("--train-csv", default=None)
    p.add_argument("--train-images-dir", default=None)
    p.add_argument("--test-csv", default=None)
    p.add_argument("--test-images-dir", default=None)
    p.add_argument("--image-root", default=None, help="dir with train/ and test/ subdirs")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--lr-scheduler", default="cosine", choices=["cosine", "step", "none"])
    p.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    p.add_argument("--class-weighted", action="store_true")
    p.add_argument("--amp", action="store_true", help="bf16 autocast over the forward passes (GPU only)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--crop-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-dir", default="./result")
    p.add_argument("--save-model", default="DenseNet121_mcf_central")
    p.add_argument("--eval-every", type=int, default=1)
    args = p.parse_args(argv)

    cfg = RiqaConfig(
        pretrained=args.pretrained,
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        class_weighted=args.class_weighted,
        amp=args.amp,
        crop_size=args.crop_size,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        lr_scheduler=args.lr_scheduler,
        num_workers=args.num_workers,
        seed=args.seed,
        image_root=args.image_root,
        train_csv=args.train_csv,
        test_csv=args.test_csv,
        train_images_dir=args.train_images_dir,
        test_images_dir=args.test_images_dir,
    )
    cfg.model_dir = args.model_dir
    cfg.save_model = args.save_model
    cfg.eval_every = args.eval_every
    return cfg


def main(argv=None) -> float:
    """Train MCF-Net centrally on the official EyeQ splits.

    Single process by default. Launch with ``torchrun --nproc_per_node=N`` to
    train with DDP across N GPUs: the data is sharded with a ``DistributedSampler``
    and gradients are averaged every step; rank 0 evaluates on the full test set
    and saves the best checkpoint. With one process the path is unchanged.
    """
    cfg = parse_args(argv)
    world_size = D.init_from_env()
    use_ddp = world_size > 1
    if use_ddp:
        device = D.local_device()
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(cfg.seed)  # same seed on every rank -> identical model init
    set_amp(cfg.amp)

    if not cfg.train_csv or not cfg.train_images_dir:
        raise SystemExit("train CSV / images dir required (flags or EYEQ_* env)")

    train_ds = load_split(
        cfg.train_csv, cfg.train_images_dir,
        transform1=T.train_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )
    train_sampler = (
        DistributedSampler(train_ds, shuffle=True, seed=cfg.seed) if use_ddp else None
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=(train_sampler is None),
        sampler=train_sampler, num_workers=cfg.num_workers, pin_memory=True,
        generator=seeded_generator(cfg.seed) if train_sampler is None else None,
        worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
    )
    test_loader = None
    if cfg.test_csv and cfg.test_images_dir and D.is_main():
        test_ds = load_split(
            cfg.test_csv, cfg.test_images_dir,
            transform1=T.eval_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
            n_class=cfg.n_classes,
        )
        test_loader = DataLoader(
            test_ds, batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True,
            worker_init_fn=seed_worker if cfg.num_workers > 0 else None,
        )

    model = dense121_mcs(n_class=cfg.n_classes, pretrained=cfg.pretrained).to(device)
    train_model = (
        DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=cfg.ddp_find_unused)
        if use_ddp else model
    )
    if cfg.class_weighted:
        criterion = nn.BCELoss(weight=_class_weights(train_ds, cfg.n_classes, device), reduction="mean")
    else:
        criterion = nn.BCELoss(reduction="mean")
    optimizer = torch.optim.SGD(
        train_model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
        weight_decay=cfg.weight_decay, nesterov=cfg.nesterov,
    )
    scheduler = build_scheduler(optimizer, cfg)

    if D.is_main():
        print(f"[central] train={len(train_ds)} images | device={device} | "
              f"world_size={world_size} | epochs={cfg.epochs}")
    best_kappa = -np.inf
    t0 = time.time()
    for epoch in range(cfg.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if epoch < cfg.warmup_epochs:
            _warmup_lr(optimizer, epoch, cfg.warmup_epochs, cfg.lr)
        lr_now = optimizer.param_groups[0]["lr"]
        train_loss = train_one_epoch(train_model, train_loader, optimizer, criterion, cfg.loss_w, device)
        train_loss = D.reduce_mean(train_loss, device)
        if epoch >= cfg.warmup_epochs and scheduler is not None:
            scheduler.step()

        if D.is_main():
            msg = f"epoch {epoch + 1}/{cfg.epochs} | lr={lr_now:.6f} | train_loss={train_loss:.4f}"
            if test_loader is not None and (epoch + 1) % cfg.eval_every == 0:
                _, pred, gt = evaluate(model, test_loader, criterion, cfg.loss_w, device)
                report = compute_metric(gt, pred, target_names=cfg.label_idx)
                kappa = float(report["Kappa"])
                msg += (
                    f" | kappa={kappa:.4f} macroF1={report['macro-F1']:.4f}"
                    f" usableF1={float(report['F1'][1].item()):.4f} AUC={report['AUC']:.4f}"
                )
                if kappa > best_kappa:
                    best_kappa = kappa
                    os.makedirs(cfg.model_dir, exist_ok=True)
                    torch.save(
                        {"state_dict": model.state_dict(), "best_kappa": best_kappa, "epoch": epoch},
                        os.path.join(cfg.model_dir, cfg.save_model + ".tar"),
                    )
            print(msg, flush=True)
        D.barrier()

    if D.is_main():
        print(f"[central] done in {time.time() - t0:.1f}s | best test kappa={best_kappa:.4f}")
    D.cleanup()
    return best_kappa


if __name__ == "__main__":
    main()
