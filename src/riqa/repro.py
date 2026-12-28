"""Determinism helpers so a run is reproducible from a seed.

``seed_everything`` seeds Python/NumPy/PyTorch and turns on deterministic
algorithms; ``seeded_generator`` / ``seed_worker`` extend that to DataLoader
worker processes, whose augmentation order is otherwise unseeded. ``write_run_record``
pins a result to the exact seed, config and package version that produced it.

The GPU path is backend-agnostic: the same code runs on CUDA (NVIDIA) and ROCm
(AMD, e.g. Frontier's MI250X), with ``accelerator_backend`` reporting which one
and gating the one CUDA-only knob.
"""
import json
import os
import random
from dataclasses import asdict, is_dataclass

import numpy as np
import torch


def accelerator_backend() -> str:
    """The GPU backend torch was built for: ``cuda``, ``rocm`` or ``cpu``.

    ROCm builds expose the same ``torch.cuda`` API, so they report available;
    ``torch.version.hip`` is what tells the two apart.
    """
    if not torch.cuda.is_available():
        return "cpu"
    return "rocm" if torch.version.hip else "cuda"


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        if accelerator_backend() == "cuda":
            # deterministic cuBLAS GEMMs need a fixed workspace; a CUDA-only knob
            # that ROCm neither sets nor requires.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # warn_only so an op without a deterministic kernel degrades to a warning
        # instead of killing a GPU run; everything with one stays deterministic.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """``worker_init_fn`` that seeds NumPy/random in each DataLoader worker."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def write_run_record(path: str, cfg, metrics: dict, extra: dict = None) -> None:
    """Write a JSON record tying ``metrics`` to the seed, config and version."""
    from . import __version__

    config = asdict(cfg) if is_dataclass(cfg) else dict(cfg)
    record = {
        "fedriqa_version": __version__,
        "torch_version": torch.__version__,
        "backend": accelerator_backend(),
        "seed": getattr(cfg, "seed", None),
        "config": config,
        "metrics": metrics,
    }
    if extra:
        record.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2, default=str)
