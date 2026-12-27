"""Multi-GPU (DDP) helpers shared by the standalone trainer and the FL client.

``riqa.train`` joins the process group torchrun sets up (:func:`init_from_env`);
``riqa.federated`` spawns workers itself (:func:`ddp_spawn`). The backend is
picked automatically (``nccl`` on GPU, ``gloo`` on CPU) so the path is testable
on CPU, and everything degrades to a no-op when the world size is 1.
"""
from __future__ import annotations

import os
import socket
from typing import Any, Callable, Optional, Sequence

import torch
import torch.distributed as dist


def pick_backend() -> str:
    return "nccl" if torch.cuda.is_available() else "gloo"


def visible_gpus() -> int:
    return torch.cuda.device_count()


def effective_world_size(num_gpus: Optional[int]) -> int:
    """Processes to run for a requested ``num_gpus`` (0 or None = all visible).

    Capped by the visible GPU count, and 1 when at most one GPU is present, so DDP
    is used only when it can help.
    """
    gpus = visible_gpus()
    if gpus <= 1:
        return 1
    if not num_gpus or num_gpus <= 0:
        return gpus
    return min(int(num_gpus), gpus)


def configure_miopen(tag: str) -> None:
    """Point MIOpen's SQLite DB and kernel cache at a node-local, per-tag directory.

    MIOpen keeps a performance DB and compiled-kernel cache in SQLite under ``$HOME``
    by default; on Frontier's NFS home SQLite locking fails ("disk I/O error"), and
    several DDP ranks sharing one DB contend. A node-local directory keyed by ``tag``
    (the rank, or "main") avoids both, and persists across rounds so kernels compile
    once per rank rather than every spawn. No-op without a GPU, so CPU runs and tests
    are untouched. Override the base with ``RIQA_MIOPEN_DIR``.
    """
    if not torch.cuda.is_available():
        return
    path = os.path.join(os.environ.get("RIQA_MIOPEN_DIR", "/tmp/miopen"), tag)
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        return
    os.environ["MIOPEN_USER_DB_PATH"] = path
    os.environ["MIOPEN_CUSTOM_CACHE_DIR"] = path


def log_gpu_memory(tag: str) -> None:
    """Print this process's peak allocation and the current device's free/total VRAM.

    Keyed by ``tag`` (e.g. the DDP rank or "main") so the per-GCD headroom is visible
    in the run log without rocm-smi. No-op without a GPU; call it after a round, then
    ``torch.cuda.reset_peak_memory_stats()`` to scope the peak to the next round.
    """
    if not torch.cuda.is_available():
        return
    gb = 1024 ** 3
    peak = torch.cuda.max_memory_allocated() / gb
    free, total = (v / gb for v in torch.cuda.mem_get_info())
    print(f"[vram] {tag}: peak={peak:.1f} GB | free={free:.1f}/{total:.1f} GB", flush=True)


def find_free_port() -> int:
    s = socket.socket()
    s.bind(("", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist():
        dist.barrier()


def reduce_mean(value: float, device) -> float:
    """Average a scalar across ranks (identity when not distributed)."""
    if not is_dist():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return (t / get_world_size()).item()


def init_from_env() -> int:
    """Join the process group torchrun set up; returns the world size.

    A no-op returning 1 when not launched under torchrun (``WORLD_SIZE`` unset/1).
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        device_id = None
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            device_id = torch.device("cuda", local_rank)
        dist.init_process_group(backend=pick_backend(), device_id=device_id)
    return world_size


def cleanup() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def local_device() -> torch.device:
    """The device for this rank (``cuda:LOCAL_RANK`` when available, else CPU)."""
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", get_rank()))
        return torch.device(f"cuda:{local_rank}")
    return torch.device("cpu")


def _entry(rank, world_size, port, backend, worker_fn, worker_args, result_path):
    configure_miopen(f"rank{rank}")
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    device_id = None
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device_id = torch.device("cuda", rank)
    dist.init_process_group(
        backend=backend or pick_backend(), rank=rank, world_size=world_size, device_id=device_id
    )
    try:
        out = worker_fn(rank, world_size, *worker_args)
        if rank == 0 and out is not None:
            torch.save(out, result_path)
    finally:
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


def ddp_spawn(
    world_size: int,
    worker_fn: Callable[..., Any],
    worker_args: Sequence[Any] = (),
    backend: Optional[str] = None,
) -> Optional[Any]:
    """Run ``worker_fn(rank, world_size, *worker_args)`` in ``world_size`` procs.

    Returns whatever rank 0 returns (loaded back in the parent), or None. Uses the
    "spawn" start method, so ``worker_fn`` and ``worker_args`` must be picklable.
    """
    import tempfile

    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        result_path = os.path.join(tmp, "result.pt")
        port = find_free_port()
        mp.spawn(
            _entry,
            args=(world_size, port, backend, worker_fn, worker_args, result_path),
            nprocs=world_size,
            join=True,
        )
        if os.path.exists(result_path):
            return torch.load(result_path, map_location="cpu")
    return None


def _selftest_worker(rank, world_size, n_samples, n_features):
    """Train a tiny linear model under DDP; return averaged weights + seen count.

    Validates: process group, DistributedSampler disjoint sharding, DDP gradient
    sync (weights identical across ranks), and the rank-0 result gather.
    """
    from torch.utils.data import DataLoader, DistributedSampler, TensorDataset
    from torch.nn.parallel import DistributedDataParallel as DDP

    torch.manual_seed(0)  # identical init on every rank
    x = torch.arange(n_samples * n_features, dtype=torch.float32).reshape(n_samples, n_features)
    y = torch.zeros(n_samples, 1)
    ds = TensorDataset(x, y)

    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(ds, batch_size=2, sampler=sampler, num_workers=0)

    model = torch.nn.Linear(n_features, 1)
    ddp = DDP(model)
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01)

    seen = 0
    sampler.set_epoch(0)
    for xb, yb in loader:
        opt.zero_grad()
        loss = ((ddp(xb) - yb) ** 2).mean()
        loss.backward()
        opt.step()
        seen += xb.shape[0]

    seen_total = reduce_mean(float(seen), torch.device("cpu")) * world_size
    return {
        "weight": model.weight.detach().cpu(),
        "rank": rank,
        "seen_local": seen,
        "seen_total": int(round(seen_total)),
    }
