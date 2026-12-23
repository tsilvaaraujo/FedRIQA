"""Multi-GPU (DDP) helpers shared by the standalone trainer and the FL client.

Two launch paths use these:

- **Standalone** (`riqa.train`): launched with ``torchrun --nproc_per_node=N``,
  so the process group comes from the environment that torchrun sets.
- **Federated** (`riqa.federated`): a single client process spawns ``N`` workers
  with :func:`ddp_spawn` to use every GPU on the node for one local round.

The backend is chosen automatically (``nccl`` on GPU, ``gloo`` on CPU), so the
distributed code path is exercisable on CPU in tests without any GPU.

Everything degrades to a no-op when the world size is 1: the single-GPU / CPU
path stays byte-for-byte what it was before DDP was added.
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
    """How many processes to run given a requested ``num_gpus``.

    ``num_gpus`` of 0 (or None) means "all visible GPUs". The result is capped by
    the number of visible GPUs and is never more than that; it is 1 when there is
    at most one GPU, so DDP is only used when it can actually help.
    """
    gpus = visible_gpus()
    if gpus <= 1:
        return 1
    if not num_gpus or num_gpus <= 0:
        return gpus
    return min(int(num_gpus), gpus)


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
    """Join the process group torchrun set up. Returns the world size.

    A no-op returning 1 when not launched under torchrun (``WORLD_SIZE`` unset or
    1), so the standalone path is unchanged for single-GPU / CPU runs.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend=pick_backend())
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
    os.environ["MASTER_ADDR"] = os.environ.get("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=backend or pick_backend(), rank=rank, world_size=world_size)
    try:
        if torch.cuda.is_available():
            torch.cuda.set_device(rank)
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
