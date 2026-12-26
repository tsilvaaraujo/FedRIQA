"""Tests for the multi-GPU (DDP) plumbing.

No GPU is required: the process group runs on the ``gloo`` CPU backend, so the
distributed code path (spawn, DistributedSampler sharding, DDP gradient sync,
rank-0 result gather) is exercised on CPU. A real multi-GPU speedup is validated
on the cluster.
"""
import os
import pickle

import numpy as np
import torch

from riqa import distributed as D
from riqa import transforms as T
from riqa.data import load_split


def test_mcfdataset_is_picklable(cfg):
    """The dataset must survive pickling so it can be sent to spawned DDP workers."""
    ds = load_split(
        cfg.train_csv, cfg.train_images_dir,
        transform1=T.eval_transform1(cfg.crop_size), transform2=T.tensor_transform2(),
        n_class=cfg.n_classes,
    )
    restored = pickle.loads(pickle.dumps(ds))

    assert restored.rgb2lab_transform is not None  # rebuilt on unpickle
    assert len(restored) == len(ds)
    rgb, hsv, lab, label = restored[0]
    assert rgb.shape == (3, cfg.crop_size, cfg.crop_size)
    assert hsv.shape == (3, cfg.crop_size, cfg.crop_size)
    assert lab.shape == (3, cfg.crop_size, cfg.crop_size)
    assert label.shape == (cfg.n_classes,)


def test_configure_miopen_noop_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("MIOPEN_USER_DB_PATH", raising=False)
    D.configure_miopen("rank0")
    assert "MIOPEN_USER_DB_PATH" not in os.environ


def test_configure_miopen_sets_local_per_tag_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("RIQA_MIOPEN_DIR", str(tmp_path))
    D.configure_miopen("rank3")
    expected = str(tmp_path / "rank3")
    assert os.environ["MIOPEN_USER_DB_PATH"] == expected
    assert os.environ["MIOPEN_CUSTOM_CACHE_DIR"] == expected
    assert os.path.isdir(expected)


def test_effective_world_size(monkeypatch):
    def fake(n):
        monkeypatch.setattr(D, "visible_gpus", lambda: n)

    fake(0)
    assert D.effective_world_size(0) == 1 and D.effective_world_size(4) == 1
    fake(1)
    assert D.effective_world_size(0) == 1 and D.effective_world_size(2) == 1
    fake(4)
    assert D.effective_world_size(0) == 4   # 0 = all visible
    assert D.effective_world_size(2) == 2   # capped request
    assert D.effective_world_size(8) == 4   # never more than visible


def test_effective_world_size_on_this_machine():
    # On a CPU-only / single-GPU box DDP must never engage, so local_train stays
    # single-process; with >1 GPU it is capped by what is visible.
    gpus = D.visible_gpus()
    if gpus <= 1:
        assert D.effective_world_size(0) == 1
        assert D.effective_world_size(2) == 1
    else:
        assert D.effective_world_size(0) == gpus
        assert D.effective_world_size(1) == 1


def test_ddp_spawn_selftest():
    """2-rank gloo run: sampler covers every sample, weights sync, rank 0 returns."""
    result = D.ddp_spawn(2, D._selftest_worker, (8, 3), backend="gloo")
    assert result is not None
    assert result["rank"] == 0
    assert result["seen_total"] == 8          # DistributedSampler shards all 8 samples
    assert result["seen_local"] == 4          # evenly across 2 ranks
    assert result["weight"].shape == (1, 3)
    assert np.isfinite(result["weight"].numpy()).all()
