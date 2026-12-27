import contextlib
from dataclasses import replace

import torch

from riqa import engine, simulate


def test_autocast_is_nullcontext_on_cpu():
    engine.set_amp(True)
    try:
        assert isinstance(engine._autocast(torch.device("cpu")), contextlib.nullcontext)
    finally:
        engine.set_amp(False)


def test_autocast_disabled_when_off():
    engine.set_amp(False)
    assert isinstance(engine._autocast(torch.device("cuda")), contextlib.nullcontext)


def test_amp_flag_trains_on_cpu(cfg):
    # autocast is a no-op off CUDA, so the forward casts stay valid and training runs.
    metrics, _ = simulate.run(replace(cfg, amp=True), num_clients=2, rounds=1)
    assert "accuracy" in metrics
    engine.set_amp(False)
