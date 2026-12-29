from riqa.config import RiqaConfig
from riqa.simulate import round_lr


def _cfg(**kw):
    return RiqaConfig(lr=0.1, **kw)


def test_none_keeps_lr_flat():
    cfg = _cfg(round_schedule="none")
    assert all(round_lr(cfg, r, 10) == 0.1 for r in range(10))


def test_cosine_decays_from_full_to_near_zero():
    cfg = _cfg(round_schedule="cosine")
    lrs = [round_lr(cfg, r, 10) for r in range(10)]
    assert lrs[0] == 0.1
    assert lrs[-1] < 0.02
    assert all(a >= b for a, b in zip(lrs, lrs[1:]))


def test_cosine_warmup_ramps_then_decays():
    cfg = _cfg(round_schedule="cosine", round_warmup=4)
    assert round_lr(cfg, 0, 20) < round_lr(cfg, 3, 20)
    assert round_lr(cfg, 3, 20) <= 0.1 + 1e-9
    assert round_lr(cfg, 19, 20) < round_lr(cfg, 5, 20)
