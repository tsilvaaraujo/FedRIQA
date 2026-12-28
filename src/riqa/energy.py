"""Optional per-run energy measurement via the bundled enerfl.energy backends.

Reports node energy (the Cray PM counters on Frontier) and, where the AMD or
NVIDIA bindings are present, per-GPU energy. It no-ops when no backend is
available, so CPU and local runs are unaffected. enerfl is imported from the
external/enerfl submodule when it is not already installed."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path


def _load_enerfl():
    try:
        import enerfl.energy as energy
    except Exception:
        src = Path(__file__).resolve().parents[2] / "external" / "enerfl" / "src"
        if src.is_dir() and str(src) not in sys.path:
            sys.path.insert(0, str(src))
        try:
            import enerfl.energy as energy
        except Exception:
            return None
    return energy


@contextmanager
def measure_energy(out_dir: str):
    """Measure energy for the enclosed block; the yielded dict is filled on exit.

    On exit it holds ``joules_by_domain`` (node, gpu, ...) and ``joules_per_device``.
    It stays empty when no energy backend is available. Domains are reported
    separately and never summed: ``node`` already covers the whole node."""
    result: dict = {}
    energy = _load_enerfl()
    sources = []
    if energy is not None:
        try:
            sources = energy.discover_default()
        except Exception:
            sources = []
    if not sources:
        yield result
        return

    recorder = energy.EnergyRecorder(sources, out_dir).start()
    try:
        yield result
    finally:
        recorder.stop()
        by_domain: dict[str, float] = {}
        per_device: dict[str, float] = {}
        for item in recorder.snapshot():
            by_domain[item.domain.value] = by_domain.get(item.domain.value, 0.0) + item.joules
            per_device[item.device] = item.joules
        result["joules_by_domain"] = by_domain
        result["joules_per_device"] = per_device
