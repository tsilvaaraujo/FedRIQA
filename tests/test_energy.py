from types import SimpleNamespace

import riqa.energy as energy_mod
from riqa.energy import measure_energy


def test_noop_without_backend(tmp_path):
    with measure_energy(str(tmp_path)) as result:
        pass
    assert result == {}


def test_aggregates_joules_by_domain(monkeypatch, tmp_path):
    def item(domain, device, joules):
        return SimpleNamespace(domain=SimpleNamespace(value=domain), device=device, joules=joules)

    snapshot = [item("gpu", "gpu0", 10.0), item("gpu", "gpu1", 5.0), item("node", "node0", 30.0)]

    class FakeRecorder:
        def __init__(self, sources, out_dir):
            pass

        def start(self):
            return self

        def stop(self):
            return self

        def snapshot(self):
            return snapshot

    fake = SimpleNamespace(discover_default=lambda: ["source"], EnergyRecorder=FakeRecorder)
    monkeypatch.setattr(energy_mod, "_load_enerfl", lambda: fake)

    with measure_energy(str(tmp_path)) as result:
        pass

    assert result["joules_by_domain"] == {"gpu": 15.0, "node": 30.0}
    assert result["joules_per_device"] == {"gpu0": 10.0, "gpu1": 5.0, "node0": 30.0}
