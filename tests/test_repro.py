import json

from riqa.repro import accelerator_backend, seed_everything, write_run_record


def test_accelerator_backend_is_known():
    assert accelerator_backend() in {"cpu", "cuda", "rocm"}


def test_cublas_config_gated_to_cuda(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    seed_everything(0)
    import os

    if accelerator_backend() == "cuda":
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    else:
        assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ


def test_run_record_pins_backend_and_torch(tmp_path):
    path = tmp_path / "run.json"
    write_run_record(str(path), {"seed": 3}, {"accuracy": 1.0})
    record = json.loads(path.read_text())
    assert record["backend"] in {"cpu", "cuda", "rocm"}
    assert record["torch_version"]
    assert record["fedriqa_version"]
    assert record["metrics"]["accuracy"] == 1.0
