"""Smoke test for the standalone (non-FL) centralised trainer."""
from riqa import train as standalone


def test_standalone_one_epoch(cfg, tmp_path):
    argv = [
        "--train-csv", cfg.train_csv,
        "--train-images-dir", cfg.train_images_dir,
        "--test-csv", cfg.test_csv,
        "--test-images-dir", cfg.test_images_dir,
        "--epochs", "1",
        "--warmup-epochs", "1",
        "--batch-size", "2",
        "--crop-size", "64",
        "--num-workers", "0",
        "--no-pretrained",
        "--model-dir", str(tmp_path / "result"),
    ]
    best_kappa = standalone.main(argv)
    assert best_kappa == best_kappa  # finite (not NaN) — a checkpoint was scored
