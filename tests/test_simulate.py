from riqa import simulate


def test_simulate_eyeq_round_reports_metrics(cfg):
    metrics = simulate.run(cfg, num_clients=2, rounds=1, proximal_mu=0.0)
    assert metrics["round"] == 1
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_simulate_fedprox_round_runs(cfg):
    metrics = simulate.run(cfg, num_clients=2, rounds=1, proximal_mu=0.1)
    assert metrics["round"] == 1
    assert "accuracy" in metrics


def test_simulate_is_deterministic(cfg):
    m1 = simulate.run(cfg, num_clients=2, rounds=1)
    m2 = simulate.run(cfg, num_clients=2, rounds=1)
    assert m1["accuracy"] == m2["accuracy"]
    assert m1["train_loss"] == m2["train_loss"]
