from riqa import simulate


def test_simulate_eyeq_round_reports_metrics(cfg):
    metrics, history = simulate.run(cfg, num_clients=2, rounds=1, proximal_mu=0.0)
    assert metrics["round"] == 1
    assert "accuracy" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert len(history) == 1


def test_simulate_fedprox_round_runs(cfg):
    metrics, _ = simulate.run(cfg, num_clients=2, rounds=1, proximal_mu=0.1)
    assert metrics["round"] == 1
    assert "accuracy" in metrics


def test_simulate_is_deterministic(cfg):
    m1, h1 = simulate.run(cfg, num_clients=2, rounds=1)
    m2, h2 = simulate.run(cfg, num_clients=2, rounds=1)
    assert m1["accuracy"] == m2["accuracy"]
    assert h1[-1]["train_loss"] == h2[-1]["train_loss"]


def test_simulate_runs_with_server_optimizer(cfg):
    # FedAvgM exercises the ServerOptimizer + aggregate_delta path and is stable at
    # the default server lr (adaptive methods need a smaller lr, tuned per run).
    aggregator = simulate.make_aggregator("fedavgm", cfg)
    metrics, _ = simulate.run(cfg, num_clients=2, rounds=1, aggregator=aggregator)
    assert metrics["round"] == 1
    assert "accuracy" in metrics


def test_simulate_class_weighted_round_runs(cfg):
    cfg.class_weighted = True
    _, history = simulate.run(cfg, num_clients=2, rounds=1)
    assert history[-1]["train_loss"] > 0
