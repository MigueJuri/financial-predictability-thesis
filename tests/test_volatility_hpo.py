"""Tests de ``thesis.volatility_hpo`` y de los hooks que usa (sintéticos)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from test_volatility_bars import FEATURES, make_5min
from torch.utils.data import DataLoader, TensorDataset

from thesis.volatility_bars import BarExperimentFactory
from thesis.volatility_evaluation import run_vol_timing_backtest
from thesis.volatility_models import VolatilityLSTM, train_lstm

optuna = pytest.importorskip("optuna")


def _train_cfg(tmp_path) -> dict:
    return {
        "lr": 1e-3,
        "weight_decay": 0.0,
        "max_epochs": 4,
        "patience": 10,
        "min_epochs": 0,
        "grad_clip": 1.0,
        "linex_b": 0.8,
        "model_path": str(tmp_path / "m.pt"),
    }


def test_train_lstm_epoch_callback_is_called_and_can_stop(tmp_path) -> None:
    X = torch.randn(32, 3, 2)
    y = torch.randn(32)
    loader = DataLoader(TensorDataset(X, y), batch_size=8)
    calls: list[tuple[int, float]] = []
    train_lstm(
        VolatilityLSTM(2, 2, 0.0), loader, X, y, _train_cfg(tmp_path),
        torch.device("cpu"), epoch_callback=lambda e, v: calls.append((e, v)),
        verbose=False,
    )
    assert [e for e, _ in calls] == [0, 1, 2, 3]

    class Stop(Exception):
        pass

    def stop(epoch: int, val: float) -> None:
        if epoch == 1:
            raise Stop

    with pytest.raises(Stop):
        train_lstm(
            VolatilityLSTM(2, 2, 0.0), loader, X, y, _train_cfg(tmp_path),
            torch.device("cpu"), epoch_callback=stop, verbose=False,
        )


def test_backtest_rebalance_every_holds_positions() -> None:
    rng = np.random.default_rng(0)
    ret = rng.normal(0.0005, 0.01, 60)
    pred = np.exp(rng.normal(np.log(0.2), 0.3, 12))
    bt = run_vol_timing_backtest(ret, pred, 0.2, cost_bps=10.0, rebalance_every=5)
    pos = (bt["ret_vol"] + 0) / np.expm1(ret)  # sin costos fuera del rebalanceo
    for k in range(12):
        block = slice(5 * k + 1, 5 * k + 5)
        np.testing.assert_allclose(pos[block], pos[block][0], rtol=1e-9)
    with pytest.raises(ValueError):
        run_vol_timing_backtest(ret, pred[:-1], 0.2, rebalance_every=5)


def test_backtest_rebalance_every_one_is_unchanged() -> None:
    rng = np.random.default_rng(1)
    ret = rng.normal(0.0, 0.01, 80)
    pred = np.exp(rng.normal(np.log(0.2), 0.3, 80))
    a = run_vol_timing_backtest(ret, pred, 0.2, cost_bps=5.0)
    b = run_vol_timing_backtest(ret, pred, 0.2, cost_bps=5.0, rebalance_every=1)
    np.testing.assert_array_equal(a["ret_vol"], b["ret_vol"])


def test_run_lstm_hpo_smoke(tmp_path) -> None:
    from thesis.volatility_hpo import (
        best_params,
        run_lstm_hpo,
        select_horizon,
        summarize_hpo,
    )

    factory = BarExperimentFactory(make_5min(160), base_minutes=5)
    base_cfg = {
        "features": FEATURES,
        "train_end": "2019-04-30",
        "val_end": "2019-06-28",
        "pca_components": 0.95,
        "train_stride": 13,
        "linex_b": 0.8,
        "min_epochs": 1,
        "max_epochs": 2,
        "patience": 2,
        "grad_clip": 1.0,
        "seed": 0,
    }
    space = {
        "bar_minutes": [130, 390],
        "lookback_days": [1, 2],
        "hidden": [2, 3],
        "dropout": (0.0, 0.2),
        "lr": (1e-3, 3e-3),
        "weight_decay": (1e-6, 1e-4),
        "batch_size": [16],
    }
    studies = run_lstm_hpo(
        factory, base_cfg, horizons=[1, 5], n_trials=2, storage_dir=tmp_path,
        space=space, alphas=(1.0,), device=torch.device("cpu"),
    )
    assert set(studies) == {1, 5}
    summary = summarize_hpo(studies)
    assert {"skill_lstm", "skill_lineal", "r2_lstm", "sharpe_lstm"} <= set(summary.columns)
    H = select_horizon(summary)
    params = best_params(studies, H)
    assert params["forecast_horizon"] == H
    assert (tmp_path / "hpo_trials.csv").exists()

    # Reanudar no repite trials ya terminados.
    again = run_lstm_hpo(
        factory, base_cfg, horizons=[1], n_trials=2, storage_dir=tmp_path,
        space=space, alphas=(1.0,), device=torch.device("cpu"),
    )
    assert len(again[1].trials) == 2
