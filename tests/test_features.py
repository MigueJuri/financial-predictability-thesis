"""Tests de los helpers de Sharpe ratio en ``thesis.features``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thesis.features import future_sharpe_ratio, past_sharpe_ratio


@pytest.fixture
def returns() -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(0.0005, 0.01, 60))


def _sharpe(x: np.ndarray, n: float = 252.0) -> float:
    return float(np.sqrt(n) * x.mean() / x.std(ddof=1))


def test_past_sharpe_uses_window_before_t(returns: pd.Series) -> None:
    w, t = 10, 30
    got = past_sharpe_ratio(returns, w).iloc[t]
    assert got == pytest.approx(_sharpe(returns.values[t - w:t]))


def test_future_sharpe_uses_window_after_t(returns: pd.Series) -> None:
    f, t = 7, 20
    got = future_sharpe_ratio(returns, tau_p=99, tau_f=f).iloc[t]
    assert got == pytest.approx(_sharpe(returns.values[t + 1:t + 1 + f]))


def test_annualisation_factor(returns: pd.Series) -> None:
    a = past_sharpe_ratio(returns, 10, periods_per_year=1.0)
    b = past_sharpe_ratio(returns, 10, periods_per_year=4.0)
    pd.testing.assert_series_equal(b, 2.0 * a)


def test_no_lookahead(returns: pd.Series) -> None:
    w, t = 10, 30
    past = past_sharpe_ratio(returns, w).iloc[t]
    fut = future_sharpe_ratio(returns, tau_p=w, tau_f=w).iloc[t]
    perturbed = returns.copy()
    perturbed.iloc[t:] += 1.0  # r_t y futuros
    assert past_sharpe_ratio(perturbed, w).iloc[t] == pytest.approx(past)
    perturbed = returns.copy()
    perturbed.iloc[: t + 1] -= 1.0  # r_{<=t}
    assert future_sharpe_ratio(perturbed, tau_p=w, tau_f=w).iloc[t] == pytest.approx(fut)


def test_nan_edges(returns: pd.Series) -> None:
    w = 10
    assert past_sharpe_ratio(returns, w).iloc[:w].isna().all()
    assert future_sharpe_ratio(returns, 0, w).iloc[-w:].isna().all()


def test_zero_volatility_uses_floor() -> None:
    r = pd.Series([0.01] * 20)
    s = past_sharpe_ratio(r, 5, sigma_floor=1e-6)
    assert np.isfinite(s.iloc[5:]).all()
