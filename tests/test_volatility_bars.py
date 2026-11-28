"""Tests para ``thesis.volatility_bars`` con barras sintéticas de 5 minutos.

No requieren red ni credenciales: las barras incluyen horario extendido
(04:00–19:55) para comprobar el filtro de sesión regular.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from thesis.volatility_bars import (
    BarExperimentFactory,
    bars_per_session,
    compute_bar_features,
    forward_log_vol_target,
    make_bar_sequences,
    resample_session_bars,
    sequence_gram,
    valid_bar_minutes,
)
from thesis.volatility_intraday import (
    aggregate_intraday_to_daily,
    compute_log_vol_target_from_intraday_daily,
    compute_volatility_features_from_intraday_daily,
)
from thesis.volatility_models import LinearLagModel, WindowBatchLoader

FEATURES = [
    "rv_daily",
    "rv_weekly",
    "rv_monthly",
    "vol_ratio",
    "gap",
    "parkinson_vol",
    "gk_vol",
    "rsi_14",
    "rel_volume",
    "volume_trend",
    "intraday_range",
    "skew_5",
    "mean_ret_5",
]


def make_5min(n_days: int = 90, seed: int = 0, extended: bool = True) -> pd.DataFrame:
    """Barras de 5 minutos en días hábiles; con ``extended`` de 04:00 a 20:00."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-01-02", periods=n_days)
    start, periods = ("04:00:00", 192) if extended else ("09:30:00", 78)
    offsets = pd.timedelta_range(start, periods=periods, freq="5min")
    index = pd.DatetimeIndex([d + o for d in days for o in offsets])
    n = len(index)
    # Volatilidad que varía por día para que haya señal.
    day_vol = np.repeat(np.exp(rng.normal(-6.5, 0.4, n_days)), periods)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 1.0, n) * day_vol))
    open_ = close * np.exp(rng.normal(0.0, 0.3, n) * day_vol)
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.5, n)) * day_vol)
    low = np.minimum(open_, close) / np.exp(np.abs(rng.normal(0, 0.5, n)) * day_vol)
    volume = rng.integers(1_000, 10_000, n).astype(float)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def test_valid_bar_minutes_divide_session() -> None:
    assert valid_bar_minutes(5) == [5, 10, 15, 30, 65, 130, 195, 390]
    assert bars_per_session(30) == 13
    with pytest.raises(ValueError):
        bars_per_session(60)


def test_resample_rejects_incompatible_bars() -> None:
    df = make_5min(3)
    with pytest.raises(ValueError):
        resample_session_bars(df, 60)
    with pytest.raises(ValueError):
        resample_session_bars(df, 65, base_minutes=15)


def test_resample_drops_extended_hours_and_aggregates() -> None:
    df = make_5min(3)
    bars = resample_session_bars(df, 30)
    assert len(bars) == 3 * 13
    assert bars.index.min().time() == pd.Timestamp("09:30").time()
    assert bars.index.max().time() == pd.Timestamp("15:30").time()

    rth = df.between_time("09:30", "16:00", inclusive="left")
    first = rth.loc["2019-01-03 09:30":"2019-01-03 09:55"]
    row = bars.loc["2019-01-03 09:30"]
    assert row["Open"] == first["Open"].iloc[0]
    assert row["Close"] == first["Close"].iloc[-1]
    assert row["Volume"] == first["Volume"].sum()
    # Primera barra de la sesión: el salto overnight no entra en rv_bar.
    r = np.log(first["Close"] / first["Close"].shift(1)).iloc[1:]
    assert row["rv_bar"] == pytest.approx((r**2).sum(), rel=1e-12)


@pytest.mark.parametrize("bar_minutes", [5, 15, 65, 390])
def test_rv_bar_sums_to_daily_rv(bar_minutes: int) -> None:
    df = make_5min(5)
    bars = resample_session_bars(df, bar_minutes)
    daily = aggregate_intraday_to_daily(df)
    by_day = bars.groupby("session")["rv_bar"].sum()
    np.testing.assert_allclose(by_day.to_numpy(), daily["rv_intraday"].to_numpy(), rtol=1e-10)


def test_daily_bars_reproduce_daily_pipeline() -> None:
    """Con una barra por sesión, features y target coinciden con el diario."""
    df = make_5min(60)
    bars = resample_session_bars(df, 390)
    feat = compute_bar_features(bars, 1)[FEATURES]
    daily = aggregate_intraday_to_daily(df)
    ref = compute_volatility_features_from_intraday_daily(daily)[FEATURES]
    np.testing.assert_allclose(feat.to_numpy(), ref.to_numpy(), rtol=1e-10, equal_nan=True)

    y_bar = forward_log_vol_target(bars["rv_bar"], 5, 5).to_numpy()
    y_day = compute_log_vol_target_from_intraday_daily(daily, 5).to_numpy()
    np.testing.assert_allclose(y_bar, y_day, rtol=1e-10, equal_nan=True)


def test_bar_target_at_close_equals_daily_target() -> None:
    df = make_5min(30)
    bars = resample_session_bars(df, 30)
    y_bar = forward_log_vol_target(bars["rv_bar"], 5 * 13, 5)
    closes = y_bar[bars["slot"] == 12].to_numpy()
    y_day = compute_log_vol_target_from_intraday_daily(aggregate_intraday_to_daily(df), 5)
    np.testing.assert_allclose(closes, y_day.to_numpy(), rtol=1e-10, equal_nan=True)


def test_bar_features_are_causal() -> None:
    """Las features de una barra no cambian al quitar las barras posteriores."""
    df = make_5min(40)
    full = compute_bar_features(resample_session_bars(df, 30), 13)
    cut = full.index[13 * 30 + 5]
    # Se corta al final de la barra ``cut`` (su última barra base empieza a +25 min).
    end = cut + pd.Timedelta(minutes=25)
    partial = compute_bar_features(resample_session_bars(df.loc[:end], 30), 13)
    pd.testing.assert_frame_equal(full.loc[:cut], partial, check_freq=False)


def test_gap_and_rel_volume_intraday_definitions() -> None:
    df = make_5min(30)
    bars = resample_session_bars(df, 65)
    feat = compute_bar_features(bars, 6)
    # El gap es el mismo en todas las barras de una sesión.
    assert (feat["gap"].groupby(bars["session"]).nunique().iloc[1:] == 1).all()
    # rel_volume compara con la media del mismo slot en 20 sesiones.
    i = bars.index[-1]
    same_slot = bars.loc[bars["slot"] == bars.loc[i, "slot"], "Volume"].iloc[-20:]
    expected = np.log(bars.loc[i, "Volume"] / same_slot.mean())
    assert feat.loc[i, "rel_volume"] == pytest.approx(expected, rel=1e-9)


def test_make_bar_sequences_and_loader() -> None:
    X = np.arange(40, dtype=np.float32).reshape(20, 2)
    origins = np.array([4, 9, 19])
    seq = make_bar_sequences(X, origins, 5)
    assert seq.shape == (3, 5, 2)
    np.testing.assert_array_equal(seq[1], X[5:10])
    with pytest.raises(ValueError):
        make_bar_sequences(X, np.array([2]), 5)

    y = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    batches = list(WindowBatchLoader(X, origins, y, 5, batch_size=3, shuffle=False))
    assert len(batches) == 1
    np.testing.assert_array_equal(batches[0][0].numpy(), seq)


def test_sequence_gram_matches_linear_lag_model() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)).astype(np.float32)
    origins = np.arange(9, 200)
    y = rng.normal(size=len(origins))
    seq = make_bar_sequences(X, origins, 10)
    ztz, zty = sequence_gram(X, origins, 10, y, chunk=37)
    direct = LinearLagModel().fit(seq, y)
    gram = LinearLagModel().fit_gram(ztz, zty)
    np.testing.assert_allclose(gram.coef_, direct.coef_, rtol=1e-6, atol=1e-8)
    ridge = LinearLagModel(alpha=100.0).fit_gram(ztz, zty)
    assert np.linalg.norm(ridge.coef_[1:]) < np.linalg.norm(direct.coef_[1:])


@pytest.fixture(scope="module")
def factory() -> BarExperimentFactory:
    return BarExperimentFactory(make_5min(160), base_minutes=5)


def _build(factory: BarExperimentFactory, **kw):
    args = {
        "bar_minutes": 65,
        "horizon": 5,
        "lookback_days": 2,
        "features": FEATURES,
        "train_end": "2019-04-30",
        "val_end": "2019-06-28",
        "pca_components": 0.95,
        "seed": 0,
    }
    args.update(kw)
    return factory.build(**args)


def test_experiment_eval_origins_are_non_overlapping(factory) -> None:
    exp = _build(factory, horizon=5)
    sessions = factory.daily.index
    for split in ("val", "test"):
        pos = sessions.get_indexer(exp["dates"][split])
        assert (np.diff(pos) == 5).all()
        # El backtest cubre exactamente los bloques d+1 … d+H.
        assert len(exp["backtest"][split]["ret"]) == 5 * len(pos)
    assert exp["dates"]["val"].max() <= pd.Timestamp("2019-06-28")


def test_experiment_purges_train_labels(factory) -> None:
    exp = _build(factory, horizon=5)
    b = exp["bars_per_day"]
    last_train_bar = np.searchsorted(
        exp["bar_index"], pd.Timestamp("2019-05-01"), side="left"
    ) - 1
    assert exp["origins"]["train"].max() + 5 * b <= last_train_bar
    assert not np.isnan(exp["y_log"]["train"]).any()


def test_experiment_eval_dates_do_not_depend_on_bars_or_lookback(factory) -> None:
    a = _build(factory, bar_minutes=65, lookback_days=1)
    b = _build(factory, bar_minutes=390, lookback_days=5)
    c = _build(factory, bar_minutes=30, lookback_days=3, train_stride=4)
    for split in ("val", "test"):
        assert a["dates"][split].equals(b["dates"][split])
        assert a["dates"][split].equals(c["dates"][split])
        np.testing.assert_allclose(a["y_log"][split], b["y_log"][split])
    assert len(c["origins"]["train"]) < len(a["origins"]["train"])


def test_experiment_scaler_uses_train_only(factory) -> None:
    exp = _build(factory, pca_components=None)
    n_train_bars = int((exp["bar_index"] < pd.Timestamp("2019-05-01")).sum())
    X_tr = exp["X"][:n_train_bars]
    np.testing.assert_allclose(X_tr.mean(axis=0), 0.0, atol=1e-4)
