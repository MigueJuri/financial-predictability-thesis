"""Barras intradía de tamaño configurable para pronosticar volatilidad.

Generaliza el pipeline diario de :mod:`thesis.volatility_intraday` a barras
de ``bar_minutes`` minutos, ancladas a la apertura de la sesión regular
(09:30).  Se parte de barras base finas (p. ej. 5 minutos) y se agregan a la
barra pedida, que debe dividir la sesión de 390 minutos y ser múltiplo de la
base.  Con ``bar_minutes=390`` (una barra por sesión) todo coincide con el
pipeline diario.

Convenciones
------------
* El timestamp de cada barra es su **inicio**, en hora local del mercado y
  sin zona horaria (como en :mod:`thesis.volatility_intraday`).
* ``rv_bar`` es la suma de los retornos logarítmicos al cuadrado de las
  barras base **dentro** de la barra, sin el salto overnight de la primera
  barra de la sesión.  La suma de ``rv_bar`` en una sesión es exactamente
  ``rv_intraday`` del agregado diario, para cualquier tamaño de barra.
* Las ventanas de las features están en **sesiones** (5, 14, 20 y 22) y se
  convierten a barras multiplicándolas por ``bars_per_day``.
* Los orígenes de pronóstico de entrenamiento son **todas las barras** (o una
  de cada ``train_stride``).  Los de validación y test son el **cierre de una
  de cada ``horizon`` sesiones**, de modo que las ventanas forward no se
  solapan.  Desde el cierre de la sesión ``d`` se pronostica la volatilidad
  realizada de ``d+1 … d+H``.
* Las secuencias pueden usar barras anteriores al inicio de su partición:
  son entradas causales (el escalador y el PCA se ajustan solo con train), y
  así las fechas de validación y test no dependen del ``lookback``.

Unidades
--------
Varianzas por barra sin anualizar; el target es el **log de la volatilidad
anualizada**, ``log sqrt(252 / H · Σ RV)``, igual que en el módulo diario.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from thesis.config import TRADING_DAYS
from thesis.volatility import (
    OHLCV_COLUMNS,
    compute_volatility_features,
    pca_splits,
    scale_splits,
    validate_ohlcv,
)
from thesis.volatility_intraday import (
    SESSION_MINUTES,
    aggregate_intraday_to_daily,
    compute_log_vol_target_from_intraday_daily,
    compute_volatility_features_from_intraday_daily,
    filter_regular_session,
    overwrite_rv_features,
)

#: Minutos entre la medianoche y la apertura de la sesión regular (09:30).
_OPEN_MINUTE: int = 9 * 60 + 30

#: Medidas realizadas por barra (además de ``rv_bar``) que añade
#: :func:`resample_session_bars` a partir de los retornos base.
BAR_MEASURES: tuple[str, ...] = (
    "rsp_bar",
    "rsn_bar",
    "bpv_bar",
    "r3_bar",
    "r4_bar",
    "n_ret",
)

#: Las 13 features originales de :func:`compute_bar_features`.
BASE_FEATURES: tuple[str, ...] = (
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
)

#: Features de :func:`compute_extended_bar_features`, por grupo.
EXTENDED_FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "RV multiescala": (
        "rv_1d", "rv_2d", "rv_10d", "rv_66d", "rv_126d", "rv_252d",
        "rv_sod", "rv_sod_rel",
    ),
    "Semivarianzas": (
        "rsp_1d", "rsp_5d", "rsp_22d", "rsn_1d", "rsn_5d", "rsn_22d",
        "sj_1d", "sj_5d",
    ),
    "Saltos": (
        "bpv_1d", "bpv_5d", "bpv_22d", "jv_1d", "jv_5d", "jv_22d",
        "jump_ratio_5d",
    ),
    "Momentos realizados": (
        "rq_1d", "rq_5d", "rskew_1d", "rskew_5d", "rskew_22d",
        "rkurt_1d", "rkurt_22d",
    ),
    "Rangos": (
        "pk_1d", "pk_5d", "pk_66d", "gk_1d", "gk_5d", "gk_66d",
        "rs_1d", "rs_5d", "rs_22d", "rs_66d", "yz_22d", "yz_66d",
    ),
    "Diarias": (
        "overnight_ret", "overnight_sq_1d", "overnight_sq_5d", "overnight_sq_22d",
        "cc_vol_5d", "cc_vol_22d", "cc_vol_66d", "cc_vol_252d", "daily_range",
    ),
    "Régimen": (
        "vov_22d", "vov_66d", "rv_z_252d", "rv_pct_252d",
        "rv_ratio_1_22", "rv_ratio_5_66", "rv_ratio_22_252",
    ),
    "Retornos": (
        "ret_1d", "ret_5d", "ret_22d", "ret_66d", "ret_252d",
        "lev_neg_1d", "lev_neg_5d", "lev_neg_22d",
        "drawdown_252d", "ma_dist_50d", "ma_dist_200d", "rsi_5", "rsi_22",
    ),
    "Volumen": (
        "log_volume", "rel_volume_5d", "rel_volume_66d", "amihud_5d", "amihud_22d",
    ),
    "Calendario": ("slot_sin", "slot_cos", "dow_sin", "dow_cos", "month_end"),
    "VIX": (
        "vix", "vix9d", "vix3m", "vix_slope", "vix9d_slope", "vrp",
        "vix_chg_1d", "vix_chg_5d",
    ),
}

#: Nombres de todas las features nuevas (sin las de VIX si no hay mercado).
EXTENDED_FEATURES: tuple[str, ...] = tuple(
    f for group in EXTENDED_FEATURE_GROUPS.values() for f in group
)

#: Conjunto completo: las 13 originales más las ampliadas.
ALL_BAR_FEATURES: tuple[str, ...] = (*BASE_FEATURES, *EXTENDED_FEATURES)

#: Features ampliadas estrictamente positivas: siempre se comprimen en log.
EXT_LOG_COLS: tuple[str, ...] = (
    "rv_1d", "rv_2d", "rv_10d", "rv_66d", "rv_126d", "rv_252d",
    "rv_sod", "rv_sod_rel",
    "rsp_1d", "rsp_5d", "rsp_22d", "rsn_1d", "rsn_5d", "rsn_22d",
    "bpv_1d", "bpv_5d", "bpv_22d",
    "rq_1d", "rq_5d", "rkurt_1d", "rkurt_22d",
    "pk_1d", "pk_5d", "pk_66d", "gk_1d", "gk_5d", "gk_66d",
    "rs_1d", "rs_5d", "rs_22d", "rs_66d", "yz_22d", "yz_66d",
    "overnight_sq_1d", "overnight_sq_5d", "overnight_sq_22d",
    "cc_vol_5d", "cc_vol_22d", "cc_vol_66d", "cc_vol_252d", "daily_range",
    "vov_22d", "vov_66d",
    "rv_ratio_1_22", "rv_ratio_5_66", "rv_ratio_22_252",
    "rel_volume_5d", "rel_volume_66d", "amihud_5d", "amihud_22d",
)

#: Columnas de ``market`` que usa :func:`compute_extended_bar_features`.
VIX_COLUMNS: tuple[str, ...] = ("vix", "vix9d", "vix3m")

_EPS: float = 1e-12


def valid_bar_minutes(base_minutes: int = 5) -> list[int]:
    """Tamaños de barra que dividen la sesión y son múltiplos de la base.

    Parameters
    ----------
    base_minutes : int
        Minutos de la barra base descargada.

    Returns
    -------
    list[int]
        Por ejemplo ``[5, 10, 15, 30, 65, 130, 195, 390]`` para base 5.
    """
    return [
        m
        for m in range(base_minutes, SESSION_MINUTES + 1, base_minutes)
        if SESSION_MINUTES % m == 0
    ]


def bars_per_session(bar_minutes: int) -> int:
    """Barras de ``bar_minutes`` en una sesión regular completa."""
    if bar_minutes <= 0 or SESSION_MINUTES % bar_minutes:
        raise ValueError(
            f"bar_minutes={bar_minutes} no divide la sesión de {SESSION_MINUTES} min."
        )
    return SESSION_MINUTES // bar_minutes


def resample_session_bars(
    df: pd.DataFrame,
    bar_minutes: int,
    base_minutes: int = 5,
) -> pd.DataFrame:
    """Agrega barras base a barras de ``bar_minutes`` ancladas a las 09:30.

    Parameters
    ----------
    df : pd.DataFrame
        Barras base OHLCV (puede incluir horario extendido: se filtra).
    bar_minutes : int
        Tamaño de la barra de salida; debe dividir 390 y ser múltiplo de
        ``base_minutes``.
    base_minutes : int
        Tamaño de las barras de ``df``.

    Returns
    -------
    pd.DataFrame
        Columnas ``Open, High, Low, Close, Volume, rv_bar, session, slot`` y
        las medidas de :data:`BAR_MEASURES`, indexadas por el inicio de cada
        barra.  ``session`` es la fecha de la sesión y ``slot`` la posición
        de la barra dentro de ella (0, 1, …).  Las medidas (como ``rv_bar``)
        excluyen el salto overnight y suman por sesión al valor diario:
        ``rsp_bar``/``rsn_bar`` (semivarianzas, Σr² con r>0 / r<0),
        ``bpv_bar`` (variación bipotencia, (π/2)·Σ|r_i||r_{i-1}|, con el par
        que cruza la frontera de barra asignado a la barra de ``r_i``),
        ``r3_bar``/``r4_bar`` (Σr³, Σr⁴) y ``n_ret`` (nº de retornos).

    Raises
    ------
    ValueError
        Si ``bar_minutes`` no es compatible con la sesión o con la base.
    """
    bars_per_session(bar_minutes)
    if bar_minutes % base_minutes:
        raise ValueError(
            f"bar_minutes={bar_minutes} no es múltiplo de la base ({base_minutes} min)."
        )

    df = filter_regular_session(validate_ohlcv(df))
    session = df.index.normalize()
    minutes = (df.index - session) / pd.Timedelta(minutes=1) - _OPEN_MINUTE
    slot = (np.asarray(minutes) // bar_minutes).astype(int)

    # Retornos dentro de la sesión: el de la primera barra base del día es el
    # salto overnight y se excluye (como en ``aggregate_intraday_to_daily``).
    log_ret = np.log(df["Close"] / df["Close"].shift(1))
    first = pd.Series(session, index=df.index).ne(
        pd.Series(session, index=df.index).shift(1)
    )
    r = log_ret.mask(first)
    r2 = r**2
    # Bipotencia: |r_i||r_{i-1}| con ambos retornos dentro de la sesión
    # (el producto con el overnight o con la sesión anterior queda en NaN).
    bp = (np.pi / 2.0) * r.abs() * r.abs().shift(1)

    frame = df.assign(
        r2=r2.to_numpy(),
        rp2=r2.where(r > 0, 0.0).where(r.notna()).to_numpy(),
        rn2=r2.where(r < 0, 0.0).where(r.notna()).to_numpy(),
        bp=bp.to_numpy(),
        r3=(r**3).to_numpy(),
        r4=(r**4).to_numpy(),
        has_r=r.notna().astype(float).to_numpy(),
        session=session,
        slot=slot,
    )
    bars = (
        frame.groupby(["session", "slot"], sort=True)
        .agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
            rv_bar=("r2", "sum"),
            rsp_bar=("rp2", "sum"),
            rsn_bar=("rn2", "sum"),
            bpv_bar=("bp", "sum"),
            r3_bar=("r3", "sum"),
            r4_bar=("r4", "sum"),
            n_ret=("has_r", "sum"),
        )
        .reset_index()
    )
    bars.index = pd.DatetimeIndex(
        bars["session"]
        + pd.to_timedelta(_OPEN_MINUTE + bars["slot"] * bar_minutes, unit="min"),
        name="timestamp",
    )
    return bars[[*OHLCV_COLUMNS, "rv_bar", "session", "slot", *BAR_MEASURES]]


def compute_bar_features(
    bars: pd.DataFrame, bars_per_day: int, log_features: bool = True
) -> pd.DataFrame:
    """Las 13 features de volatilidad calculadas sobre barras.

    Reutiliza :func:`thesis.volatility.compute_volatility_features` con las
    ventanas escaladas a barras y sustituye:

    * ``rv_daily``, ``rv_weekly``, ``rv_monthly``, ``vol_ratio``: a partir
      de ``rv_bar`` (:func:`thesis.volatility_intraday.overwrite_rv_features`);
      ``rv_daily`` es la RV de la propia barra.
    * ``gap``: gap overnight de la sesión, propagado a todas sus barras (se
      conoce desde la apertura).
    * ``rel_volume``: volumen frente a la media de las últimas 20 sesiones
      **en el mismo slot**, para quitar la estacionalidad intradía.

    Con ``bars_per_day=1`` el resultado coincide con
    :func:`thesis.volatility_intraday.compute_volatility_features_from_intraday_daily`.

    Parameters
    ----------
    bars : pd.DataFrame
        Salida de :func:`resample_session_bars`.
    bars_per_day : int
        Barras por sesión completa.
    log_features : bool
        ``False`` deja las features estrictamente positivas (RV, Parkinson,
        volumen relativo, etc.) en su escala original, sin log.

    Returns
    -------
    pd.DataFrame
        Features causales indexadas como ``bars`` (primeras filas con
        ``NaN`` por warm-up).
    """
    b = int(bars_per_day)
    feat = compute_volatility_features(
        bars[list(OHLCV_COLUMNS)], bars_per_day=b, log_features=log_features
    )
    feat = overwrite_rv_features(
        feat, bars["rv_bar"], bars_per_day=b, log_features=log_features
    )

    session = bars["session"]
    first = session.ne(session.shift(1))
    prev_close = bars["Close"].shift(1)
    gap_open = ((bars["Open"] - prev_close) / prev_close).where(first)
    feat["gap"] = gap_open.groupby(session).transform("first")

    volume = bars["Volume"].astype(float)
    slot_mean = volume.groupby(bars["slot"]).transform(
        lambda s: s.rolling(20, min_periods=20).mean()
    )
    # Misma compresión log que ``rel_volume`` en el módulo diario (LOG_COLS).
    rel_volume = volume / (slot_mean + 1e-10)
    feat["rel_volume"] = (
        np.log(rel_volume.clip(lower=1e-12)) if log_features else rel_volume
    )
    return feat


def _rsi(close: pd.Series, window: int) -> pd.Series:
    """RSI de ``window`` periodos normalizado a ``[0, 1]`` (como ``rsi_14``)."""
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window, min_periods=window).mean()
    return 1.0 - 1.0 / (1.0 + gain / (loss + 1e-10))


def _daily_context(
    daily: pd.DataFrame, market: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features diarias, separadas en conocidas en la apertura y al cierre.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(at_open, at_close)`` indexados por sesión.  ``at_open`` solo usa
        información disponible en la apertura de ``d`` (el gap overnight);
        ``at_close`` usa el cierre de ``d`` y debe desplazarse una sesión
        antes de usarse en las barras de ``d``.
    """
    close = daily["Close"]
    cc_ret = np.log(close / close.shift(1))
    overnight = np.log(daily["Open"] / close.shift(1))
    on_sq = overnight**2
    at_open = pd.DataFrame(
        {
            "overnight_ret": overnight,
            "overnight_sq_1d": on_sq,
            "overnight_sq_5d": on_sq.rolling(5, min_periods=5).mean(),
            "overnight_sq_22d": on_sq.rolling(22, min_periods=22).mean(),
        },
        index=daily.index,
    )

    rv = daily["rv_intraday"]
    log_rv = np.log(rv.clip(lower=_EPS))
    at_close = pd.DataFrame(index=daily.index)
    for k in (5, 22, 66, 252):
        at_close[f"cc_vol_{k}d"] = cc_ret.rolling(k, min_periods=k).std() * np.sqrt(
            TRADING_DAYS
        )
    at_close["daily_range"] = np.log(daily["High"] / daily["Low"])
    for k in (22, 66):
        at_close[f"vov_{k}d"] = log_rv.rolling(k, min_periods=k).std()
    mu = log_rv.rolling(252, min_periods=252).mean()
    sd = log_rv.rolling(252, min_periods=252).std()
    at_close["rv_z_252d"] = (log_rv - mu) / (sd + _EPS)
    at_close["rv_pct_252d"] = rv.rolling(252, min_periods=252).rank(pct=True)
    for k in (50, 200):
        at_close[f"_ma_{k}"] = close.rolling(k, min_periods=k).mean()

    if market is not None:
        missing = set(VIX_COLUMNS) - set(market.columns)
        if missing:
            raise ValueError(f"Faltan columnas del VIX en 'market': {missing}")
        m = market[list(VIX_COLUMNS)].copy()
        m.index = pd.DatetimeIndex(m.index).normalize()
        m = m[~m.index.duplicated(keep="last")].sort_index()
        # Se alinea con las sesiones de SPY; huecos de calendario con ffill.
        m = m.reindex(m.index.union(daily.index)).ffill().reindex(daily.index)
        lv = np.log(m.clip(lower=_EPS))
        at_close["vix"] = lv["vix"]
        at_close["vix9d"] = lv["vix9d"]
        at_close["vix3m"] = lv["vix3m"]
        at_close["vix_slope"] = lv["vix3m"] - lv["vix"]
        at_close["vix9d_slope"] = lv["vix"] - lv["vix9d"]
        rv22_ann = TRADING_DAYS * rv.rolling(22, min_periods=22).mean()
        at_close["vrp"] = (m["vix"] / 100.0) ** 2 - rv22_ann
        at_close["vix_chg_1d"] = lv["vix"].diff(1)
        at_close["vix_chg_5d"] = lv["vix"].diff(5)
    return at_open, at_close


def compute_extended_bar_features(
    bars: pd.DataFrame,
    bars_per_day: int,
    daily: pd.DataFrame,
    market: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Conjunto ampliado de features causales por barra (:data:`EXTENDED_FEATURES`).

    Complementa a :func:`compute_bar_features` con varias escalas de tiempo
    (de una sesión a un año) y familias de estimadores; ver
    :data:`EXTENDED_FEATURE_GROUPS`.  Las ventanas están en sesiones ``k`` y
    abarcan las ``k · bars_per_day`` barras que terminan en la barra actual;
    las medidas acumuladas se dividen por ``k`` (varianza **por sesión**),
    de modo que en el cierre coinciden con las medidas diarias.

    Causalidad
    ----------
    * Medidas de barra: ventanas que terminan en la barra actual.
    * ``overnight_*``: conocidas desde la apertura de ``d`` (como ``gap``).
    * Diarias que usan el cierre (``cc_vol_*``, ``daily_range``, ``vov_*``,
      ``rv_z_252d``, ``rv_pct_252d``, medias móviles) y el VIX (cierra a las
      16:15, después del origen de las 16:00): sesión ``d-1`` (``shift(1)``).
    * Calendario: determinista (``month_end`` con días hábiles).

    Unidades
    --------
    Varianzas por sesión sin anualizar (``rv_*``, ``rsp_*``, ``rsn_*``,
    ``bpv_*``, rangos), ``jv_*`` y ``cc_vol_*`` en volatilidad anualizada,
    retornos logarítmicos, VIX en log de puntos.  Las columnas de
    :data:`EXT_LOG_COLS` se devuelven **siempre** en log.

    Parameters
    ----------
    bars : pd.DataFrame
        Salida de :func:`resample_session_bars` (con :data:`BAR_MEASURES`).
    bars_per_day : int
        Barras por sesión completa.
    daily : pd.DataFrame
        Agregado diario (:func:`thesis.volatility_intraday.aggregate_intraday_to_daily`)
        de las mismas barras base.
    market : pd.DataFrame | None
        Cierres diarios del VIX con columnas :data:`VIX_COLUMNS`.  Si es
        ``None`` se omiten las features del grupo ``"VIX"``.

    Returns
    -------
    pd.DataFrame
        Features indexadas como ``bars`` (``NaN`` en el warm-up, ~253
        sesiones).
    """
    b = int(bars_per_day)
    session = bars["session"]
    slot = bars["slot"]
    close = bars["Close"]
    feat: dict[str, pd.Series] = {}

    def roll(s: pd.Series, k: int) -> pd.Series:
        """Suma rodante de las ``k`` sesiones (``k · b`` barras) previas."""
        return s.rolling(k * b, min_periods=k * b).sum()

    def per_slot(s: pd.Series, k: int, lag: int = 0) -> pd.Series:
        """Media de ``k`` sesiones en el mismo slot (opcionalmente rezagada)."""
        return s.groupby(slot).transform(
            lambda x: x.shift(lag).rolling(k, min_periods=k).mean()
        )

    # --- RV multiescala ---
    rv = bars["rv_bar"]
    rv_k = {k: roll(rv, k) / k for k in (1, 2, 5, 10, 22, 66, 126, 252)}
    for k in (1, 2, 10, 66, 126, 252):
        feat[f"rv_{k}d"] = rv_k[k]
    rv_sod = rv.groupby(session).cumsum()
    feat["rv_sod"] = rv_sod
    feat["rv_sod_rel"] = rv_sod / (per_slot(rv_sod, 22, lag=1) + 1e-10)

    # --- Semivarianzas y saltos ---
    for k in (1, 5, 22):
        feat[f"rsp_{k}d"] = roll(bars["rsp_bar"], k) / k
        feat[f"rsn_{k}d"] = roll(bars["rsn_bar"], k) / k
    for k in (1, 5):
        feat[f"sj_{k}d"] = (feat[f"rsp_{k}d"] - feat[f"rsn_{k}d"]) / (rv_k[k] + _EPS)
    for k in (1, 5, 22):
        bpv = roll(bars["bpv_bar"], k) / k
        feat[f"bpv_{k}d"] = bpv
        feat[f"jv_{k}d"] = np.sqrt(TRADING_DAYS * (rv_k[k] - bpv).clip(lower=0))
    bpv5 = feat["bpv_5d"]
    feat["jump_ratio_5d"] = ((rv_k[5] - bpv5) / (rv_k[5] + _EPS)).clip(lower=0)

    # --- Cuarticidad y momentos realizados ---
    n_ret, r2s = bars["n_ret"], rv
    for k in (1, 5):
        feat[f"rq_{k}d"] = (roll(n_ret, k) / 3.0) * roll(bars["r4_bar"], k) / k**2
    for k in (1, 5, 22):
        s2 = roll(r2s, k)
        feat[f"rskew_{k}d"] = (
            np.sqrt(roll(n_ret, k)) * roll(bars["r3_bar"], k) / (s2**1.5 + _EPS)
        )
    for k in (1, 22):
        s2 = roll(r2s, k)
        feat[f"rkurt_{k}d"] = roll(n_ret, k) * roll(bars["r4_bar"], k) / (s2**2 + _EPS)

    # --- Rangos con el OHLC de cada barra (varianza por sesión) ---
    hl = np.log(bars["High"] / bars["Low"])
    co = np.log(bars["Close"] / bars["Open"])
    ho, lo_ = np.log(bars["High"] / bars["Open"]), np.log(bars["Low"] / bars["Open"])
    hc, lc = np.log(bars["High"] / close), np.log(bars["Low"] / close)
    pk_bar = hl**2 / (4.0 * np.log(2.0))
    gk_bar = (0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2).clip(lower=0)
    rs_bar = hc * ho + lc * lo_
    for k in (1, 5, 66):
        feat[f"pk_{k}d"] = roll(pk_bar, k) / k
        feat[f"gk_{k}d"] = roll(gk_bar, k) / k
    for k in (1, 5, 22, 66):
        feat[f"rs_{k}d"] = roll(rs_bar, k) / k
    # Yang-Zhang: gap apertura-cierre previo (incluye el overnight en la
    # primera barra) + cierre-apertura + Rogers-Satchell, por barra · b.
    o_gap = np.log(bars["Open"] / close.shift(1))
    for k in (22, 66):
        n = k * b
        kappa = 0.34 / (1.34 + (n + 1) / (n - 1))
        var_o = o_gap.rolling(n, min_periods=n).var()
        var_c = co.rolling(n, min_periods=n).var()
        rs_mean = rs_bar.rolling(n, min_periods=n).mean()
        feat[f"yz_{k}d"] = b * (var_o + kappa * var_c + (1.0 - kappa) * rs_mean)

    # --- Ratios entre escalas ---
    feat["rv_ratio_1_22"] = rv_k[1] / (rv_k[22] + _EPS)
    feat["rv_ratio_5_66"] = rv_k[5] / (rv_k[66] + _EPS)
    feat["rv_ratio_22_252"] = rv_k[22] / (rv_k[252] + _EPS)

    # --- Retornos, apalancamiento y tendencia ---
    for k in (1, 5, 22, 66, 252):
        ret = np.log(close / close.shift(k * b))
        feat[f"ret_{k}d"] = ret
        if k in (1, 5, 22):
            feat[f"lev_neg_{k}d"] = ret.clip(upper=0)
    n_max = 252 * b
    feat["drawdown_252d"] = close / close.rolling(n_max, min_periods=n_max).max() - 1.0
    feat["rsi_5"] = _rsi(close, 5 * b)
    feat["rsi_22"] = _rsi(close, 22 * b)

    # --- Volumen y liquidez ---
    volume = bars["Volume"].astype(float)
    feat["log_volume"] = np.log1p(volume)
    for k in (5, 66):
        feat[f"rel_volume_{k}d"] = volume / (per_slot(volume, k) + 1e-10)
    bar_ret = np.log(close / close.shift(1)).abs()
    illiq = 1e9 * bar_ret / (close * volume + 1e-10)
    for k in (5, 22):
        feat[f"amihud_{k}d"] = illiq.rolling(k * b, min_periods=k * b).mean()

    # --- Calendario (determinista) ---
    sess = pd.DatetimeIndex(session)
    phase = 2.0 * np.pi * (slot.to_numpy() + 0.5) / b
    feat["slot_sin"] = pd.Series(np.sin(phase), index=bars.index)
    feat["slot_cos"] = pd.Series(np.cos(phase), index=bars.index)
    dow = 2.0 * np.pi * sess.dayofweek.to_numpy() / 5.0
    feat["dow_sin"] = pd.Series(np.sin(dow), index=bars.index)
    feat["dow_cos"] = pd.Series(np.cos(dow), index=bars.index)
    bdays_left = np.busday_count(
        sess.values.astype("datetime64[D]"),
        (sess + pd.offsets.BMonthEnd(0)).values.astype("datetime64[D]"),
    )
    feat["month_end"] = pd.Series((bdays_left <= 2).astype(float), index=bars.index)

    # --- Contexto diario y VIX, propagado a las barras de cada sesión ---
    at_open, at_close = _daily_context(daily, market)
    prev = at_close.shift(1)  # cierre de d-1: disponible en toda la sesión d

    def to_bars(s: pd.Series) -> pd.Series:
        return pd.Series(s.reindex(sess).to_numpy(), index=bars.index)

    for col in at_open.columns:
        feat[col] = to_bars(at_open[col])
    for col in prev.columns:
        if not col.startswith("_"):
            feat[col] = to_bars(prev[col])
    for k in (50, 200):
        feat[f"ma_dist_{k}d"] = close / to_bars(prev[f"_ma_{k}"]) - 1.0

    groups = dict(EXTENDED_FEATURE_GROUPS)
    if market is None:
        groups.pop("VIX")
    names = [f for g in groups.values() for f in g]
    out = pd.DataFrame({name: feat[name] for name in names}, index=bars.index)
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in EXT_LOG_COLS:
        out[col] = np.log(out[col].clip(lower=_EPS))
    return out


def forward_log_vol_target(
    rv: pd.Series,
    horizon_periods: int,
    horizon_days: int,
    annualize: int = TRADING_DAYS,
) -> pd.Series:
    """Log-volatilidad realizada anualizada de los próximos periodos.

    .. math::
        y_b = \\log\\sqrt{\\frac{A}{H}\\sum_{i=1}^{H \\cdot n_b} RV_{b+i}}

    En la última barra de una sesión completa equivale al target diario de
    las sesiones ``d+1 … d+H``.

    Parameters
    ----------
    rv : pd.Series
        Varianza realizada por periodo (barra o sesión).
    horizon_periods : int
        Periodos hacia adelante (``H * bars_per_day``).
    horizon_days : int
        Horizonte ``H`` en sesiones (para anualizar).
    annualize : int
        Sesiones por año.

    Returns
    -------
    pd.Series
        Target; los últimos ``horizon_periods`` valores son ``NaN``.
    """
    fwd = rv.rolling(horizon_periods, min_periods=horizon_periods).sum().shift(
        -horizon_periods
    )
    target = np.sqrt((annualize / horizon_days) * fwd)
    return np.log(target.clip(lower=1e-12)).rename("target_log_vol")


def make_bar_sequences(
    X: np.ndarray,
    origins: np.ndarray,
    lookback: int,
) -> np.ndarray:
    """Secuencias ``X[i - lookback + 1 : i + 1]`` para cada origen ``i``.

    Parameters
    ----------
    X : np.ndarray
        Features por barra, forma ``(n_bars, k)``.
    origins : np.ndarray
        Índices (enteros) de la última barra de cada secuencia.
    lookback : int
        Barras por secuencia.

    Returns
    -------
    np.ndarray
        Arreglo ``float32`` de forma ``(len(origins), lookback, k)``.
    """
    origins = np.asarray(origins, dtype=int)
    if len(origins) and origins.min() < lookback - 1:
        raise ValueError("Hay orígenes sin historia suficiente para el lookback.")
    windows = sliding_window_view(X, lookback, axis=0)  # (n - L + 1, k, L)
    seq = windows[origins - lookback + 1].transpose(0, 2, 1)
    return np.ascontiguousarray(seq, dtype=np.float32)


def sequence_gram(
    X: np.ndarray,
    origins: np.ndarray,
    lookback: int,
    y: np.ndarray,
    chunk: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Matrices ``Z'Z`` y ``Z'y`` del modelo lineal sobre secuencias aplanadas.

    ``Z`` es ``[1, vec(X_seq)]`` (constante + ``lookback * k`` rezagos), el
    mismo diseño que :class:`thesis.volatility_models.LinearLagModel`.  Se
    acumula por bloques para no materializar todas las secuencias.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(ZtZ, Zty)`` en ``float64``.
    """
    origins = np.asarray(origins, dtype=int)
    y = np.asarray(y, dtype=float)
    p = 1 + lookback * X.shape[1]
    ztz = np.zeros((p, p))
    zty = np.zeros(p)
    for start in range(0, len(origins), chunk):
        idx = origins[start : start + chunk]
        flat = make_bar_sequences(X, idx, lookback).reshape(len(idx), -1)
        z = np.column_stack([np.ones(len(idx)), flat.astype(float)])
        ztz += z.T @ z
        zty += z.T @ y[start : start + chunk]
    return ztz, zty


def _eval_origins(
    session_idx: np.ndarray,
    horizon: int,
    last_allowed: int,
    offset: int,
) -> np.ndarray:
    """Sesiones de evaluación: una de cada ``horizon``, sin salir del split."""
    sessions = session_idx[offset::horizon]
    return sessions[sessions + horizon <= last_allowed]


class BarExperimentFactory:
    """Construye experimentos de barras con caché por tamaño de barra.

    Remuestrear y calcular features es lo caro; el escalado, el PCA y los
    orígenes dependen del horizonte y del lookback y se rehacen en cada
    llamada a :meth:`build`.

    Parameters
    ----------
    df_base : pd.DataFrame
        Barras base OHLCV (p. ej. 5 minutos, con o sin horario extendido).
    base_minutes : int
        Minutos de la barra base.
    log_features : bool
        Si es ``False`` las 13 features originales positivas no se comprimen
        en log (las ampliadas de :data:`EXT_LOG_COLS` van siempre en log).
    market : pd.DataFrame | None
        Cierres diarios del VIX (:data:`VIX_COLUMNS`); ``None`` omite el
        grupo ``"VIX"`` de las features ampliadas.
    """

    def __init__(
        self,
        df_base: pd.DataFrame,
        base_minutes: int = 5,
        log_features: bool = True,
        market: pd.DataFrame | None = None,
    ) -> None:
        self.base_minutes = int(base_minutes)
        self.log_features = bool(log_features)
        self.market = market
        self.df_base = filter_regular_session(validate_ohlcv(df_base))
        self.daily = aggregate_intraday_to_daily(self.df_base, regular_session=False)
        self.daily_features = compute_volatility_features_from_intraday_daily(self.daily)
        self._bars: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def bars(self, bar_minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Barras y features (originales + ampliadas) para ``bar_minutes`` (cacheadas)."""
        if bar_minutes not in self._bars:
            bars = resample_session_bars(self.df_base, bar_minutes, self.base_minutes)
            b = bars_per_session(bar_minutes)
            base = compute_bar_features(bars, b, self.log_features)
            ext = compute_extended_bar_features(bars, b, self.daily, self.market)
            feat = pd.concat([base, ext], axis=1)
            self._bars[bar_minutes] = (bars, feat)
        return self._bars[bar_minutes]

    def build(
        self,
        *,
        bar_minutes: int,
        horizon: int,
        lookback_days: int,
        features: list[str],
        train_end: str,
        val_end: str,
        pca_components: float | None = 0.95,
        train_stride: int = 1,
        eval_offset: int = 0,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Arma arrays, orígenes y targets de un experimento.

        Parameters
        ----------
        bar_minutes : int
            Tamaño de barra de las secuencias.
        horizon : int
            Horizonte ``H`` en sesiones.
        lookback_days : int
            Historia de cada secuencia en sesiones
            (``lookback_bars = lookback_days * bars_per_day``).
        features : list[str]
            Columnas de :func:`compute_bar_features` que entran al modelo.
        train_end, val_end : str
            Últimas sesiones (inclusive) de train y de validación.
        pca_components : float | int | None
            Ver :func:`thesis.volatility.pca_splits`.
        train_stride : int
            Se usa uno de cada ``train_stride`` orígenes de train (contando
            desde el último, para conservar los cierres).
        eval_offset : int
            Primera sesión de evaluación dentro de val/test.
        seed : int | None
            Semilla del PCA.

        Returns
        -------
        dict[str, Any]
            ``X`` (features escaladas y proyectadas, ``(n_bars, k)``),
            ``origins``/``y_s``/``y_log``/``dates`` por partición
            (``train``, ``val``, ``test``), escaladores, PCA, matrices HAR,
            persistencia, retornos del backtest y metadatos.
        """
        H = int(horizon)
        b = bars_per_session(bar_minutes)
        L = int(lookback_days) * b
        bars, feat = self.bars(bar_minutes)

        missing = [f for f in features if f not in feat.columns]
        if missing:
            raise ValueError(
                f"Features desconocidas o no disponibles (¿falta 'market'?): {missing}"
            )
        if isinstance(pca_components, int) and pca_components > len(features):
            raise ValueError(
                f"pca_components={pca_components} supera las {len(features)} features."
            )

        # --- Warm-up: se descartan las barras iniciales con NaN ---
        Xdf = feat[list(features)]
        valid = Xdf.notna().all(axis=1).to_numpy()
        if not valid.any():
            raise ValueError("No hay barras con todas las features definidas.")
        start = int(np.argmax(valid))
        # NaN puntuales tras el warm-up (p. ej. skew de retornos constantes):
        # se rellenan con el último valor conocido (causal).
        Xdf = Xdf.iloc[start:].ffill()
        if Xdf.isna().any().any():
            raise ValueError("Quedan NaN en las features tras el warm-up.")
        bars = bars.iloc[start:]
        sess = pd.DatetimeIndex(bars["session"])
        n = len(bars)

        # --- Targets ---
        y_bar = forward_log_vol_target(bars["rv_bar"], H * b, H).to_numpy()
        y_day = compute_log_vol_target_from_intraday_daily(self.daily, H)

        # --- Particiones por sesión ---
        is_tr = np.asarray(sess <= pd.Timestamp(train_end))
        is_vl = np.asarray((sess > pd.Timestamp(train_end)) & (sess <= pd.Timestamp(val_end)))
        is_te = np.asarray(sess > pd.Timestamp(val_end))
        if not (is_tr.any() and is_vl.any() and is_te.any()):
            raise ValueError("Alguna partición quedó vacía; revisa train_end/val_end.")
        idx = np.arange(n)
        last_tr = int(idx[is_tr].max())

        # Cierre de sesión = última barra de cada sesión.
        is_close = np.r_[sess[1:] != sess[:-1], True]
        sessions = self.daily.index
        sess_pos = {d: i for i, d in enumerate(sessions)}
        close_idx = idx[is_close]
        close_sess = np.array([sess_pos[d] for d in sess[is_close]])

        def _split_sessions(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m = mask[is_close]
            return close_idx[m], close_sess[m]

        _, tr_sess = _split_sessions(is_tr)
        vl_close, vl_sess = _split_sessions(is_vl)
        te_close, te_sess = _split_sessions(is_te)

        # --- Orígenes de train: todas las barras con la ventana forward
        # dentro de train (purga de H·b barras) y con historia completa ---
        tr_orig = idx[is_tr & (idx >= L - 1) & (idx + H * b <= last_tr) & ~np.isnan(y_bar)]
        tr_orig = tr_orig[::-1][:: max(1, int(train_stride))][::-1]

        # --- Orígenes de val/test: una sesión de cada H, sin solapamiento ---
        y_day_arr = y_day.to_numpy()

        def _eval(
            close: np.ndarray, sess_i: np.ndarray, last: int
        ) -> tuple[np.ndarray, np.ndarray]:
            keep = _eval_origins(sess_i, H, last, int(eval_offset))
            pos = np.searchsorted(sess_i, keep)
            orig = close[pos]
            ok = (orig >= L - 1) & ~np.isnan(y_day_arr[keep])
            return orig[ok], keep[ok]

        vl_orig, vl_keep = _eval(vl_close, vl_sess, int(vl_sess.max()))
        te_orig, te_keep = _eval(te_close, te_sess, len(sessions) - 1)
        if len(vl_orig) < 2 or len(te_orig) < 2:
            raise ValueError("Muy pocos orígenes de evaluación para este horizonte.")

        # --- Escalado y PCA: ajuste solo con barras de train ---
        X_raw = Xdf.to_numpy(dtype=np.float32)
        tr_days = tr_sess[tr_sess + H <= int(tr_sess.max())]
        y_tr_day = y_day_arr[tr_days]
        y_tr_day = y_tr_day[~np.isnan(y_tr_day)].astype(np.float32)
        scaled = scale_splits(
            X_raw[is_tr],
            X_raw[is_vl],
            X_raw[is_te],
            y_tr_day,
            y_day_arr[vl_keep].astype(np.float32),
            y_day_arr[te_keep].astype(np.float32),
        )
        pcs = pca_splits(
            scaled["X_train"], scaled["X_val"], scaled["X_test"],
            n_components=pca_components, seed=seed,
        )
        X = np.concatenate([pcs["X_train"], pcs["X_val"], pcs["X_test"]]).astype(np.float32)
        y_scaler = scaled["y_scaler"]

        def _s(v: np.ndarray) -> np.ndarray:
            return y_scaler.transform(np.asarray(v, float).reshape(-1, 1)).ravel().astype(np.float32)

        y_log = {
            "train": y_bar[tr_orig].astype(np.float32),
            "val": y_day_arr[vl_keep].astype(np.float32),
            "test": y_day_arr[te_keep].astype(np.float32),
        }

        # --- HAR-RV diario (independiente de la barra) ---
        har_cols = ["rv_daily", "rv_weekly", "rv_monthly"]
        dfeat = self.daily_features[har_cols]
        har_ok = dfeat.notna().all(axis=1).to_numpy()[tr_days] & ~np.isnan(y_day_arr[tr_days])
        har_tr_days = tr_days[har_ok]

        # --- Persistencia: RV de las últimas H sesiones (incluida d) ---
        rv_day = self.daily["rv_intraday"]
        persist = np.sqrt((TRADING_DAYS / H) * rv_day.rolling(H, min_periods=H).sum())

        # --- Retornos diarios operados (sesiones d+1 … d+H de cada origen) ---
        close_ret = np.log(self.daily["Close"] / self.daily["Close"].shift(1))

        def _bt(keep: np.ndarray) -> dict[str, Any]:
            first, last = int(keep[0]) + 1, int(keep[-1]) + H
            return {
                "ret": close_ret.iloc[first : last + 1].to_numpy(),
                "dates": sessions[first : last + 1],
                "ret_warmup": close_ret.iloc[1:first].to_numpy(),
            }

        return {
            "bar_minutes": int(bar_minutes),
            "bars_per_day": b,
            "lookback_bars": L,
            "lookback_days": int(lookback_days),
            "horizon": H,
            "X": X,
            "bar_index": bars.index,
            "origins": {"train": tr_orig, "val": vl_orig, "test": te_orig},
            "y_log": y_log,
            "y_s": {k: _s(v) for k, v in y_log.items()},
            "dates": {
                "train": bars.index[tr_orig],
                "val": sessions[vl_keep],
                "test": sessions[te_keep],
            },
            "X_scaler": scaled["X_scaler"],
            "y_scaler": y_scaler,
            "pca": pcs["pca"],
            "explained_variance_ratio": pcs["explained_variance_ratio"],
            "har_X": {
                "train": dfeat.iloc[har_tr_days].reset_index(drop=True),
                "val": dfeat.iloc[vl_keep].reset_index(drop=True),
                "test": dfeat.iloc[te_keep].reset_index(drop=True),
            },
            "har_y_train": y_day_arr[har_tr_days],
            "har_cols": har_cols,
            "persistence": {
                "val": persist.to_numpy()[vl_keep],
                "test": persist.to_numpy()[te_keep],
            },
            # sigma_bar: mediana del TRAIN en espacio sigma (sin look-ahead).
            "sigma_bar": float(np.median(np.exp(y_tr_day)) + 1e-8),
            "backtest": {"val": _bt(vl_keep), "test": _bt(te_keep)},
        }
