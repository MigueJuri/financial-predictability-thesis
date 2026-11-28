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
        Columnas ``Open, High, Low, Close, Volume, rv_bar, session, slot``,
        indexadas por el inicio de cada barra.  ``session`` es la fecha de la
        sesión y ``slot`` la posición de la barra dentro de ella (0, 1, …).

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
    r2 = (log_ret.mask(first)) ** 2

    frame = df.assign(r2=r2.to_numpy(), session=session, slot=slot)
    bars = (
        frame.groupby(["session", "slot"], sort=True)
        .agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
            rv_bar=("r2", "sum"),
        )
        .reset_index()
    )
    bars.index = pd.DatetimeIndex(
        bars["session"]
        + pd.to_timedelta(_OPEN_MINUTE + bars["slot"] * bar_minutes, unit="min"),
        name="timestamp",
    )
    return bars[[*OHLCV_COLUMNS, "rv_bar", "session", "slot"]]


def compute_bar_features(bars: pd.DataFrame, bars_per_day: int) -> pd.DataFrame:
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

    Returns
    -------
    pd.DataFrame
        Features causales indexadas como ``bars`` (primeras filas con
        ``NaN`` por warm-up).
    """
    b = int(bars_per_day)
    feat = compute_volatility_features(bars[list(OHLCV_COLUMNS)], bars_per_day=b)
    feat = overwrite_rv_features(feat, bars["rv_bar"], bars_per_day=b)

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
    feat["rel_volume"] = np.log((volume / (slot_mean + 1e-10)).clip(lower=1e-12))
    return feat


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
    """

    def __init__(self, df_base: pd.DataFrame, base_minutes: int = 5) -> None:
        self.base_minutes = int(base_minutes)
        self.df_base = filter_regular_session(validate_ohlcv(df_base))
        self.daily = aggregate_intraday_to_daily(self.df_base, regular_session=False)
        self.daily_features = compute_volatility_features_from_intraday_daily(self.daily)
        self._bars: dict[int, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def bars(self, bar_minutes: int) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Barras y features para ``bar_minutes`` (cacheadas)."""
        if bar_minutes not in self._bars:
            bars = resample_session_bars(self.df_base, bar_minutes, self.base_minutes)
            feat = compute_bar_features(bars, bars_per_session(bar_minutes))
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

        # --- Warm-up: se descartan las barras iniciales con NaN ---
        Xdf = feat[features]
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
