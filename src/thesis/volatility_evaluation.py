"""Evaluación y backtest de pronósticos de volatilidad.

Incluye métricas de error estándar, test de Diebold-Mariano, backtest de
vol-timing y análisis de adaptabilidad post-shock.  Las figuras se dibujan
en el cuaderno ``notebooks/volatility/Volatilidad_LSTM.py`` para que puedan
personalizarse sin tocar este módulo.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label: str = "Modelo",
) -> dict[str, Any]:
    """Evaluación comprensiva de pronósticos de volatilidad.

    Todas las métricas operan en espacio de sigma (volatilidad anualizada).

    Parameters
    ----------
    y_true : np.ndarray
        Volatilidad real.
    y_pred : np.ndarray
        Volatilidad predicha.
    label : str
        Etiqueta del modelo para el reporte.

    Returns
    -------
    dict
        Diccionario con R², RMSE, MAE, Spearman, precisión direccional,
        QLIKE, coeficientes Mincer-Zarnowitz y estadístico F conjunto.
    """
    mask = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isinf(y_true) | np.isinf(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    sp_r, sp_p = stats.spearmanr(y_pred, y_true)

    dir_acc = np.mean((y_pred > np.median(y_pred)) == (y_true > np.median(y_true)))
    dir_test = stats.binomtest(round(dir_acc * len(y_true)), len(y_true), 0.5)
    dir_p = float(getattr(dir_test, "pvalue", dir_test))

    eps = 1e-8
    ratio = y_true**2 / (y_pred**2 + eps)
    qlike = float(np.mean(ratio - np.log(ratio) - 1.0))

    X_mz = sm.add_constant(y_pred)
    mz_res = sm.OLS(y_true, X_mz).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    R = np.eye(2)
    r_v = np.array([0.0, 1.0])
    mz_f = mz_res.f_test((R, r_v))

    metrics = {
        "model": label,
        "R2": float(r2),
        "RMSE": float(rmse),
        "MAE": float(mae),
        "Spearman_r": float(sp_r),
        "Spearman_p": float(sp_p),
        "Dir_Acc": float(dir_acc),
        "Dir_p": dir_p,
        "QLIKE": qlike,
        "MZ_alpha": float(mz_res.params[0]),
        "MZ_beta": float(mz_res.params[1]),
        "MZ_F_pval": float(mz_f.pvalue),
        "N": len(y_true),
    }

    sep = "-" * 46
    print(f"\n{sep}")
    print(f"  {label}")
    print(f"{sep}")
    print(f"  R²:            {r2:+.4f}   (referencia: > 0.08)")
    print(f"  RMSE:          {rmse * 100:.4f}%  (unidades de vol anualizada)")
    print(f"  MAE:           {mae * 100:.4f}%")
    print(f"  Spearman r:    {sp_r:.4f}   (p = {sp_p:.4f})")
    print(f"  Dir. Accuracy: {dir_acc:.4f}   (p = {dir_p:.4f})")
    print(f"  QLIKE:         {qlike:.6f}")
    print(f"  MZ alpha:      {mz_res.params[0]:.4f}   (H₀: = 0)")
    print(f"  MZ beta:       {mz_res.params[1]:.4f}   (H₀: = 1)")
    print(f"  MZ F p-valor:  {float(mz_f.pvalue):.4f}   (H₀: insesgado)")
    return metrics


def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 5,
    labels: tuple[str, str] = ("LSTM", "HAR-RV"),
) -> dict[str, float]:
    """Test de Diebold-Mariano (1995) para igualdad de precisión predictiva.

    ``H₀``: los modelos 1 y 2 tienen el mismo MSE esperado.

    Parameters
    ----------
    e1 : np.ndarray
        Residuos del modelo 1 (LSTM).
    e2 : np.ndarray
        Residuos del modelo 2 (HAR-RV).
    h : int
        Horizonte de predicción, determina los rezagos HAC.  Con pronósticos
        no solapados los errores no tienen la estructura MA(h-1): usar 1.
    labels : tuple[str, str]
        Nombres de los modelos 1 y 2 para el reporte impreso.

    Returns
    -------
    dict
        ``{DM_stat, DM_pvalue}``.
    """
    d = e1**2 - e2**2
    d_bar = np.mean(d)
    T = len(d)

    gamma0 = np.var(d, ddof=0)
    hac_var = gamma0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1]
        hac_var += 2.0 * (1.0 - k / h) * gamma_k

    se = np.sqrt(max(hac_var, 1e-12) / T)
    dm_stat = d_bar / se
    dm_pval = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))

    name1, name2 = labels
    direction = f"{name1} más preciso" if dm_stat < 0 else f"{name2} más preciso"
    sig = "SIGNIFICATIVO" if dm_pval < 0.05 else "no significativo"

    print(
        f"\n[TEST DM] {name1} vs {name2}: stat = {dm_stat:.4f}, "
        f"p = {dm_pval:.4f}  [{sig}]"
    )
    print(f"  ({direction} bajo criterio MSE)")

    return {"DM_stat": float(dm_stat), "DM_pvalue": float(dm_pval)}


def sharpe_ratio(
    r: np.ndarray, periods_per_year: float = 252.0, rf_annual: float = 0.0
) -> float:
    """Sharpe anualizado sobre retornos simples en exceso de ``rf_annual``.

    Parameters
    ----------
    r : np.ndarray
        Retornos simples de la estrategia.
    periods_per_year : float
        Número de periodos por año usados para anualizar (252 para datos
        diarios; 6552 para barras de 15 minutos).
    rf_annual : float
        Tasa libre de riesgo anual (0.03 = 3 %).  Se convierte a tasa por
        periodo, ``(1 + rf)^(1/periods_per_year) - 1``, y se resta de cada
        retorno antes de promediar.  Por defecto 0 (sin tasa libre).

    Returns
    -------
    float
        Sharpe anualizado.
    """
    r = np.asarray(r, dtype=float)
    if r.size == 0:
        return float("nan")
    r = r - ((1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0)
    return float(
        np.sqrt(periods_per_year) * np.mean(r) / (np.std(r) + 1e-10)
    )


def max_drawdown(r: np.ndarray) -> float:
    """Máximo drawdown sobre retornos simples.

    La riqueza se construye como ``cumprod(1 + r)`` **anteponiendo el capital
    inicial (1.0)**, de modo que una caída desde el primer día también cuenta
    como drawdown.  El valor devuelto es negativo (o cero).
    """
    r = np.asarray(r, dtype=float)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + r)))
    peak = np.maximum.accumulate(equity)
    return float(np.min((equity - peak) / (peak + 1e-10)))


def calmar_ratio(r: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Ratio de Calmar sobre retornos simples: ``CAGR / |MDD|``.

    El CAGR anualizado se calcula como ``prod(1 + r) ** (periods_per_year / n) - 1``.

    Parameters
    ----------
    r : np.ndarray
        Retornos simples de la estrategia.
    periods_per_year : float
        Número de periodos por año usados para anualizar (252 para datos
        diarios; 6552 para barras de 15 minutos).

    Returns
    -------
    float
        Ratio de Calmar.
    """
    r = np.asarray(r, dtype=float)
    n = r.size
    if n == 0:
        return float("nan")
    mdd = abs(max_drawdown(r))
    total = float(np.prod(1.0 + r))
    if total <= 0.0:
        return float("nan")
    cagr = total ** (periods_per_year / n) - 1.0
    if mdd <= 0.0:
        if cagr > 0.0:
            return float("inf")
        return 0.0 if cagr == 0.0 else float("-inf")
    return float(cagr / mdd)


def summarize_returns(
    r: np.ndarray, periods_per_year: float = 252.0, rf_annual: float = 0.0
) -> dict[str, float]:
    """Resumen de una serie de retornos simples.

    Parameters
    ----------
    r : np.ndarray
        Retornos **simples** (no logarítmicos) de la estrategia.
    periods_per_year : float
        Número de periodos por año usados para anualizar (252 para datos
        diarios; 6552 para barras de 15 minutos).
    rf_annual : float
        Tasa libre de riesgo anual para el Sharpe (ver :func:`sharpe_ratio`).

    Returns
    -------
    dict
        ``total_return`` (``prod(1 + r) - 1``), ``sharpe``, ``maxdd`` y
        ``calmar``.
    """
    r = np.asarray(r, dtype=float)
    total_return = float(np.prod(1.0 + r)) - 1.0
    return {
        "total_return": total_return,
        "sharpe": sharpe_ratio(r, periods_per_year, rf_annual),
        "maxdd": max_drawdown(r),
        "calmar": calmar_ratio(r, periods_per_year),
    }


def run_vol_timing_backtest(
    ret: np.ndarray,
    pred_vol: np.ndarray,
    sigma_bar: float | np.ndarray,
    cost_bps: float = 5.0,
    periods_per_year: float = 252.0,
    bars_per_day: int = 1,
    mom_window: int = 252,
    ret_warmup: np.ndarray | None = None,
    rf_annual: float = 0.0,
    rebalance_every: int = 1,
    momentum: bool = True,
    credit_cash: bool = False,
) -> dict[str, Any]:
    """Estrategia de vol-timing sobre una señal de momentum.

    Con ``momentum=False`` no hay señal direccional: la señal es ``+1``
    siempre (siempre comprado) y la posición queda
    ``clip(1 / (σ̂/σ̄), 0, 1)``.  Entonces ``ret_base`` coincide con
    ``ret_bh`` y ``mom_window``/``ret_warmup`` se ignoran.

    La señal base es el signo del retorno medio de las últimas
    ``mom_window`` sesiones (``mom_window * bars_per_day`` barras en datos
    intradía), es decir, el signo de :math:`M_t(252)` por defecto.  Si se
    pasa ``ret_warmup`` (retornos inmediatamente anteriores a ``ret[0]``),
    la ventana es completa desde la primera barra.  Sin ``ret_warmup`` la
    ventana se limita a ``min(mom_window * bars_per_day, n // 4)`` y arranca
    con un mínimo de 5 observaciones.
    El ``shift(1)`` hace que la posición de ``t`` use únicamente retornos
    hasta ``t-1`` (sin look-ahead).  La posición se escala por la
    volatilidad predicha inversa:

        ``pos_vol(t) = clip(signo(t) / (σ̂(t) / σ̄), -1, 1)``

    Parameters
    ----------
    ret : np.ndarray
        Retornos **logarítmicos** alineados con ``pred_vol``.  La señal de
        momentum se calcula sobre ellos; la aritmética de la cartera usa
        retornos simples (``expm1``).
    pred_vol : np.ndarray
        Volatilidad predicha.
    sigma_bar : float | np.ndarray
        Volatilidad de referencia en espacio sigma.  Un escalar es una
        referencia fija (p. ej. la mediana del train).  Un arreglo con un
        valor por periodo de ``ret`` es una referencia móvil que el llamador
        debe haber calculado con información hasta ``t-1`` (p. ej. mediana
        rodante con ``shift(1)``); con ``rebalance_every > 1`` se toma el
        valor del inicio de cada bloque.
    cost_bps : float
        Costo de transacción unilateral en puntos base.
    periods_per_year : float
        Número de periodos por año para anualizar Sharpe y CAGR (252 para
        datos diarios; 6552 para barras de 15 minutos).
    bars_per_day : int
        Barras por sesión.  Escala la ventana de momentum a ``mom_window``
        sesiones equivalentes.
    mom_window : int
        Ventana del momentum en sesiones (252 = un año).
    ret_warmup : np.ndarray | None
        Retornos logarítmicos previos al período operado, usados sólo para
        completar la ventana de momentum (no se operan).
    rf_annual : float
        Tasa libre de riesgo anual para los Sharpe (ver :func:`sharpe_ratio`).
    rebalance_every : int
        Periodos entre rebalanceos.  Con ``1`` (por defecto) ``pred_vol``
        trae un valor por periodo.  Con ``H > 1`` hay un pronóstico por
        bloque de ``H`` periodos (pronósticos no solapados):
        ``len(pred_vol) == ceil(len(ret) / H)``; el signo del momentum y
        la escala se fijan al inicio de cada bloque (con información hasta
        el periodo anterior) y se mantienen durante el bloque.
    momentum : bool
        Si es ``True`` (por defecto) la señal es el signo del momentum.  Si
        es ``False`` la señal es ``+1`` (siempre comprado).
    credit_cash : bool
        Si es ``True`` la fracción del capital no invertida, ``1 - pos``,
        rinde ``rf_annual`` (``(1 + rf)^(1/periods_per_year) - 1`` por
        periodo); con ``pos < 0`` es el costo del préstamo.  Por defecto
        ``False`` (el efectivo no rinde, comportamiento histórico).

    Returns
    -------
    dict
        Series de retornos **simples** netos de costos y métricas de
        Vol-Timed, baseline y buy & hold.
    """
    H = int(rebalance_every)
    if H < 1:
        raise ValueError(f"rebalance_every debe ser >= 1, no {rebalance_every!r}")
    pred_vol = np.asarray(pred_vol, dtype=float)
    if H == 1:
        n = len(pred_vol)
        ret_arr = np.asarray(ret, dtype=float)[:n]
    else:
        ret_arr = np.asarray(ret, dtype=float)
        n = len(ret_arr)
        if len(pred_vol) != -(-n // H):
            raise ValueError(
                f"Con rebalance_every={H} se esperan {-(-n // H)} pronósticos "
                f"para {n} retornos, no {len(pred_vol)}."
            )
        pred_vol = np.repeat(pred_vol, H)[:n]

    # Señal de momentum: media móvil de los retornos con desplazamiento de una
    # barra, de modo que la posición de ``t`` use sólo información de ``t-1``
    # o anterior.  Los ``NaN`` del warm-up se tratan explícitamente (flat).
    if momentum:
        mom_win = mom_window * bars_per_day
        if ret_warmup is None:
            mom_win = min(mom_win, max(1, n // 4))
            warm = np.empty(0, dtype=float)
        else:
            warm = np.asarray(ret_warmup, dtype=float)[-mom_win:]
        mom = (
            pd.Series(np.r_[warm, ret_arr])
            .rolling(mom_win, min_periods=min(5, mom_win))
            .mean()
            .shift(1)
            .iloc[len(warm) :]
        )
        sig = np.sign(mom.fillna(0.0).to_numpy())
        if H > 1:
            # La señal se decide al inicio de cada bloque y se mantiene.
            sig = np.repeat(sig[::H], H)[:n]
    else:
        sig = np.ones(n, dtype=float)

    sb = np.asarray(sigma_bar, dtype=float)
    if sb.ndim == 0:
        sb_t: np.ndarray | float = float(sb)
    else:
        if len(sb) < n:
            raise ValueError(
                f"sigma_bar tiene {len(sb)} valores; se esperan al menos {n}."
            )
        sb_t = sb[:n] if H == 1 else np.repeat(sb[:n][::H], H)[:n]
    vol_scale = pred_vol / sb_t

    pos_vol = np.clip(sig / (vol_scale + 1e-8), -1.0, 1.0)
    pos_base = np.clip(sig, -1.0, 1.0)
    pos_bh = np.ones_like(ret_arr, dtype=float)

    cost = cost_bps * 1e-4
    tc_vol = cost * np.abs(np.diff(np.r_[0.0, pos_vol]))
    tc_base = cost * np.abs(np.diff(np.r_[0.0, pos_base]))
    tc_bh = np.zeros_like(ret_arr, dtype=float)

    # Retornos simples: la aritmética de la cartera y los costos viven en el
    # mismo espacio (no se mezclan retornos logarítmicos con costos).
    r_simple = np.expm1(ret_arr)
    if credit_cash:
        rf_p = (1.0 + rf_annual) ** (1.0 / periods_per_year) - 1.0
    else:
        rf_p = 0.0
    ret_vol = pos_vol * r_simple + (1.0 - pos_vol) * rf_p - tc_vol
    ret_base = pos_base * r_simple + (1.0 - pos_base) * rf_p - tc_base
    ret_bh = pos_bh * r_simple - tc_bh

    vol_stats = summarize_returns(ret_vol, periods_per_year, rf_annual)
    base_stats = summarize_returns(ret_base, periods_per_year, rf_annual)
    bh_stats = summarize_returns(ret_bh, periods_per_year, rf_annual)

    return {
        "ret_vol": ret_vol,
        "ret_base": ret_base,
        "ret_bh": ret_bh,
        "total_vol": vol_stats["total_return"],
        "total_base": base_stats["total_return"],
        "total_bh": bh_stats["total_return"],
        "sharpe_vol": vol_stats["sharpe"],
        "sharpe_base": base_stats["sharpe"],
        "sharpe_bh": bh_stats["sharpe"],
        "maxdd_vol": vol_stats["maxdd"],
        "maxdd_base": base_stats["maxdd"],
        "maxdd_bh": bh_stats["maxdd"],
        "calmar_vol": vol_stats["calmar"],
        "calmar_base": base_stats["calmar"],
        "calmar_bh": bh_stats["calmar"],
        "exposure_vol": float(np.mean(np.abs(pos_vol))),
        "exposure_base": float(np.mean(np.abs(pos_base))),
        "sharpe_improvement": vol_stats["sharpe"] - base_stats["sharpe"],
        "sharpe_vs_bh": vol_stats["sharpe"] - bh_stats["sharpe"],
    }


def decay_func(x: np.ndarray, A: float, lam: float, C: float) -> np.ndarray:
    """Exponencial decreciente ``A exp(-lam x) + C``."""
    return A * np.exp(-lam * x) + C


def fit_decay(x: np.ndarray, y: np.ndarray) -> np.ndarray | None:
    """Ajusta ``A exp(-lam x) + C``; devuelve ``(A, lam, C)`` o ``None``."""
    try:
        popt, _ = curve_fit(
            decay_func,
            x,
            y,
            p0=[y.max() - y.min(), 0.1, y.min()],
            bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]),
            maxfev=5000,
        )
    except (RuntimeError, ValueError):
        return None
    return popt


def calculate_adaptability(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    horizon: int = 15,
    threshold: float = 2.0,
    start: int = 1,
) -> tuple[np.ndarray, float]:
    """Curva de decaimiento del Event-MAE tras shocks de volatilidad.

    Identifica shocks como valores por encima de ``threshold`` desviaciones
    estándar de una media móvil de 63 días, promedia el error absoluto
    post-shock y ajusta una exponencial para obtener la vida media.

    Parameters
    ----------
    y_true : np.ndarray
        Volatilidad real.
    y_pred : np.ndarray
        Volatilidad predicha.
    horizon : int
        Días post-shock a analizar.
    threshold : float
        Umbral de desviaciones estándar para definir un shock.
    start : int
        Primer día post-shock de la curva (0 = día del shock).  La curva
        cubre los días ``start, ..., horizon``.

    Returns
    -------
    tuple[np.ndarray, float]
        ``(mean_mae, half_life)``.  Si no hay shocks, ``mean_mae`` es un
        vector de ceros y ``half_life`` es ``NaN``.
    """
    error = np.abs(y_true - y_pred)
    y_s = pd.Series(y_true)

    roll_mean = y_s.rolling(63, min_periods=21).mean()
    roll_std = y_s.rolling(63, min_periods=21).std()

    is_shock = (y_s > (roll_mean + threshold * roll_std)).fillna(False).astype(bool)
    prev_shock = is_shock.shift(1).fillna(False).astype(bool)
    starts = is_shock & np.logical_not(prev_shock)
    shock_indices = np.where(starts)[0]

    matrices = []
    for idx in shock_indices:
        if idx + horizon < len(y_true):
            matrices.append(error[idx + start : idx + horizon + 1])

    if not matrices:
        return np.zeros(horizon - start + 1), np.nan

    mean_mae = np.mean(matrices, axis=0)

    x_data = np.arange(start, horizon + 1)
    popt = fit_decay(x_data, mean_mae)
    half_life = np.nan
    if popt is not None and popt[1] > 1e-6:
        half_life = np.log(2) / popt[1]

    return mean_mae, float(half_life)
