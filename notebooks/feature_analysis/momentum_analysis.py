# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: tesis
#     language: python
#     name: python3
# ---

# %%
# # Análisis de Momentum
#
# Este cuaderno aplica las funciones generales de ``feature_analysis/functions.py``
# para cuantificar la predictibilidad del momentum sobre el ETF ``SPY``.

# %%
from pathlib import Path
import sys
from typing import Any

# Permite ejecutar el archivo desde ``notebooks/`` o desde ``notebooks/feature_analysis/``.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]  # raíz del repositorio (``thesis/``)
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thesis import palette as pal

from thesis.config import DATA_DIR, END, SEED, START, TICKER, TRADING_DAYS
from thesis.market_data import load_multiple_prices, load_single_price
from thesis.plotting import (
    plot_correlation_matrix,
    plot_cross_sectional_curves,
    plot_feature_boxplots,
    plot_scatter_grid,
)
from thesis.correlation import (
    bootstrap_momentum_forward_correlation,
    compute_correlation_matrix,
    compute_cross_sectional_correlation,
    fixed_cell_correlation,
)
from thesis.timeseries import log_returns, simple_returns

#: Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
STYLE = _ROOT / "styles" / "thesis.mplstyle"
from thesis.plotting import instalar_year_axis

#: Figuras de este cuaderno: ``figures/momentum_analysis/`` en la raíz del repositorio.
FIG_DIR = _ROOT / "figures" / "momentum_analysis"

# Efectos globales solo al ejecutar el cuaderno, no al importarlo.
if __name__ == "__main__":
    plt.style.use(STYLE)
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas
    FIG_DIR.mkdir(parents=True, exist_ok=True)


# %%
# ## Carga de datos y retornos
if __name__ == "__main__":
    price = load_single_price(TICKER, START, END, DATA_DIR)
    log_ret = log_returns(price)
    simple_ret = simple_returns(price)

    print(f"Ticker          : {TICKER}")
    print(f"Rango           : {price.index[0]:%Y-%m-%d} a {price.index[-1]:%Y-%m-%d}")
    print(f"Observaciones   : {len(price):,} precios  |  {len(log_ret):,} retornos")
    print(f"Precio inicial  : {price.iloc[0]:,.2f} USD")
    print(f"Precio final    : {price.iloc[-1]:,.2f} USD")
    print(f"Múltiplo total  : x{price.iloc[-1] / price.iloc[0]:,.1f}")

# %%
# ## Construcción de la característica momentum
if __name__ == "__main__":
    momentum_lags = [TRADING_DAYS //4  , TRADING_DAYS //2 , 2 * TRADING_DAYS]
    ret_to_predict_lags = [TRADING_DAYS //4  , TRADING_DAYS //2 , 2 * TRADING_DAYS]


def momentum_feature(price: pd.Series, lag: int) -> pd.Series:
    """Cumulative log-return over the past ``lag`` sessions (excluding today)."""
    return np.log(price.shift(1)) - np.log(price.shift(lag + 1))


def forward_return(price: pd.Series, lag: int) -> pd.Series:
    """Cumulative log-return over the next ``lag`` sessions (excluding today)."""
    return np.log(price.shift(-lag)) - np.log(price.shift(-1))


if __name__ == "__main__":
    momentum_by_lag = {m: momentum_feature(price, m) for m in momentum_lags}
    target_by_lag = {r: forward_return(price, r) for r in ret_to_predict_lags}

# %%
# ## Grilla de scatter momentum × retorno futuro
if __name__ == "__main__":
    scale = 0.7
    fig = plot_scatter_grid(
        momentum_by_lag, target_by_lag,
        feature_label=r"$M_t$, ", target_label=r"$F_t$, ",
        feature_format=lambda k: rf"$\tau_p=${k/252:.2f} años", target_format=lambda k: rf"$\tau_f=${k/252:.2f} años",
        alpha = 0.2
    )
    fig.savefig(FIG_DIR / "momentum_spy_scatter_grid.pdf")

# %%
# ## Boxplots de retorno futuro por intervalos y cuantiles de momentum
#
# Ambas variables se anualizan como en la tesis: $M_t(\tau_p)$ y
# $F_t(\tau_f)$ son retornos logarítmicos medios multiplicados por 252.
#: Celda fija con la que se informan los predictores: τ_p = τ_f = medio año
#: (la suma de ambas ventanas es un año).
H = TRADING_DAYS // 2
if __name__ == "__main__":
    mom_k = H
    ret_k = H

    avg_momentum = (momentum_feature(price, mom_k) / mom_k) * TRADING_DAYS
    future_return = (forward_return(price, ret_k) / ret_k) * TRADING_DAYS

    # Intervalos de igual ancho en $M_t$ (a) y densidad KDE de $M_t$ (b).
    plot_feature_boxplots(
        avg_momentum, future_return,
        n_quantiles=10,
        x_axis="bins",
        feature_name=r"$M_t$", target_name=r"$F_t$",
        feature_window=mom_k, target_window=ret_k,
        show_density=True, return_correlation=False,
    )
    _fig = plt.gcf()
    _fig.axes[0].text(-0.1, 1.0, "(a)", transform=_fig.axes[0].transAxes, va="top", ha="right")
    _fig.axes[1].text(-0.1, 1.0, "(b)", transform=_fig.axes[1].transAxes, va="top", ha="right")
    _fig.savefig(FIG_DIR / "momentum_spy_bins_boxplot_density.pdf")

    # Cuantiles de $M_t$ (misma cantidad de datos por grupo).
    pearson_corr = plot_feature_boxplots(
        avg_momentum, future_return,
        n_quantiles= 10,
        x_axis = "quantiles",
        feature_name=r"$M_t$", target_name="$F_t$",
        feature_window=mom_k, target_window=ret_k, show_cumulative = False
    )
    plt.gcf().savefig(FIG_DIR / "momentum_spy_quantile_boxplot.pdf")
    print(f"Pearson Correlation: {pearson_corr:.3f}")

# %%
# ## Matriz general de correlación (momentum = suma móvil)
if __name__ == "__main__":
    mom_corr_matrix, lookbacks, lookaheads = compute_correlation_matrix(
        log_ret, log_ret,
        max_lookback=2 * TRADING_DAYS, max_lookahead=2 * TRADING_DAYS,
        steps=500, overlap=False ,
        feature_op="sum", target_op="sum", correlation="spearman",
    )
    fig = plot_correlation_matrix(
        mom_corr_matrix, lookbacks, lookaheads,
        title="Momentum–Forward Pearson Correlation",
        cbar_label="Correlación de Pearson",
        mark_cell=(H, H),  # celda fija de medio año
    )
    fig.savefig(FIG_DIR / "momentum_spy_corr_matrix.pdf")

    # Celda fija τ_p = τ_f = 126 d con IC por bloques (la que se informa en el texto).
    cell = fixed_cell_correlation(
        log_ret, log_ret, H, H,
        feature_op="sum", correlation="pearson", seed=SEED,
    )
    print(f"Celda fija ({H} d, {H} d): {cell}")

# %%
# ## Correlación momentum–retorno futuro en $\tau$ simétrico con banda nula
#
# Para cada media ventana ``h`` (la ventana simétrica es ``τ = 2h``) se
# correlaciona el momentum pasado (``t-h..t-1``) con el retorno futuro
# (``t+1..t+h``).  Las dos ventanas son disjuntas y excluyen el día ``t``,
# así que no hay look-ahead.
#
# La banda del 95 % se obtiene con un bootstrap **i.i.d.** sobre los
# log-retornos: cada réplica remuestrea observaciones individuales con
# reemplazo, lo que **destruye la dependencia temporal** de la serie.  Por eso
# la banda es la distribución **nula** del estimador (centrada en ≈ 0) y no un
# intervalo de incertidumbre del estimador bajo dependencia real: en series
# heterocedásticas la banda subestima el ancho verdadero.  Es la misma
# motivación que las bandas i.i.d. de la ACF en
# ``notebooks/spy/SPY_caracterizacion.py``.

if __name__ == "__main__":
    half_windows = np.arange(5, 4*TRADING_DAYS + 1, 5)
    tau_years = 2 * half_windows / TRADING_DAYS
    #: "pearson" o "spearman"; overlap=False submuestrea con paso h.
    TAU_CORRELATION = "pearson"
    TAU_OVERLAP = True
    _corr_name = {"pearson": "Pearson", "spearman": "Spearman"}[TAU_CORRELATION]

    point, median, ci_low, ci_high = bootstrap_momentum_forward_correlation(
        log_ret, half_windows, n_bootstrap=100, seed=SEED, alpha=0.50,
        correlation=TAU_CORRELATION, overlap=TAU_OVERLAP,
    )

    fig, ax = plt.subplots(figsize=(W, 0.5 * W))
    ax.plot(tau_years, point, color=pal.BLUE, label="Observado")
    ax.plot(tau_years, median, color=pal.ROSE, ls="--", label="Mediana bootstrap")
    ax.fill_between(
        tau_years, ci_low, ci_high, color=pal.BLUE, alpha=0.3,
        label="IC 50 % (bootstrap i.i.d.)",
    )
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xlabel(r"$\tau$ (años)")
    ax.set_ylabel(f"Correlación de {_corr_name}")
    # ax.set_title(
    #     "Momentum–retorno futuro: correlación en $\\tau$ con banda nula i.i.d."
    # )
    ax.legend()
    plt.show()


# %%
# ## Configuración del experimento
#
# ``CONFIG`` reúne los parámetros que definen el análisis.  Los valores de
# la banda bootstrap son un espejo de los usados en la llamada anterior.

if __name__ == "__main__":
    CONFIG: dict[str, Any] = {
        "ticker": TICKER,
        "start_date": START,
        "end_date": END,
        "momentum_lags": list(momentum_lags),
        "ret_to_predict_lags": list(ret_to_predict_lags),
        "half_windows": half_windows.tolist(),
        "mom_k": mom_k,
        "ret_k": ret_k,
        "n_bootstrap": 5000,
        "bootstrap_alpha": 0.50,
        "tau_correlation": TAU_CORRELATION,
        "tau_overlap": TAU_OVERLAP,
        "seed": SEED,
    }

# %%
# ## Métricas del experimento
#
# ``metrics_df`` resume las magnitudes ya calculadas en las celdas
# anteriores (no se recalcula nada): la correlación de la ventana única, la
# matriz de correlación momentum–retorno futuro y la banda nula bootstrap en el $\tau$ más informativo (el de
# mayor correlación observada en valor absoluto).

if __name__ == "__main__":
    _mom_tau_idx = int(np.nanargmax(np.abs(point)))

    metrics_df = pd.DataFrame(
        [
            {
                "model": "Momentum",
                "pearson_corr": float(pearson_corr),
                "max_corr_matrix": float(np.nanmax(mom_corr_matrix)),
                "median_corr_matrix": float(np.nanmedian(mom_corr_matrix)),
                "bootstrap_point": float(point[_mom_tau_idx]),
                "bootstrap_median": float(median[_mom_tau_idx]),
                "bootstrap_ci_low": float(ci_low[_mom_tau_idx]),
                "bootstrap_ci_high": float(ci_high[_mom_tau_idx]),
                "bootstrap_tau_years": float(tau_years[_mom_tau_idx]),
            }
        ]
    )

    # %%

# %%
# ## Publicación de métricas en el ledger
#
# Celda final que envía las métricas disponibles al ledger estandarizado de la
# tesis.  No recalcula resultados; captura las variables del notebook.

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="feature_analysis/momentum",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="Momentum",
    )

# %%
