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
# # Momentum Rescalado por Volatilidad
#
# Análisis de una característica tipo Sharpe Ratio: retorno acumulado
# pasado dividido por la volatilidad pasada.  El target es el retorno
# futuro escalado por la *misma* volatilidad pasada para mantener la
# comparabilidad y evitar lookahead bias.
#
# .. math::
#
#     f_t(\tau_p) = \frac{\sum_{k=1}^{\tau_p} r_{t-k}}
#                        {\operatorname{std}(r_{t-\tau_p}, \ldots, r_{t-1})}
#
# .. math::
#
#     y_t(\tau_p, \tau_f) = \frac{\sum_{k=1}^{\tau_f} r_{t+k}}
#                                {\operatorname{std}(r_{t-\tau_p+1}, \ldots, r_{t-1})}
#
# donde :math:`r_t = \log(P_t / P_{t-1})`.  Tanto el numerador del
# feature como el denominador de ambas fórmulas usan únicamente
# información disponible en :math:`t-1`.

# %%
from pathlib import Path
import sys
from typing import Any

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]  # raíz del repositorio (``thesis/``)
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from thesis.config import DATA_DIR, END, SEED, START, TICKER, TRADING_DAYS
from thesis.market_data import load_multiple_prices, load_single_price
from thesis.plotting import (
    plot_correlation_matrix,
    plot_cross_sectional_curves,
    plot_feature_boxplots,
    plot_scatter_grid,
)
from thesis.correlation import (
    compute_correlation_matrix,
    compute_cross_sectional_correlation,
    fixed_cell_correlation,
)
from thesis.features import (
    future_return_over_past_volatility,
    make_scaled_return_op,
    volatility_scaled_return,
)
from thesis.timeseries import log_returns

#: Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
STYLE = _ROOT / "styles" / "thesis.mplstyle"
from thesis.plotting import instalar_year_axis

#: Figuras de este cuaderno: ``figures/momentum_volatility_analysis/`` en la raíz del repositorio.
FIG_DIR = _ROOT / "figures" / "momentum_volatility_analysis"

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

    print(f"Ticker          : {TICKER}")
    print(f"Rango           : {price.index[0]:%Y-%m-%d} a {price.index[-1]:%Y-%m-%d}")
    print(f"Observaciones   : {len(price):,} precios  |  {len(log_ret):,} retornos")
    print(f"Precio inicial  : {price.iloc[0]:,.2f} USD")
    print(f"Precio final    : {price.iloc[-1]:,.2f} USD")
    print(f"Múltiplo total  : x{price.iloc[-1] / price.iloc[0]:,.1f}")

# %%
# ## Definición de la característica y el target
#
# ``SIGMA_FLOOR`` evita divisiones por cero en ventanas con volatilidad
# nula (mercados planos).

SIGMA_FLOOR = 1e-12

if __name__ == "__main__":
    scaled_return_op = make_scaled_return_op(sigma_floor=SIGMA_FLOOR)


def sharpe_feature(returns: pd.Series, lag: int) -> pd.Series:
    """Momentum escalado por volatilidad pasada."""
    return volatility_scaled_return(returns, lag, sigma_floor=SIGMA_FLOOR)


def sharpe_target(returns: pd.Series, tau_p: int, tau_f: int) -> pd.Series:
    """Retorno futuro escalado por la volatilidad pasada ``tau_p``."""
    return future_return_over_past_volatility(
        returns, tau_p=tau_p, tau_f=tau_f, sigma_floor=SIGMA_FLOOR,
    )


# %%
# ## Grilla de scatter feature × target
if __name__ == "__main__":
    feature_lags = [TRADING_DAYS // 4, TRADING_DAYS // 2, 2 * TRADING_DAYS]
    ret_lags = [TRADING_DAYS // 4, TRADING_DAYS // 2, 2 * TRADING_DAYS]

    feature_by_lag = {l: sharpe_feature(log_ret, l) for l in feature_lags}
    target_by_lag = {
        l: sharpe_target(log_ret, tau_p=l, tau_f=l)
        for l in ret_lags
    }

    fig = plot_scatter_grid(
        feature_by_lag, target_by_lag,
        feature_label=r"$m_t$, ", target_label=r"$f_t$, ",
        feature_format=lambda k: rf"$\tau_p=${k / TRADING_DAYS:.2f} años",
        target_format=lambda k: rf"$\tau_f=${k / TRADING_DAYS:.2f} años",
    )
    fig.savefig(FIG_DIR / "momentum_volatility_spy_scatter_grid.pdf")

# %%
# ## Análisis por cuantiles (ventana única)
#: Celda fija con la que se informan los predictores: τ_p = τ_f = medio año
#: (la suma de ambas ventanas es un año).
H = TRADING_DAYS // 2
if __name__ == "__main__":
    tau_p = H
    tau_f = H

    feat_series = sharpe_feature(log_ret, tau_p)
    tgt_series = sharpe_target(log_ret, tau_p=tau_p, tau_f=tau_f)

    pearson_corr = plot_feature_boxplots(
        feat_series, tgt_series,
        n_quantiles=10,
        x_axis = "bins",
        feature_name="momentum / vol", target_name="future return / vol",
        feature_window=tau_p, target_window=tau_f,
    )
    plt.gcf().savefig(FIG_DIR / "momentum_volatility_spy_quantile_boxplot.pdf")
    print(f"Pearson Correlation: {pearson_corr:.3f}")

# %%
# ## Matriz de correlación (τ_p × τ_f)
#
# La serie de características es ``log_ret.shift(1)`` para que el
# callable ``scaled_return_op`` vea únicamente retornos pasados.  El
# target se construye con ``future_return_over_past_volatility`` usando
# ``log_ret`` sin desplazar; dentro de la función el denominador se
# computa con ``returns.shift(1)``.

if __name__ == "__main__":
    sharpe_corr_matrix, lookbacks, lookaheads = compute_correlation_matrix(
        log_ret.shift(1), log_ret,
        max_lookback=2 * TRADING_DAYS, max_lookahead=2 * TRADING_DAYS,
        steps=100, overlap=True, min_valid=50,
        feature_op=scaled_return_op,
        target_transform=future_return_over_past_volatility,
        target_window_type="fixed",
        correlation="pearson",
    )
    fig = plot_correlation_matrix(
        sharpe_corr_matrix, lookbacks, lookaheads,
        title="Momentum/Volatility → Future Return/Volatility Correlation",
        xlabel=r"$\tau_p$",
        ylabel=r"$\tau_f$",
        cbar_label="Correlación de Pearson",
        mark_cell=(H, H),  # celda fija de medio año
    )
    fig.savefig(FIG_DIR / "momentum_volatility_spy_corr_matrix.pdf")

    # Celda fija τ_p = τ_f = 126 d con IC por bloques (la que se informa en el texto).
    cell = fixed_cell_correlation(
        log_ret.shift(1), log_ret, H, H,
        feature_op=scaled_return_op,
        target_transform=future_return_over_past_volatility,
        target_window_type="fixed",
        correlation="pearson", seed=SEED,
    )
    print(f"Celda fija ({H} d, {H} d): {cell}")

# %%
# ## Configuración del experimento
#
# ``CONFIG`` reúne los parámetros que definen el análisis.

if __name__ == "__main__":
    CONFIG: dict[str, Any] = {
        "ticker": TICKER,
        "start_date": START,
        "end_date": END,
        "sigma_floor": SIGMA_FLOOR,
        "tau_p": tau_p,
        "tau_f": tau_f,
        "feature_lags": list(feature_lags),
        "ret_lags": list(ret_lags),
    }

# %%
# ## Métricas del experimento
#
# ``metrics_df`` resume las magnitudes ya calculadas en las celdas
# anteriores (no se recalcula nada): la correlación de la ventana única y el
# máximo de la matriz de correlación momentum/volatilidad–retorno futuro.

if __name__ == "__main__":
    metrics_df = pd.DataFrame(
        [
            {
                "model": "Momentum-Volatilidad",
                "pearson_corr": float(pearson_corr),
                "max_corr_matrix": float(np.nanmax(sharpe_corr_matrix)),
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
        experiment_id="feature_analysis/momentum_volatility",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="Momentum-Volatilidad",
    )

# %%
