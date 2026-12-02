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
# # Persistencia del Sharpe ratio: pasado → futuro
#
# ¿El Sharpe ratio realizado en la ventana pasada anticipa el Sharpe
# realizado en la ventana futura?  Para cada fecha $t$:
#
# $$S^p_t(\tau_p) = \sqrt{252}\,
#   \frac{\operatorname{mean}(r_{t-\tau_p}, \ldots, r_{t-1})}
#        {\operatorname{std}(r_{t-\tau_p}, \ldots, r_{t-1})}$$
#
# $$S^f_t(\tau_f) = \sqrt{252}\,
#   \frac{\operatorname{mean}(r_{t+1}, \ldots, r_{t+\tau_f})}
#        {\operatorname{std}(r_{t+1}, \ldots, r_{t+\tau_f})}$$
#
# con $r_t = \log(P_t / P_{t-1})$.  El retorno del día $t$ no entra en
# ninguna de las dos ventanas, que son disjuntas (sin look-ahead).  A
# diferencia de ``momentum_volatility_analysis.py`` —donde el target
# divide el retorno futuro por la volatilidad *pasada*— aquí el target
# es el Sharpe futuro con su propia volatilidad futura.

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
from thesis.market_data import load_single_price
from thesis.plotting import (
    plot_correlation_matrix,
    plot_feature_boxplots,
    plot_scatter_grid,
)
from thesis.correlation import compute_correlation_matrix, fixed_cell_correlation
from thesis.features import (
    future_sharpe_ratio,
    make_scaled_return_op,
    past_sharpe_ratio,
)
from thesis.timeseries import log_returns

#: Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
STYLE = _ROOT / "styles" / "thesis.mplstyle"
from thesis.plotting import instalar_year_axis

#: Figuras de este cuaderno: ``figures/sharpe_analysis/`` en la raíz del repositorio.
FIG_DIR = _ROOT / "figures" / "sharpe_analysis"

# Efectos globales solo al ejecutar el cuaderno, no al importarlo.
if __name__ == "__main__":
    plt.style.use(STYLE)
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas
    FIG_DIR.mkdir(parents=True, exist_ok=True)

#: Evita divisiones por cero en ventanas con volatilidad nula.
SIGMA_FLOOR = 1e-12


# %%
# ## Carga de datos y retornos
if __name__ == "__main__":
    price = load_single_price(TICKER, START, END, DATA_DIR)
    log_ret = log_returns(price)

    print(f"Ticker          : {TICKER}")
    print(f"Rango           : {price.index[0]:%Y-%m-%d} a {price.index[-1]:%Y-%m-%d}")
    print(f"Observaciones   : {len(price):,} precios  |  {len(log_ret):,} retornos")

# %%
# ## Grilla de scatter Sharpe pasado × Sharpe futuro
if __name__ == "__main__":
    sharpe_lags = [TRADING_DAYS // 4, TRADING_DAYS // 2, 2 * TRADING_DAYS]

    feature_by_lag = {
        k: past_sharpe_ratio(log_ret, k, sigma_floor=SIGMA_FLOOR) for k in sharpe_lags
    }
    target_by_lag = {
        k: future_sharpe_ratio(log_ret, tau_p=k, tau_f=k, sigma_floor=SIGMA_FLOOR)
        for k in sharpe_lags
    }

    fig = plot_scatter_grid(
        feature_by_lag, target_by_lag,
        feature_label=r"$S^p_t$, ", target_label=r"$S^f_t$, ",
        feature_format=lambda k: rf"$\tau_p=${k / TRADING_DAYS:.2f} años",
        target_format=lambda k: rf"$\tau_f=${k / TRADING_DAYS:.2f} años",
        alpha=0.2,
    )
    fig.savefig(FIG_DIR / "sharpe_spy_scatter_grid.pdf")

# %%
# ## Boxplots del Sharpe futuro por intervalos y cuantiles del Sharpe pasado
#: Celda fija con la que se informan los predictores: τ_p = τ_f = medio año.
H = TRADING_DAYS // 2
if __name__ == "__main__":
    tau_p = H
    tau_f = H

    past_sr = past_sharpe_ratio(log_ret, tau_p, sigma_floor=SIGMA_FLOOR)
    future_sr = future_sharpe_ratio(log_ret, tau_p=tau_p, tau_f=tau_f, sigma_floor=SIGMA_FLOOR)

    # Intervalos de igual ancho en $S^p_t$ (a) y densidad de $S^p_t$ (b).
    plot_feature_boxplots(
        past_sr, future_sr,
        n_quantiles=10,
        x_axis="bins",
        feature_name=r"$S^p_t$", target_name=r"$S^f_t$",
        feature_window=tau_p, target_window=tau_f,
        show_density=True, return_correlation=False,
    )
    _fig = plt.gcf()
    _fig.axes[0].text(-0.1, 1.0, "(a)", transform=_fig.axes[0].transAxes, va="top", ha="right")
    _fig.axes[1].text(-0.1, 1.0, "(b)", transform=_fig.axes[1].transAxes, va="top", ha="right")
    _fig.savefig(FIG_DIR / "sharpe_spy_bins_boxplot_density.pdf")

    # Cuantiles de $S^p_t$ (misma cantidad de datos por grupo).
    pearson_corr = plot_feature_boxplots(
        past_sr, future_sr,
        n_quantiles=10,
        x_axis="quantiles",
        feature_name=r"$S^p_t$", target_name=r"$S^f_t$",
        feature_window=tau_p, target_window=tau_f,
    )
    plt.gcf().savefig(FIG_DIR / "sharpe_spy_quantile_boxplot.pdf")
    print(f"Pearson Correlation: {pearson_corr:.3f}")

# %%
# ## Matriz de correlación (τ_p × τ_f)
#
# La característica se pasa como ``log_ret.shift(1)`` reducida con
# ``make_scaled_return_op`` (``sum / std``).  Como
# ``sum / std = τ_p · mean / std`` y el factor es constante dentro de cada
# columna τ_p (igual que ``√252``), la correlación de Pearson coincide
# exactamente con la del Sharpe pasado $S^p_t$.  El target es
# ``future_sharpe_ratio`` (ignora τ_p).

if __name__ == "__main__":
    scaled_return_op = make_scaled_return_op(sigma_floor=SIGMA_FLOOR)

    sharpe_corr_matrix, lookbacks, lookaheads = compute_correlation_matrix(
        log_ret.shift(1), log_ret,
        max_lookback=2 * TRADING_DAYS, max_lookahead=2 * TRADING_DAYS,
        steps=50, overlap=False, min_valid=50,
        feature_op=scaled_return_op,
        target_transform=future_sharpe_ratio,
        correlation="pearson",
    )
    fig = plot_correlation_matrix(
        sharpe_corr_matrix, lookbacks, lookaheads,
        title="Past Sharpe → Future Sharpe Pearson Correlation",
        cbar_label="Correlación de Pearson",
        mark_cell=(H, H),  # celda fija de medio año
    )
    fig.savefig(FIG_DIR / "sharpe_spy_corr_matrix.pdf")

    # Celda fija τ_p = τ_f = 126 d con IC por bloques (la que se informa en el texto).
    cell = fixed_cell_correlation(
        log_ret.shift(1), log_ret, H, H,
        feature_op=scaled_return_op,
        target_transform=future_sharpe_ratio,
        correlation="pearson", seed=SEED,
    )
    print(f"Celda fija ({H} d, {H} d): {cell}")

# %%
# ## Configuración del experimento

if __name__ == "__main__":
    CONFIG: dict[str, Any] = {
        "ticker": TICKER,
        "start_date": START,
        "end_date": END,
        "sigma_floor": SIGMA_FLOOR,
        "sharpe_lags": list(sharpe_lags),
        "tau_p": tau_p,
        "tau_f": tau_f,
        "matrix_correlation": "pearson",
        "seed": SEED,
    }

# %%
# ## Métricas del experimento
#
# ``metrics_df`` resume las magnitudes ya calculadas (no se recalcula nada).

if __name__ == "__main__":
    metrics_df = pd.DataFrame(
        [
            {
                "model": "Sharpe",
                "pearson_corr": float(pearson_corr),
                "max_corr_matrix": float(np.nanmax(sharpe_corr_matrix)),
                "median_corr_matrix": float(np.nanmedian(sharpe_corr_matrix)),
                "cell_rho": float(cell["rho"]),
                "cell_ci_low": float(cell["ci_low"]),
                "cell_ci_high": float(cell["ci_high"]),
            }
        ]
    )

# %%
# ## Publicación de métricas en el ledger

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="feature_analysis/sharpe",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="Sharpe",
    )

# %%
