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
# # Análisis de predictibilidad del PER sobre retornos futuros
#
# Este cuaderno cuantifica si el ratio PER (price/earnings) del S&P 500
# anticipa los retornos futuros del ETF ``SPY``.
#
# A diferencia de los otros análisis de este directorio (momentum,
# volatilidad, distancia a la media móvil), el PER **no** es una
# característica *windowed*: no hay eje $\tau_p$ de lookback.  Es un
# **nivel puntual** en $t$, disponible mensualmente y propagado al
# calendario de sesiones con *forward fill*.
#
# El objetivo es el retorno futuro acumulado
#
# .. math:: F_t(\tau_f) = \log P_{t+\tau_f} - \log P_{t+1}
#
# con horizontes $\tau_f > 21$ sesiones (> 1 mes).  El PER es un dato
# lento (cambia ~12 veces al año) mientras que el objetivo se mueve a
# 21 sesiones, así que la comparación requiere horizontes largos para
# que la señal tenga tiempo de materializarse.
#
# **Riesgos tratados** (ver ``docs/plans/per-forward-return-analysis.md``):
#
# 1. *Punto temporal del PER*: el CSV está fechado el día 1 de mes pero el
#    valor puede ser de cierre de mes (fechado "as-of").  Se comparan la
#    variante sin desplazar con una variante conservadora de un mes de
#    retraso.
# 2. *Empates de rango*: con *forward fill* el PER es constante ~21 días
#    seguidos; por eso sólo se usan $\tau_f > 21$ sesiones y se reportan
#    Pearson y Spearman (además de dos submuestreos de robustez).
# 3. *Outliers* (PER ≈ 124 en 2009, ≈ 46 en 2001): se reportan también
#    $\log(\mathrm{PER})$ y el *earnings yield* $1/\mathrm{PER}$.
# 4. *Ventanas solapadas*: los retornos futuros se solapan, por lo que no
#    se hace inferencia formal; se añade un submuestreo con paso $\tau_f$.

# %%
import sys
from pathlib import Path
from typing import Any

# Permite ejecutar el archivo desde ``notebooks/`` o desde ``notebooks/feature_analysis/``.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]  # raíz del repositorio (``thesis/``)
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis import palette as pal
from thesis.config import DATA_DIR, END, START, TICKER, TRADING_DAYS
from thesis.market_data import load_single_price
from thesis.plotting import plot_feature_boxplots
from thesis.timeseries import log_returns

#: Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
STYLE = _ROOT / "styles" / "thesis.mplstyle"
from thesis.plotting import instalar_year_axis

#: Figuras de este cuaderno: ``figures/per_analysis/`` en la raíz del repositorio.
FIG_DIR = _ROOT / "figures" / "per_analysis"

# Efectos globales solo al ejecutar el cuaderno, no al importarlo.
if __name__ == "__main__":
    plt.style.use(STYLE)
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas
    FIG_DIR.mkdir(parents=True, exist_ok=True)


# %%
# ## Carga de datos: precios de SPY y PER mensual del S&P 500
#
# El PER se lee de ``data/sp500_pe_mensual.csv`` (columnas ``fecha, pe``,
# mensual desde 1871) y se propaga al calendario de sesiones con
# ``reindex(..., method="ffill")``: cada día de trading adopta el último
# valor mensual conocido en ese momento.

if __name__ == "__main__":
    price = load_single_price(TICKER, START, END, DATA_DIR)
    log_ret = log_returns(price)
    log_price = np.log(price)

PE_CSV = DATA_DIR / "sp500_pe_mensual.csv"
if __name__ == "__main__":
    pe = (
        pd.read_csv(PE_CSV, parse_dates=["fecha"])
        .set_index("fecha")["pe"]
        .sort_index()
    )

    # Propagación al calendario diario de sesiones (sin look-ahead: el valor
    # de un mes sólo se usa a partir de su fecha en el CSV).
    pe_daily = pe.reindex(price.index, method="ffill")

    # Comprobaciones de integridad del índice y de la cobertura.
    assert pe_daily.index.equals(price.index), "pe_daily debe compartir índice con price"
    first_valid = pe_daily.first_valid_index()
    assert pe_daily.loc[first_valid:].notna().all(), "No debe haber NaN tras el primer PER válido"

    # Nº exacto de observaciones mensuales que aportan valor al calendario diario.
    _pos = pe.index.searchsorted(price.index, side="right") - 1
    n_monthly_used = int(np.unique(_pos[_pos >= 0]).size)
    n_valid_days = int(pe_daily.notna().sum())
    # Días cuyo valor procede de una observación mensual anterior (propagados).
    n_filled_days = n_valid_days - n_monthly_used

    print(f"Ticker                : {TICKER}")
    print(f"Rango de precios      : {price.index[0]:%Y-%m-%d} a {price.index[-1]:%Y-%m-%d}")
    print(f"Observaciones         : {len(price):,} precios | {len(log_ret):,} retornos")
    print(f"Rango del PER (mensual): {pe.index[0]:%Y-%m-%d} a {pe.index[-1]:%Y-%m-%d} ({len(pe):,} obs.)")
    print(f"PER min / max (muestra): {pe.loc[pe.index >= price.index[0]].min():.2f} / "
          f"{pe.loc[pe.index >= price.index[0]].max():.2f}")
    print(f"Primer PER en el calendario: {first_valid:%Y-%m-%d}")
    print(f"Días con PER          : {n_valid_days:,} ({100 * n_valid_days / len(price):.1f}% de las sesiones)")
    print(f"Días rellenados (ffill): {n_filled_days:,} "
          f"({100 * n_filled_days / n_valid_days:.1f}% de los días con PER)")
    print(f"Obs. mensuales usadas : {n_monthly_used:,}")

# %%
# ## Variantes de la característica
#
# * ``pe_daily``: nivel del PER propagado al calendario diario (supuesto
#   "as-of": el valor fechado el día 1 de mes es válido desde ese día).
# * ``pe_daily_shifted``: ``pe_daily.shift(1)``, un día de sesión de
#   retraso.  Como el PER sólo cambia el primer día de cada mes, el
#   efecto real es **retardar un día** la incorporación de cada valor
#   mensual; no es un retraso de un mes.
# * ``pe_daily_lag1m``: retraso real de **un mes** (se desplaza la serie
#   mensual una observación antes de propagarla).  Es la variante
#   conservadora frente al riesgo de fechado "as-of".
# * ``log_pe_daily`` y ``log_pe_daily_shifted``: logaritmo del nivel, para
#   comprimir los outliers (PER ≈ 124 en 2009).
# * ``earnings_yield = 1 / PER``: unidades 1/año, directamente comparables
#   con el retorno.

if __name__ == "__main__":
    pe_daily_shifted = pe_daily.shift(1)
    pe_daily_lag1m = pe.shift(1).reindex(price.index, method="ffill")

    log_pe_daily = np.log(pe_daily)
    log_pe_daily_shifted = np.log(pe_daily_shifted)
    earnings_yield = 1.0 / pe_daily

    assert pe_daily.notna().sum() == n_valid_days
    # El retraso de un mes no pierde días: el primer día de la muestra ya usa
    # el PER del mes anterior al del CSV.
    assert pe_daily_lag1m.notna().sum() == n_valid_days
    print(f"pe_daily_shifted  : {int(pe_daily_shifted.notna().sum()):,} valores "
          f"(1er día sin valor por el shift)")
    print(f"pe_daily_lag1m    : {int(pe_daily_lag1m.notna().sum()):,} valores "
          f"(PER del mes anterior)")

# %%
# ## Retorno futuro acumulado
#
# ``F_t(tau_f) = log P_{t+tau_f} - log P_{t+1}``: el mismo criterio que
# usa ``forward_return`` en ``momentum_analysis.py`` (el retorno empieza
# en ``t+1``, nunca en ``t``).
#
# Todos los horizontes son **mayores de 21 sesiones** (> 1 mes): con
# horizontes más cortos el objetivo apenas cubre un cambio del PER y
# queda dominado por el ruido (riesgo 2 del plan).

MIN_HORIZON_SESSIONS = 21
TAU_F = np.linspace(42, 4*252, 15).astype(int)  # sesiones: 2, 3, 6, 12, 24 y 36 meses
if __name__ == "__main__":
    assert all(tau > MIN_HORIZON_SESSIONS for tau in TAU_F), "τ_f debe superar 21 sesiones"


def forward_return(log_price_series: pd.Series, tau_f: int) -> pd.Series:
    """Retorno log acumulado entre ``t+1`` y ``t+tau_f`` (anclado en ``t``)."""
    return log_price_series.shift(-tau_f) - log_price_series.shift(-1)


if __name__ == "__main__":
    fwd_by_tau = {tau: forward_return(log_price, tau) for tau in TAU_F}

    print("Horizontes (sesiones → años):")
    for tau in TAU_F:
        print(f"  τ_f = {tau:>3d} sesiones = {tau / TRADING_DAYS:>4.1f} años")

# %%
# ## Correlación ρ(τ_f) entre el PER y el retorno futuro
#
# Para cada horizonte se correlaciona cada variante de la característica
# con ``F_t(τ_f)`` usando **sólo las posiciones válidas** (pares finitos).
#
# Se reportan tres esquemas por robustez:
#
# * **muestra diaria**: todos los días de trading con dato válido.
# * **paso τ_f**: submuestreo cada ``τ_f`` sesiones, de modo que los
#   bloques de retorno futuro no se solapen (riesgo 5).
# * **mensual**: una sola observación por mes (primer día de trading de
#   cada mes), que elimina los empates de rango massivos del *forward
#   fill* (riesgo 2).

if __name__ == "__main__":
    VARIANTS: dict[str, pd.Series] = {
        "PER (nivel)": pe_daily,
        "PER (nivel, shift 1d)": pe_daily_shifted,
        "log(PER)": log_pe_daily,
        "log(PER, shift 1d)": log_pe_daily_shifted,
        "1/PER (earnings yield)": earnings_yield,
        "PER (lag 1 mes)": pe_daily_lag1m,
    }

    # Primer día de trading de cada mes (para el submuestreo mensual).
    month_first_days = pe_daily.groupby(pe_daily.index.to_period("M")).head(1).index


def _corr_row(feature: pd.Series, target: pd.Series, tau_f: int, name: str) -> dict:
    """Correlaciones de Pearson/Spearman de ``feature`` contra ``target``."""
    pair = pd.concat(
        [feature.rename("f"), target.rename("y")], axis=1
    ).dropna()
    sub = pair.iloc[::tau_f]                      # submuestreo con paso τ_f
    mon = pair.loc[pair.index.intersection(month_first_days)]  # submuestreo mensual
    return {
        "variante": name,
        "tau_f": tau_f,
        "tau_f_años": tau_f / TRADING_DAYS,
        "n": len(pair),
        "pearson": pair["f"].corr(pair["y"], method="pearson"),
        "spearman": pair["f"].corr(pair["y"], method="spearman"),
        "n_sub": len(sub),
        "pearson_sub": sub["f"].corr(sub["y"], method="pearson"),
        "spearman_sub": sub["f"].corr(sub["y"], method="spearman"),
        "n_m": len(mon),
        "pearson_m": mon["f"].corr(mon["y"], method="pearson"),
        "spearman_m": mon["f"].corr(mon["y"], method="spearman"),
    }


if __name__ == "__main__":
    corr_rows = [
        _corr_row(feat, fwd_by_tau[tau], tau, name)
        for name, feat in VARIANTS.items()
        for tau in TAU_F
    ]
    corr_table = pd.DataFrame(corr_rows)

    print("Pearson (muestra diaria):")
    print(corr_table.pivot(index="tau_f", columns="variante", values="pearson").round(3).to_string())
    print()
    print("Spearman (muestra diaria):")
    print(corr_table.pivot(index="tau_f", columns="variante", values="spearman").round(3).to_string())

# %%
# ### Curva ρ(τ_f) para las cuatro variantes requeridas
#
# Las cuatro variantes obligatorias son la rejilla *nivel/shift* ×
# *raw/log*; las dos restantes son las comprobaciones de sensibilidad
# (outliers y fechado).  El shift mide la sensibilidad al fechado
# "as-of" y el log la sensibilidad a los outliers.

_LINESTYLES = ["-", "-", "-", "-", "--", ":"]
if __name__ == "__main__":
    STYLES = {
        name: {"color": color, "ls": ls}
        for name, color, ls in zip(VARIANTS, pal.categorical(len(VARIANTS)), _LINESTYLES)
    }

    fig, axes = plt.subplots(1, 2, figsize=(W, 0.85 * W), sharex=True, layout="constrained")
    for name, style in STYLES.items():
        sub = corr_table[corr_table["variante"] == name].sort_values("tau_f")
        for ax, method in zip(axes, ["pearson", "spearman"]):
            ax.plot(
                sub["tau_f_años"], sub[method],
                marker="o", markersize=3, label=name, **style,
            )

    for ax, ylabel in zip(axes, ["Correlación de Pearson", "Correlación de Spearman"]):
        ax.axhline(0, color=pal.GREY, lw=0.8, ls="--")
        ax.set_xlabel(r"$\tau_f$ (años)")
        ax.set_ylabel(ylabel)
        # Pocas marcas enteras (años): con las 14 etiquetas los números se pisan.
        ax.set_xticks([0.5, 1, 2, 3, 4])
        ax.set_xticklabels(["0.5", "1", "2", "3", "4"])
    axes[0].set_title(r"PER $\to$ retorno futuro: Pearson")
    axes[1].set_title(r"PER $\to$ retorno futuro: Spearman")
    # Leyenda común bajo los paneles: dentro de cada panel no cabe a 12 pt.
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.savefig(FIG_DIR / "per_spy_corr_curves.pdf")
    plt.show()

# %%
# ### Robustez: submuestreo con paso τ_f y muestreo mensual
#
# Sin inferencia formal (las ventanas se solapan); se comparan los tres
# esquemas de muestreo sobre la variante de referencia.

if __name__ == "__main__":
    main_variant = "log(PER, shift 1d)"
    robustez = corr_table[corr_table["variante"] == main_variant][
        ["tau_f", "n", "pearson", "n_sub", "pearson_sub", "n_m", "pearson_m",
         "spearman", "spearman_sub", "spearman_m"]
    ].set_index("tau_f")
    print(f"Robustez — {main_variant}")
    print(robustez.round(3).to_string())
    print(
        "\nNota: el submuestreo con paso τ_f deja pocas observaciones en "
        "horizontes largos (n_sub), por lo que sus correlaciones son ruidosas "
        "y no deben leerse como estimaciones precisas."
    )

# %%
# ## Grilla de scatter: PER × retorno futuro
#
# Eje X: ``log(PER)`` con un día de sesión de retraso (sin look-ahead),
# centrado en un PER de referencia **constante** (20) para que la línea
# vertical en cero sea interpretable (PER = 20).  Desplazar por una
# constante no altera las correlaciones.
#
# Eje Y: retorno futuro acumulado ``F_t(τ_f)``.
#
# El scatter se dibuja aquí de forma directa (y no con
# ``thesis.plotting.plot_scatter_grid``) porque el PER no tiene eje de
# lookback: la única característica daría una grilla de una sola columna,
# que el helper colapsa a un vector 1-D.  Se replican su convención
# (color por fecha con escala compartida y colorbar común).

PE_REFERENCE = 20.0
if __name__ == "__main__":
    log_pe_rel_shifted = np.log(pe_daily_shifted / PE_REFERENCE)
    #: 1/PER con un día de retraso, en % anual (PER = 20 <=> 5 %).
    ey_pct_shifted = 100.0 * earnings_yield.shift(1)

#: Horizontes mostrados en las grillas (2 filas x 3 columnas; 5 paneles, legibles a 12 pt).
TAU_GRID = [126, 252, 504, 756, 1008]  # 0.5, 1, 2, 3 y 4 años
if __name__ == "__main__":
    fwd_grid = {tau: forward_return(log_price, tau) for tau in TAU_GRID}


def plot_pe_scatter_grid(
    feature: pd.Series,
    fwd_by_tau: dict[int, pd.Series],
    taus: list[int],
    xlabel: str,
    vline: float,
    ncols: int = 3,
    figsize: tuple[float, float] | None = None,
) -> plt.Figure:
    """Scatter característica (eje X) × retorno futuro (eje Y) coloreado por fecha."""
    nrows = int(np.ceil(len(taus) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize or (W, 0.8 * W), squeeze=False,
        sharex=True, sharey=True, layout="constrained",
    )
    flat = axes.ravel()

    frames = [
        pd.concat(
            [feature.rename("f"), fwd_by_tau[tau].rename("y")], axis=1
        ).dropna()
        for tau in taus
    ]
    if any(frame.empty for frame in frames):
        raise ValueError("No hay datos comunes entre la característica y el retorno futuro.")

    vmin = mdates.date2num(min(frame.index.min() for frame in frames))
    vmax = mdates.date2num(max(frame.index.max() for frame in frames))

    scatter = None
    for ax, tau, data in zip(flat, taus, frames):
        scatter = ax.scatter(
            data["f"], data["y"],
            c=mdates.date2num(data.index), cmap="thesis_time",
            vmin=vmin, vmax=vmax, s=2, alpha=0.6, rasterized=True,
        )
        ax.axhline(0, color=pal.INK, lw=0.8, alpha=0.6)
        ax.axvline(vline, color=pal.GREY, lw=0.8, ls="--")  # PER = 20
        ax.set_title(rf"$\tau_f$ = {tau / TRADING_DAYS:.1f} años")
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel("Retorno futuro")

    for ax in flat[len(taus):]:
        ax.set_visible(False)
    # La columna cuyo panel inferior está oculto conserva su eje X propio.
    for ax in flat[len(taus) - ncols:len(taus)]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(xlabel)

    cbar = fig.colorbar(scatter, ax=axes, fraction=0.03, aspect=35, pad=0.02)
    cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    cbar.set_label("Fecha")
    return fig


if __name__ == "__main__":
    fig = plot_pe_scatter_grid(
        log_pe_rel_shifted, fwd_grid, TAU_GRID,
        xlabel=rf"$\log(\mathrm{{PER}}/{PE_REFERENCE:.0f})$", vline=0.0,
    )
    fig.savefig(FIG_DIR / "per_spy_scatter_grid.pdf")
    plt.show()

# %%
# ## Análisis para 1/PER (earnings yield)
#
# Mismo análisis con ``1/PER`` en % anual (un día de retraso).  La línea
# vertical marca 5 % (PER = 20).  Es la transformación sin outliers de cola
# superior: PER alto <=> yield cercano a 0.  La relación esperada es de
# signo **positivo** (yield alto => retorno futuro alto).

if __name__ == "__main__":
    fig = plot_pe_scatter_grid(
        ey_pct_shifted, fwd_grid, TAU_GRID,
        xlabel=r"$1/\mathrm{PER}$ (\% anual)", vline=100.0 / PE_REFERENCE,
    )
    fig.savefig(FIG_DIR / "per_spy_ey_scatter_grid.pdf")
    plt.show()

    ey_rows = corr_table[corr_table["variante"] == "1/PER (earnings yield)"]
    print("1/PER — correlaciones por esquema de muestreo")
    print(ey_rows[["tau_f", "n", "pearson", "spearman", "n_sub", "pearson_sub",
                   "spearman_sub", "n_m", "pearson_m", "spearman_m"]]
          .set_index("tau_f").round(3).to_string())

# %%
# ## Boxplots del retorno futuro por bins del PER
#
# Se agrupa el retorno futuro en 10 bins de igual anchura sobre el rango
# de ``log(PER)`` (con un día de retraso) y se muestran las distribuciones
# junto con la ECDF del feature, para dos horizontes representativos.

# Mismos boxplots para 1/PER (% anual, un día de retraso).
if __name__ == "__main__":
    for tau_f in (126, 504):
        pearson_corr = plot_feature_boxplots(
            ey_pct_shifted, forward_return(log_price, tau_f),
            n_quantiles=5,
            x_axis="bins",
            show_density=True,
            feature_name=r"$1/\mathrm{PER}$ (\% anual)",
            target_name="Retorno futuro",
            target_window=tau_f,
        )
        plt.gcf().savefig(FIG_DIR / f"per_spy_ey_bins_boxplot_tau{tau_f}.pdf")
        print(f"1/PER Pearson (τ_f={tau_f}): {pearson_corr:.3f}")

    # %%
    # ## Nota sobre la interpretación
    #
    # * El PER es un **nivel** sin memoria: su contenido predictivo, si lo
    #   hay, es de largo plazo (regímenes de valoración), no de corto plazo.
    # * La correlación instantánea entre un PER constante durante ~21 días y
    #   un retorno futuro de 126 sesiones mezcla dos fuentes de ruido: los
    #   empates del *forward fill* y el solapamiento de ventanas.  Por eso se
    #   reportan los tres esquemas de muestreo.
    # * No se construye ninguna estrategia: una correlación distinta de cero
    #   no implica rentabilidad tras costes.
    # * El desplazamiento de un mes (``PER (lag 1 mes)``) es la variante
    #   relevante si el CSV está fechado "as-of" (valor de fin de mes
    #   publicado el día 1 del mes siguiente): en ese caso el PER del mes en
    #   curso no era información pública durante ese mes.

# %%
# ## Configuración del experimento
#
# ``CONFIG`` reúne los parámetros que definen el análisis.

if __name__ == "__main__":
    CONFIG: dict[str, Any] = {
        "ticker": TICKER,
        "start_date": START,
        "end_date": END,
        "tau_f": list(TAU_F),
        "variants": list(VARIANTS.keys()),
        "pe_reference": PE_REFERENCE,
        "min_horizon_sessions": MIN_HORIZON_SESSIONS,
    }

# %%
# ## Métricas del experimento
#
# ``metrics_df`` reformatea la ``corr_table`` ya calculada (no se recalcula
# nada) en formato ancho: una fila por variante de la característica (columna
# ``model``) y una columna por métrica y horizonte, de modo que cada celda
# del ledger corresponde a una combinación única de variante, métrica y
# horizonte.

_PER_METRIC_COLS = [
    "pearson",
    "spearman",
    "pearson_sub",
    "spearman_sub",
    "pearson_m",
    "spearman_m",
]

if __name__ == "__main__":
    metrics_df = corr_table.pivot(
        index="variante", columns="tau_f", values=_PER_METRIC_COLS
    ).sort_index()
    metrics_df.columns = [
        f"{metric}_tau{int(tau)}" for metric, tau in metrics_df.columns
    ]
    metrics_df = metrics_df.reset_index().rename(columns={"variante": "model"})

# %%
# ## Evolución temporal de 1/PER
#
# Serie diaria de 1/PER en % anual (un día de retraso), con la referencia
# PER = 20 (5 %).

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(W, 0.45 * W))
    ax.plot(ey_pct_shifted.index, ey_pct_shifted, color=pal.BLUE, lw=1.0)
    ax.axhline(100.0 / PE_REFERENCE, color=pal.GREY, lw=0.8, ls="--")
    ax.set_xlabel("Fecha")
    ax.set_ylabel(r"1/PER (\% anual)")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(FIG_DIR / "per_spy_ey_timeseries.pdf")
    plt.show()

    # %%

# %%
# ## Publicación de métricas en el ledger
#
# Celda final que envía las métricas disponibles al ledger estandarizado de la
# tesis.  No recalcula resultados; captura las variables del notebook.

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="feature_analysis/per",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="PER",
    )

# %%
