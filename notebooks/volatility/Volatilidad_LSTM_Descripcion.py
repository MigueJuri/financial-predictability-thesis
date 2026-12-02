# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.4
#   kernelspec:
#     display_name: tesis
#     language: python
#     name: python3
# ---

# %%
# # Figuras descriptivas del modelo de volatilidad
#
# Cuaderno paralelo a ``Volatilidad_LSTM.py`` que produce las figuras
# necesarias para *describir* el problema y el modelo en el texto de la
# tesis, sin entrenar la LSTM ni volver a evaluarla.
#
# Contenido:
#
# 1. Autocorrelación de los retornos cuadrados (persistencia de la
#    volatilidad) y de los retornos simples (efecto apalancamiento).
# 2. Separación de precios logarítmicos y volatilidad realizada, con las
#    fechas de división de datos (train / validación / test).
# 3. Volatilidad hacia adelante a 5 sesiones (el objetivo del modelo)
#    frente a la volatilidad causal de 20 sesiones.
#
# Los datos se descargan con la misma función y las mismas fechas que usa
# ``Volatilidad_LSTM.py``, de modo que las figuras describen exactamente la
# serie con la que se entrenó el modelo.
#
# Las figuras se dibujan *in situ*, en celdas independientes, para poder
# personalizarlas sin tocar ``src/thesis`` y sin repetir la descarga: basta
# con re-ejecutar la celda de datos y las celdas de figura.

# %%
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

warnings.filterwarnings("ignore")

# Permite ejecutar el archivo desde ``notebooks/`` o ``notebooks/volatility/``.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1] if _HERE.name == "volatility" else _HERE.parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis.config import TRADING_DAYS
from thesis.timeseries import log_returns
from thesis.volatility import download_ohlcv

# %%
# ## Configuración
CONFIG: dict[str, Any] = {
    # Datos
    "ticker": "SPY",
    "start_date": "1995-01-01",
    # Divisiones temporales: deben coincidir con las de
    # ``Volatilidad_LSTM_Alpaca.py`` (train hasta 2020, val 2021-2022).
    "train_end": "2021-01-01",
    "val_end": "2023-01-01",
    # Corrida de ``Volatilidad_LSTM_Alpaca.py`` cuyos datos intradía se
    # grafican (precio de cierre y volatilidad realizada de 5 min).
    "alpaca_run": "2bd3b38eb07cffee",
    # Span (en sesiones) de la media exponencial de la volatilidad realizada histórica.
    "vol_window": 63,
    # Autocorrelación
    "acf_lags": 60,
    "acf_alpha": 0.05,
    # Salidas: nombres de archivo dentro de FIG_DIR (``figures/Volatilidad_LSTM_Descripcion/``)
    "acf_squared_path": "vol_desc_acf_squared_returns.pdf",
    "acf_returns_path": "vol_desc_acf_returns.pdf",
    "prices_vol_path": "vol_desc_logprice_realized_vol.pdf",
}

# %%
# ### Estilo
#
# Estilo común de la tesis (``styles/thesis.mplstyle``): ancho de texto de
# 155 mm, cuerpo a 12 pt y LaTeX.  Para cambiarlo se edita el ``.mplstyle`` y
# se re-ejecuta esta celda; los ajustes puntuales se hacen in situ.

if __name__ == "__main__":
    # Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
    STYLE = _ROOT / "styles" / "thesis.mplstyle"
    plt.style.use(STYLE)
    from thesis.plotting import instalar_year_axis
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas

    #: Figuras de este cuaderno: ``figures/Volatilidad_LSTM_Descripcion/`` en la raíz del repositorio.
    FIG_DIR = _ROOT / "figures" / "Volatilidad_LSTM_Descripcion"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

# %%
# ### Datos
#
# Retornos logarítmicos, retornos cuadrados y volatilidad realizada
# histórica (hacia atrás, por tanto sin look-ahead) de los datos diarios,
# para las autocorrelaciones.  La figura 3 usa en cambio los datos intradía
# del modelo (``Volatilidad_LSTM_Alpaca.py``).

if __name__ == "__main__":
    raw = download_ohlcv(CONFIG["ticker"], start=CONFIG["start_date"])

    log_price = np.log(raw["Close"])
    log_ret = log_returns(raw["Close"])
    sq_ret = log_ret**2

    # Media exponencial (span = ``vol_window``) de los retornos cuadrados,
    # con media nula como en la definición de la tesis; causal, sin look-ahead.
    realized_vol = (
        np.sqrt(
            sq_ret.ewm(span=CONFIG["vol_window"], min_periods=CONFIG["vol_window"]).mean()
            * TRADING_DAYS
        )
        * 100.0
    )

    train_end = pd.Timestamp(CONFIG["train_end"])
    val_end = pd.Timestamp(CONFIG["val_end"])

    print(
        f"[DATOS] {raw.shape[0]} sesiones | {raw.index[0].date()} → {raw.index[-1].date()}"
    )
    print(f"  Train: hasta {train_end.date()} | Val: hasta {val_end.date()}")

# %%
# ### 1. Autocorrelación de los retornos cuadrados
#
# La persistencia de la volatilidad se mide con la autocorrelación de
# ``r_t^2``: si el vol clustering es un rasgo del proceso, esta función
# decae lentamente desde un valor alto en el lag 1.  Las líneas discontinuas
# son las bandas de ruido blanco al 95 % (``±z / √n``).

if __name__ == "__main__":
    acf_sq = acf(sq_ret.to_numpy(), nlags=CONFIG["acf_lags"], fft=True)
    n_obs = len(sq_ret)
    z = 1.959963985
    bound = z / np.sqrt(n_obs)

    fig, ax = plt.subplots(figsize=(W, 0.5 * W))
    ax.bar(
        np.arange(1, len(acf_sq)),
        acf_sq[1:],
        color="C0",
        width=0.8,
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(bound, color="gray", ls="--", lw=0.9, label=r"$\pm 1{,}96/\sqrt{n}$ (95\,\%)")
    ax.axhline(-bound, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Retardo (sesiones)")
    ax.set_ylabel("Autocorrelación")
    ax.set_title("Autocorrelación de los retornos cuadrados")
    ax.set_xticks(np.arange(0, len(acf_sq), 5))
    ax.legend()
    fig.savefig(FIG_DIR / CONFIG["acf_squared_path"])
    plt.show()

# %%
# ### 2. Autocorrelación de los retornos simples
#
# El efecto apalancamiento se manifiesta como autocorrelación negativa de
# los retornos: las caídas grandes van seguidas de subidas y viceversa.

if __name__ == "__main__":
    acf_ret = acf(log_ret.to_numpy(), nlags=CONFIG["acf_lags"], fft=True)
    n_obs = len(log_ret)
    z = 1.959963985
    bound = z / np.sqrt(n_obs)

    fig, ax = plt.subplots(figsize=(W, 0.5 * W))
    ax.bar(
        np.arange(1, len(acf_ret)),
        acf_ret[1:],
        color="C1",
        width=0.8,
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(bound, color="gray", ls="--", lw=0.9, label=r"$\pm 1{,}96/\sqrt{n}$ (95\,\%)")
    ax.axhline(-bound, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Retardo (sesiones)")
    ax.set_ylabel("Autocorrelación")
    ax.set_title("Autocorrelación de los retornos logarítmicos")
    ax.set_xticks(np.arange(0, len(acf_ret), 5))
    ax.legend()
    fig.savefig(FIG_DIR / CONFIG["acf_returns_path"])
    plt.show()

# %%
# ### 3. Precio logarítmico y volatilidad realizada
#
# Datos del modelo de volatilidad: cierre diario del SPY (Alpaca, sesión
# regular) y volatilidad realizada de cada sesión, ``sqrt(252 · Σ r_5min²)``,
# sin el retorno nocturno.  Dos paneles apilados que comparten el eje
# temporal; las líneas verticales marcan el final del entrenamiento y el
# final de la validación.

if __name__ == "__main__":
    import json

    sys.path.insert(0, str(_HERE))
    import Volatilidad_LSTM_Alpaca as nb_alpaca

    run_dir = nb_alpaca.ALPACA_DIR / CONFIG["alpaca_run"]
    with open(run_dir / "lstm_vol_alpaca_config.json") as f:
        run_cfg = json.load(f)
    run_cfg = {
        k: v for k, v in run_cfg.items()
        if k not in {"cache_dir", *nb_alpaca._OUTPUT_PATH_KEYS}
    }
    daily = nb_alpaca.load_factory(run_cfg).daily
    log_price = np.log(daily["Close"])
    realized_vol = np.sqrt(TRADING_DAYS * daily["rv_intraday"]) * 100.0

    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(W, 0.7 * W),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.2}
    )

    # Cada partición se dibuja con su propio color; los nombres van en la leyenda.
    inicio = log_price.index[0]
    particiones = (
        ("Entrenamiento", "C0", log_price.index < train_end),
        ("Validación", "C1", (log_price.index >= train_end) & (log_price.index < val_end)),
        ("Prueba", "C2", log_price.index >= val_end),
    )
    for etiqueta, color, mask in particiones:
        ax_top.plot(
            log_price.index[mask], log_price.to_numpy()[mask], color=color, lw=0.9, label=etiqueta
        )
        idx_v = realized_vol.index
        mask_v = (
            (idx_v < train_end)
            if color == "C0"
            else ((idx_v >= train_end) & (idx_v < val_end))
            if color == "C1"
            else (idx_v >= val_end)
        )
        ax_bottom.plot(idx_v[mask_v], realized_vol.to_numpy()[mask_v], color=color, lw=0.9)

    ax_top.set_ylabel(r"ln($S_t$)")
    ax_top.text(0.02, 0.85, "a", transform=ax_top.transAxes, ha="left", va="top")
    ax_top.tick_params(labelbottom=False)
    ax_top.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0))

    ax_bottom.set_ylabel(r"$\sigma_t$ (\% anual)")
    ax_bottom.set_xlabel("Fecha")
    ax_bottom.text(0.02, 0.85, "b", transform=ax_bottom.transAxes, ha="left", va="top")

    for ax in (ax_top, ax_bottom):
        ax.axvline(train_end, color="gray", ls="--", lw=1.0)
        ax.axvline(val_end, color="gray", ls="--", lw=1.0)

    fig.savefig(FIG_DIR / CONFIG["prices_vol_path"])
    plt.show()

# %%
# ## Métricas del experimento
#
# ``metrics_df`` recoge las magnitudes ya calculadas en las celdas
# anteriores (no se recalcula nada): los primeros retardos de la
# autocorrelación de los retornos y de los retornos cuadrados, el R² del
# mejor predictor lineal AR(1) (el cuadrado de la autocorrelación del primer
# retardo) y los momentos de la volatilidad realizada intradía de la figura 3.

if __name__ == "__main__":
    metrics_df = pd.DataFrame(
        [
            {
                "model": CONFIG["ticker"],
                "acf_ret_lag1": float(acf_ret[1]),
                "acf_ret_lag5": float(acf_ret[5]),
                "acf_ret_lag10": float(acf_ret[10]),
                "acf_ret_lag20": float(acf_ret[20]),
                "acf_sq_lag1": float(acf_sq[1]),
                "acf_sq_lag5": float(acf_sq[5]),
                "acf_sq_lag10": float(acf_sq[10]),
                "acf_sq_lag20": float(acf_sq[20]),
                "acf_ret_r2": float(acf_ret[1] ** 2),
                "n_obs": int(n_obs),
                "rv_intraday_mean": float(realized_vol.mean()),
                "rv_intraday_std": float(realized_vol.std()),
            }
        ]
    )

# %%
# ## Publicación de métricas en el ledger
#
# Celda final que envía las métricas disponibles al ledger estandarizado de la
# tesis.  No recalcula resultados; captura las variables del notebook.

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="volatility/lstm_description",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="Volatilidad",
    )

# %%
