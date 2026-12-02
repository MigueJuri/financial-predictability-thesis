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
# # Predicción de Volatilidad con LSTM (Alpaca SIP, barras intradía)
#
# Variante del cuaderno `Volatilidad_LSTM.py` que descarga barras de
# **5 minutos** de **Alpaca** (feed SIP) y las agrega a barras de
# ``bar_minutes`` minutos (de 15 min a una sesión completa, 390 min) para
# alimentar a la LSTM.
#
# **Features**: además de las 13 base se calcula un conjunto ampliado
# de ~90 features causales con escalas de una barra a un año
# (``EXTENDED_FEATURE_GROUPS`` en `src/thesis/volatility_bars.py`): RV
# multiescala (1-252 sesiones) y de la sesión en curso, semivarianzas,
# variación bipotencia y saltos, cuarticidad, asimetría y curtosis
# realizadas, estimadores de rango (Parkinson, Garman-Klass,
# Rogers-Satchell, Yang-Zhang), volatilidad cierre a cierre, vol-of-vol y
# régimen, retornos y apalancamiento, volumen e iliquidez de Amihud,
# calendario y la estructura temporal del VIX (VIX, VIX9D, VIX3M, pendientes
# y prima de varianza; cierres de ``d-1``).  Las nuevas variables positivas
# van siempre en log.  Tras estandarizarlas se proyectan sobre las
# **20 componentes principales** de mayor varianza (PCA ajustado solo en
# train), que son la entrada de la LSTM y del modelo lineal.
#
# Diseño del experimento:
#
# * **Sesión regular**: solo barras de 09:30 a 16:00 (Alpaca trae también
#   pre-market y post-market, que se descartan).
# * **Target**: log de la volatilidad realizada anualizada de la sesión
#   siguiente ``d+1`` (horizonte fijo de **un día**, coherente con el
#   backtest, que rebalancea a diario), con la RV intradía de 5 minutos sin
#   el salto overnight.  Es el mismo para cualquier tamaño de barra.
# * **Orígenes**: en train cada barra es un origen (el target es la RV de las
#   ``barras_por_sesión`` barras siguientes); en validación y test se
#   pronostica al **cierre de cada sesión**: con horizonte de un día las
#   ventanas no se solapan.
# * **Sin suavizado**: features, targets y pronósticos son crudos.
# * **Modelo lineal**: una regresión (ridge, ``alpha`` elegido en validación)
#   sobre exactamente la misma secuencia de entrada que la LSTM.
# * **Optimización de hiperparámetros** (etapa 0, Optuna): explora el tamaño
#   de barra, la historia de la secuencia, la arquitectura y el entrenamiento.
#   El objetivo es la LINEX de validación; el test no interviene.
#
# La lógica reutilizable vive en `src/thesis/volatility_bars.py`,
# `src/thesis/volatility_hpo.py`, `src/thesis/volatility_intraday.py`,
# `src/thesis/volatility_models.py` y `src/thesis/volatility_evaluation.py`.
#
# Etapas: :func:`run_hpo` (opcional) → :func:`prepare_data` →
# :func:`train_and_infer` → :func:`load_predictions` → :func:`compute_metrics`
# → :func:`run_backtest_and_strategies` → :func:`run_controls`.
#
# **Credenciales**: define `ALPACA_API_KEY` y `ALPACA_SECRET_KEY` en el
# entorno (p. ej. `uv run --env-file .env ...`); el archivo `.env` está
# ignorado por Git.  El feed SIP requiere suscripción.
#
# **VIX**: cierres diarios de Yahoo Finance (``yfinance``), sin credenciales.
#
# **Caché**: las barras descargadas y el VIX viven en ``data/volatility_alpaca/raw``;
# los artefactos de cada configuración en
# ``data/volatility_alpaca/<fingerprint>``; los estudios de Optuna en
# ``data/volatility_alpaca/hpo/<fingerprint>`` (reanudables).

# %%
from __future__ import annotations

import copy
import hashlib
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

warnings.filterwarnings("ignore")

# Permite ejecutar el archivo desde ``notebooks/`` o ``notebooks/volatility/``.
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1] if _HERE.name == "volatility" else _HERE.parents[2]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis import palette as pal
from thesis.config import DATA_DIR, RISK_FREE_RATE, SEED, TRADING_DAYS
from thesis.volatility import count_extreme_moves
from thesis.volatility_bars import (
    ALL_BAR_FEATURES,
    BASE_FEATURES,
    EXTENDED_FEATURE_GROUPS,
    BarExperimentFactory,
)
from thesis.volatility_evaluation import (
    calculate_adaptability,
    decay_func,
    diebold_mariano_test,
    evaluate_forecasts,
    fit_decay,
    run_vol_timing_backtest,
    summarize_returns,
)
from thesis.volatility_hpo import (
    DEFAULT_ALPHAS,
    DEFAULT_SPACE,
    best_params,
    build_experiment,
    fit_har_on_experiment,
    fit_linear_on_experiment,
    run_lstm_hpo,
    split_scores,
    summarize_hpo,
    train_lstm_on_experiment,
    trials_dataframe,
)
from thesis.volatility_intraday import (
    VIX_TICKERS,
    download_ohlcv_alpaca,
    download_vix_term_structure,
)

# %%
# ## Configuración del experimento
CONFIG: dict[str, Any] = {
    # Datos: barras base de 5 minutos (de ellas salen todas las barras).
    "ticker": "SPY",
    "start_date": "2015-01-01",  # Alpaca SIP 5Min solo devuelve datos desde 2016-01
    "end_date": None,
    "timeframe": "5Min",
    "base_minutes": 5,
    "feed": "sip",
    "adjustment": "all",
    # Índices de volatilidad (Yahoo) → columnas; None = sin features de VIX.
    "vix_tickers": dict(VIX_TICKERS),
    # Compresión log de las 13 features base positivas (RV, Parkinson,
    # GK, volumen relativo, rango...).  False = escala original.  Las
    # ampliadas positivas van siempre en log.
    "log_features": True,
    # Divisiones temporales (por sesión, inclusive): 60/20/20 sobre las
    # 2742 sesiones desde 2016-01-04 (train 2016-01 → 2022-07-15).
    "train_end": "2022-07-15",
    "val_end": "2024-09-19",
    # Secuencias: barras de ``bar_minutes`` (debe dividir 390 y ser múltiplo
    # de 5) y ``lookback_days`` sesiones de historia por secuencia.
    "bar_minutes": 130,
    "lookback_days": 10,
    # Horizonte fijo de una sesión (target = RV de d+1), coherente con el
    # backtest diario.  No se optimiza; ver :data:`FORECAST_HORIZON`.
    "forecast_horizon": 1,
    # Uno de cada ``train_stride`` orígenes de train (1 = todas las barras).
    "train_stride": 1,
    # Pérdida de la LSTM: "linex" (asimétrica, usa linex_b) o "mse".
    "loss": "mse",
    "linex_b": 0.5,
    # 13 base + ~90 ampliadas (con VIX); ver EXTENDED_FEATURE_GROUPS.
    "features": list(ALL_BAR_FEATURES),
    # PCA sobre las features estandarizadas (ajustado solo en train):
    # int = nº de componentes (las de mayor varianza); float en (0, 1) =
    # fracción de varianza a retener; None = todas (solo rotación).
    "pca_components": 20,
    # Hiperparámetros: "auto" = los elige Optuna (ver HPO; sobreescriben a
    # los valores de abajo); "manual" = se usan ``manual_params`` tal cual.
    "hparams_mode": "auto",
    "manual_params": {
        "bar_minutes": 130,
        "lookback_days": 8,
        "hidden": 3,
        "dropout": 0.2,
        "lr": 1e-5,
        "batch_size": 32,
        "weight_decay": 1e-4,
    },
    # Arquitectura
    "hidden": 12,
    "dropout": 0.2,
    # Entrenamiento
    "batch_size": 32,
    "lr": 2e-5,
    "weight_decay": 1e-4,
    "min_epochs": 1,
    "max_epochs": 1000,
    "patience": 15,
    "grad_clip": 1.0,
    # Modelo lineal: grilla del ridge (0 = MCO se prueba siempre).
    "linear_alphas": list(DEFAULT_ALPHAS),
    # Backtest (post-proceso: no entra en el fingerprint)
    "cost_bps": 0.0,
    # Sin señal de momentum: siempre comprado, escalado por la volatilidad.
    "momentum": False,
    # Referencia de volatilidad σ̄_t: mediana rodante de la σ realizada de las
    # últimas ``sigma_ref_window`` sesiones, con shift(1) (usa hasta t-1).
    "sigma_ref_window": 252,
    # Tasa libre de riesgo anual para los Sharpe (3 %, como en el Cap. Estrategias).
    "rf_annual": RISK_FREE_RATE,
    # Salidas (se reubican a ``cache_dir`` salvo que se pasen rutas absolutas)
    "model_path": "lstm_vol_alpaca_model.pt",
    "inference_path": "lstm_vol_alpaca_inference.pkl",
    "metrics_path": "metrics_alpaca.csv",
    "config_path": "lstm_vol_alpaca_config.json",
    "seed": SEED,
}

#: Optimización de hiperparámetros (etapa 0).  Es cara: ``run=False`` solo
#: carga los estudios ya guardados (si existen).
HPO: dict[str, Any] = {
    "run": True,
    # Trials totales del estudio (los ya terminados no se repiten).
    "n_trials": 40,
    "space": {**copy.deepcopy(DEFAULT_SPACE)},
    # Tope de barras por secuencia (lookback_days · barras por sesión).
    "max_seq_len": 120,
    # Entrenamiento más corto durante la búsqueda; el modelo final usa los
    # mismos valores para reproducir el trial elegido.
    "overrides": {"min_epochs": 1, "max_epochs": 150, "patience": 10},
}

#: Horizonte de pronóstico en sesiones.  Fijo en 1: el backtest rebalancea
#: a diario, así que cada pronóstico cubre exactamente el día que se opera.
FORECAST_HORIZON: int = 1

#: Claves que definen los datos (caché de descargas y fingerprint de HPO).
_DATA_KEYS: tuple[str, ...] = (
    "ticker",
    "start_date",
    "end_date",
    "timeframe",
    "base_minutes",
    "feed",
    "adjustment",
    "vix_tickers",
    "log_features",
)

#: Claves que definen el experimento y entran en el fingerprint del caché.
_FINGERPRINT_KEYS: tuple[str, ...] = (
    *_DATA_KEYS,
    "train_end",
    "val_end",
    "bar_minutes",
    "lookback_days",
    "forecast_horizon",
    "train_stride",
    "loss",
    "linex_b",
    "features",
    "pca_components",
    "hidden",
    "dropout",
    "batch_size",
    "lr",
    "weight_decay",
    "min_epochs",
    "max_epochs",
    "patience",
    "grad_clip",
    "linear_alphas",
    "seed",
)

#: Rutas de salida que se reubican al directorio de caché por defecto.
_OUTPUT_PATH_KEYS: tuple[str, ...] = (
    "model_path",
    "inference_path",
    "metrics_path",
    "config_path",
)

#: Directorio raíz de los cachés del cuaderno.
ALPACA_DIR: Path = DATA_DIR / "volatility_alpaca"


# %%
def _hash(payload: dict[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def config_fingerprint(cfg: dict[str, Any]) -> str:
    """Hash SHA-256 estable sobre las claves que definen el experimento.

    Las rutas de salida y los parámetros del backtest quedan fuera para no
    invalidar el caché cuando solo cambian el destino o el post-proceso.
    """
    # ``loss`` es posterior a las primeras corridas: si falta (None), no entra
    # en el hash, para que su fingerprint original siga siendo válido.
    return _hash(
        {
            k: cfg.get(k)
            for k in _FINGERPRINT_KEYS
            if not (k == "loss" and cfg.get(k) is None)
        }
    )


def hpo_fingerprint(cfg: dict[str, Any], hpo: dict[str, Any]) -> str:
    """Fingerprint del estudio de Optuna.

    Depende de los datos, de las claves fijas del experimento y del espacio
    de búsqueda, pero **no** del número de trials: así se pueden añadir
    trials y reanudar.
    """
    fixed = {
        k: cfg.get(k)
        for k in _FINGERPRINT_KEYS
        if k not in hpo["space"] and k not in hpo["overrides"]
    }
    return _hash(
        {
            **fixed,
            **hpo["overrides"],
            "space": hpo["space"],
            "max_seq_len": hpo["max_seq_len"],
        }
    )


def _merge_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Combina :data:`CONFIG` con las sobreescrituras del usuario.

    Calcula el fingerprint y deriva ``cache_dir``.  Las rutas de salida
    relativas se reubican dentro de ``cache_dir``; las absolutas se respetan.

    Raises
    ------
    ValueError
        Si ``forecast_horizon`` no es :data:`FORECAST_HORIZON` (un día).
    """
    cfg = {**CONFIG, **(config or {})}
    cfg.setdefault("seed", SEED)
    if cfg["forecast_horizon"] != FORECAST_HORIZON:
        raise ValueError(
            f"forecast_horizon debe ser {FORECAST_HORIZON} (coherente con el "
            f"backtest diario), no {cfg['forecast_horizon']!r}."
        )
    cache_dir = ALPACA_DIR / config_fingerprint(cfg)
    cfg["cache_dir"] = str(cache_dir)
    for key in _OUTPUT_PATH_KEYS:
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else cache_dir / p.name)
    return cfg


# %%
#: Fábricas de experimentos ya construidas (una por juego de datos).
_FACTORIES: dict[str, BarExperimentFactory] = {}


def load_factory(config: dict[str, Any] | None = None) -> BarExperimentFactory:
    """Descarga (o lee del caché) las barras base y arma la fábrica.

    La fábrica filtra la sesión regular, agrega a diario y cachea en memoria
    barras y features por tamaño de barra, de modo que las etapas y la HPO
    no repiten ese trabajo.
    """
    cfg = _merge_config(config)
    key = _hash({k: cfg.get(k) for k in _DATA_KEYS})
    if key not in _FACTORIES:
        print(
            f"\n[DATOS] {cfg['ticker']} ({cfg['timeframe']}, feed={cfg['feed']}) "
            f"desde {cfg['start_date']} (caché en {ALPACA_DIR / 'raw'})..."
        )
        raw = download_ohlcv_alpaca(
            cfg["ticker"],
            start=cfg["start_date"],
            end=cfg.get("end_date"),
            timeframe=cfg["timeframe"],
            feed=cfg["feed"],
            adjustment=cfg.get("adjustment", "all"),
            cache_dir=ALPACA_DIR / "raw",
        )
        print(f"  Barras base: {raw.shape} | {raw.index[0]} → {raw.index[-1]}")
        print("  Nota: el timestamp de Alpaca marca el inicio de la barra.")
        print(f"  Features base en log: {cfg['log_features']}")
        market = None
        if cfg.get("vix_tickers"):
            market = download_vix_term_structure(
                cfg["start_date"],
                cfg.get("end_date"),
                tickers=cfg["vix_tickers"],
                cache_dir=ALPACA_DIR / "raw",
            )
            print(
                f"  VIX ({', '.join(market.columns)}): {len(market)} días | "
                f"{market.index[0].date()} → {market.index[-1].date()}"
            )
        factory = BarExperimentFactory(
            raw,
            base_minutes=cfg["base_minutes"],
            log_features=cfg["log_features"],
            market=market,
        )
        daily = factory.daily
        print(
            f"  Sesión regular: {len(factory.df_base)} barras, {len(daily)} sesiones "
            f"({daily.index[0].date()} → {daily.index[-1].date()})"
        )
        n_extreme = count_extreme_moves(daily)
        if n_extreme:
            print(f"  INFO: {n_extreme} movimientos diarios > 15% (retenidos).")
        _FACTORIES[key] = factory
    return _FACTORIES[key]


# %%
def _hpo_dir(cfg: dict[str, Any], hpo: dict[str, Any]) -> Path:
    return ALPACA_DIR / "hpo" / hpo_fingerprint(cfg, hpo)


def _empty_hpo(studies: dict[int, Any] | None = None) -> dict[str, Any]:
    studies = studies or {}
    return {
        "studies": studies,
        "summary": pd.DataFrame(),
        "trials": trials_dataframe(studies),
        "best": {},
    }


def run_hpo(
    config: dict[str, Any] | None = None,
    hpo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Etapa 0: optimización de hiperparámetros (horizonte de un día).

    Con ``hpo["run"] = True`` corre (o reanuda) el estudio de
    :func:`thesis.volatility_hpo.run_lstm_hpo`; con ``False`` solo lo carga
    si ya existe en disco.  Todo se decide en **validación**.

    Returns
    -------
    dict[str, Any]
        ``studies``, ``summary`` (mejor trial), ``trials`` (todos) y ``best``
        (parámetros para :data:`CONFIG`); vacíos si no hay estudio.
    """
    import optuna

    cfg = _merge_config(config)
    hpo = {**HPO, **(hpo or {})}
    storage_dir = _hpo_dir(cfg, hpo)
    db = storage_dir / "hpo.db"

    if hpo["run"]:
        studies = run_lstm_hpo(
            load_factory(cfg),
            cfg,
            horizons=[FORECAST_HORIZON],
            n_trials=hpo["n_trials"],
            storage_dir=storage_dir,
            space=hpo["space"],
            max_seq_len=hpo["max_seq_len"],
            overrides=hpo["overrides"],
            alphas=cfg["linear_alphas"],
            device=torch.device("cpu"),
        )
    elif db.exists():
        storage = f"sqlite:///{db}"
        names = set(optuna.study.get_all_study_names(storage))
        name = f"lstm_vol_H{FORECAST_HORIZON}"
        studies = (
            {FORECAST_HORIZON: optuna.load_study(study_name=name, storage=storage)}
            if name in names
            else {}
        )
        print(f"[HPO] Estudio {'cargado' if studies else 'no encontrado'} en {db}.")
    else:
        print(f"[HPO] No hay estudio en {storage_dir}; se usa CONFIG tal cual.")
        return _empty_hpo()

    summary = summarize_hpo(studies)
    if summary.empty:
        print("[HPO] Ningún trial completo todavía; se usa CONFIG tal cual.")
        return _empty_hpo(studies)

    best = {**hpo["overrides"], **best_params(studies, FORECAST_HORIZON)}
    best.pop("linear_alpha", None)  # se vuelve a elegir en validación

    cols = [
        "n_complete", "val_loss", "bar_minutes", "lookback_days",
        "hidden", "dropout", "lr", "batch_size", "skill_lstm", "skill_lineal",
        "r2_lstm", "r2_lineal", "r2_harrv", "sharpe_lstm", "n",
    ]
    print("\n[HPO] Mejor trial (métricas de validación):")
    print(
        summary[[c for c in cols if c in summary]].to_string(
            index=False, float_format=lambda x: f"{x:.4g}"
        )
    )
    print(f"\n[HPO] Parámetros elegidos: {best}")
    return {
        "studies": studies,
        "summary": summary,
        "trials": trials_dataframe(studies),
        "best": best,
    }


# %%
def prepare_data(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Etapa 1: datos del experimento (barras, features, orígenes, splits).

    Remuestrea las barras base a ``bar_minutes``, calcula las features por
    barra, divide por sesión en train/val/test, purga las barras cuyo target
    cruza la frontera, ajusta escalador y PCA **solo con train** y define
    los orígenes de pronóstico (todas las barras en train; el cierre de cada
    sesión en val/test).

    Unidades
    --------
    ``y_log``: log de la volatilidad realizada forward anualizada.
    ``y_s``: lo mismo estandarizado con media y desviación del train.
    ``X``: proyección de las features estandarizadas sobre las componentes
    principales del train (adimensional).

    Returns
    -------
    dict[str, Any]
        Experimento de :meth:`thesis.volatility_bars.BarExperimentFactory.build`.
    """
    cfg = _merge_config(config)
    Path(cfg["cache_dir"]).mkdir(parents=True, exist_ok=True)
    with open(cfg["config_path"], "w") as f:
        json.dump(
            {
                k: v
                for k, v in cfg.items()
                if isinstance(v, (str, int, float, bool, list))
            },
            f,
            indent=2,
        )
    print("[CONFIG] Guardada en:", cfg["config_path"])

    exp = build_experiment(load_factory(cfg), cfg)

    evr = exp["explained_variance_ratio"]
    L, b = exp["lookback_bars"], exp["bars_per_day"]
    print(
        f"\n[BARRAS] {cfg['bar_minutes']} min → {b} barras/sesión; "
        f"secuencias de {L} barras ({cfg['lookback_days']} sesiones)."
    )
    feats = set(cfg["features"])
    counts = {"Base": len(feats & set(BASE_FEATURES))}
    counts |= {g: len(feats & set(c)) for g, c in EXTENDED_FEATURE_GROUPS.items()}
    print(
        f"[FEATURES] {len(cfg['features'])} en total: "
        + ", ".join(f"{g} {n}" for g, n in counts.items() if n)
    )
    print(
        f"[PCA] {len(cfg['features'])} features → {exp['pca'].n_components_} "
        f"componentes (varianza explicada en train: {evr.sum():.1%}; "
        f"primeras 5: {', '.join(f'{v:.1%}' for v in evr[:5])})"
    )
    for split in ("train", "val", "test"):
        d = exp["dates"][split]
        print(
            f"[{split.upper():5s}] {len(exp['origins'][split]):6d} orígenes | "
            f"{pd.Timestamp(d[0]).date()} → {pd.Timestamp(d[-1]).date()}"
        )
    return exp


# %%
def train_and_infer(
    config: dict[str, Any] | None = None,
    prepared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Etapa 2: entrena la LSTM, ajusta Lineal y HAR-RV y predice val/test.

    Si ya existe ``inference_path`` para el fingerprint actual, lo carga y
    no reentrena.  Las predicciones se guardan **crudas**, en log.

    Unidades
    --------
    ``y_*_log``: log de la volatilidad anualizada.  ``sigma_bar``: mediana
    del train en volatilidad anualizada.  ``bt_ret``: retornos logarítmicos
    diarios de la sesión ``d+1`` de cada origen de test.

    Returns
    -------
    dict[str, Any]
        Artefacto de inferencia (también en disco) más ``model`` (``None``
        si se usó caché).
    """
    cfg = _merge_config(config)
    inference_path = Path(cfg["inference_path"])
    if inference_path.exists():
        print(f"\n[CACHE] Inferencia encontrada en {inference_path}; no se reentrena.")
        with open(inference_path, "rb") as f:
            return {**pickle.load(f), "model": None}
    if prepared is None:
        raise ValueError("train_and_infer requiere el diccionario 'prepared'.")
    exp = prepared

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DISPOSITIVO] Usando: {device}")

    print("\n[LSTM] Entrenando...")
    fit = train_lstm_on_experiment(exp, cfg, device)
    n_tr = len(exp["origins"]["train"])
    print(
        f"  Parámetros entrenables: {fit['n_params']:,} | orígenes de train: {n_tr:,}"
    )

    lin = fit_linear_on_experiment(exp, cfg["linear_alphas"])
    n_coef = 1 + exp["lookback_bars"] * exp["X"].shape[1]
    print(
        f"\n[LINEAL] {n_coef} coeficientes; alpha (ridge) elegido en "
        f"validación: {lin['alpha']:g}"
    )

    har = fit_har_on_experiment(exp)
    print(har["model"].summary())

    preds_val = {
        "LSTM": fit["pred_log"]["val"],
        "Lineal": lin["pred_log"]["val"],
        "HAR-RV": har["pred_log"]["val"],
    }
    val_scores = split_scores(exp, preds_val, "val", cfg)
    print(
        "\n[VALIDACIÓN] "
        + ", ".join(
            f"{k} = {v:.4f}"
            for k, v in val_scores.items()
            if k.startswith(("skill", "r2"))
        )
    )

    bt = exp["backtest"]["test"]
    art = {
        "horizon": exp["horizon"],
        "bar_minutes": exp["bar_minutes"],
        "lookback_bars": exp["lookback_bars"],
        "dates": exp["dates"]["test"],
        "y_true_log": exp["y_log"]["test"],
        "y_lstm_log": fit["pred_log"]["test"],
        "y_lin_log": lin["pred_log"]["test"],
        "y_har_log": har["pred_log"]["test"],
        "persistence": exp["persistence"]["test"],
        "sigma_bar": exp["sigma_bar"],
        "bt_ret": bt["ret"],
        "bt_dates": bt["dates"],
        "bt_ret_warmup": bt["ret_warmup"],
        "linear_alpha": lin["alpha"],
        "val_scores": val_scores,
        "history": fit["history"],
    }
    with open(inference_path, "wb") as f:
        pickle.dump(art, f)
    print(f"  Inferencia (log, cruda) guardada → {inference_path}")
    return {**art, "model": fit["model"]}


# %%
def _rolling_sigma_ref(cfg: dict[str, Any], bt_dates: Any) -> np.ndarray:
    """Mediana rodante de la σ realizada diaria, alineada con ``bt_dates``.

    σ realizada de la sesión ``j``: ``sqrt(252 · rv_intraday_j)`` (anualizada).
    La referencia de la sesión operada ``j`` es la mediana de las
    ``sigma_ref_window`` sesiones **anteriores** (``shift(1)``): sin
    look-ahead y con historia previa al test (train/val) como calentamiento.
    """
    daily = load_factory(cfg).daily
    sigma_real = np.sqrt(TRADING_DAYS * daily["rv_intraday"])
    w = int(cfg["sigma_ref_window"])
    ref = sigma_real.rolling(w, min_periods=w).median().shift(1)
    out = ref.reindex(pd.DatetimeIndex(bt_dates)).to_numpy(dtype=float) + 1e-8
    if np.isnan(out).any():
        raise ValueError(
            f"σ̄_t con NaN en el test: faltan {w} sesiones previas o fechas "
            "desalineadas con las sesiones del experimento."
        )
    return out


# %%
def load_predictions(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Etapa 3: lee la inferencia y pasa a volatilidad anualizada (cruda).

    No hay suavizado: ``y_true`` es el target y ``y_lstm``, ``y_lin`` y
    ``y_har`` son los pronósticos tal cual, uno por sesión.

    Returns
    -------
    dict[str, Any]
        Series en sigma, ``persistence``, ``sigma_bar`` (mediana del train),
        ``sigma_ref`` (mediana rodante por sesión operada), fechas de los
        orígenes (``dates``) y de los retornos operados (``bt_dates``),
        ``bt_ret``, ``bt_ret_warmup``, ``horizon`` y ``history``.
    """
    cfg = _merge_config(config)
    path = Path(cfg["inference_path"])
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path}: ejecuta antes la etapa de entrenamiento "
            "(train_and_infer)."
        )
    with open(path, "rb") as f:
        art = pickle.load(f)
    keep = (
        "persistence", "sigma_bar", "dates", "bt_dates", "bt_ret", "bt_ret_warmup",
        "horizon", "history", "val_scores", "linear_alpha",
    )
    sigma_ref = _rolling_sigma_ref(cfg, art["bt_dates"])
    return {
        "sigma_ref": sigma_ref,
        "y_true": np.exp(art["y_true_log"]),
        "y_lstm": np.exp(art["y_lstm_log"]),
        "y_lin": np.exp(art["y_lin_log"]),
        "y_har": np.exp(art["y_har_log"]),
        **{k: art[k] for k in keep},
    }


# %%
def compute_metrics(
    config: dict[str, Any] | None = None,
    preds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Etapa 4: métricas de test de LSTM, HAR-RV y Lineal (crudas).

    Con horizonte de un día los errores no se solapan, así que el test de
    Diebold-Mariano usa ``h = 1``.

    Unidades
    --------
    Todas las métricas en volatilidad anualizada (sigma).

    Returns
    -------
    dict[str, Any]
        ``lstm``, ``har``, ``lin`` (diccionarios de métricas), ``dm`` (por
        par de modelos) y ``metrics_df`` (escrito en disco).
    """
    cfg = _merge_config(config)
    preds = preds if preds is not None else load_predictions(cfg)
    y_true = preds["y_true"]
    models = {
        "LSTM": preds["y_lstm"],
        "HAR-RV": preds["y_har"],
        "Lineal": preds["y_lin"],
    }

    print(f"\n[EVALUACIÓN] Test: {len(y_true)} pronósticos diarios.")
    m = {name: evaluate_forecasts(y_true, p, label=name) for name, p in models.items()}
    for name, p in models.items():
        m[name]["Sesgo"] = float(np.mean(p - y_true))

    dm = {
        f"{a} vs {b}": diebold_mariano_test(
            y_true - models[a], y_true - models[b], h=1, labels=(a, b)
        )
        for a, b in (("LSTM", "HAR-RV"), ("LSTM", "Lineal"), ("Lineal", "HAR-RV"))
    }

    metrics_df = pd.DataFrame(list(m.values()))
    metrics_df.to_csv(cfg["metrics_path"], index=False)
    print(f"\n  Métricas guardadas → {cfg['metrics_path']}")
    print(
        metrics_df[["model", "R2", "RMSE", "MAE", "QLIKE", "Sesgo"]].to_string(
            index=False
        )
    )

    print("\n[CHECKLIST DE VALIDACIÓN] (LSTM, test)")
    m_lstm = m["LSTM"]
    flags = {
        "R² > 0.08": m_lstm["R2"] > 0.08,
        "Dir. Acc. > 0.55": m_lstm["Dir_Acc"] > 0.55,
        "Spearman r > 0.15": m_lstm["Spearman_r"] > 0.15,
        "Spearman p < 0.05": m_lstm["Spearman_p"] < 0.05,
        "MZ F p > 0.05 (insesgado)": m_lstm["MZ_F_pval"] > 0.05,
    }
    for check, passed in flags.items():
        print(f"  {'✓' if passed else '✗'}  {check}")

    return {
        "lstm": m["LSTM"],
        "har": m["HAR-RV"],
        "lin": m["Lineal"],
        "dm": dm,
        "metrics_df": metrics_df,
    }


# %%
def _backtest(
    preds: dict[str, Any], sigma_hat: np.ndarray, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Vol-timing en test con rebalanceo diario."""
    return run_vol_timing_backtest(
        preds["bt_ret"],
        sigma_hat,
        preds["sigma_ref"],
        cfg["cost_bps"],
        momentum=cfg["momentum"],
        rf_annual=cfg["rf_annual"],
        credit_cash=True,
    )


def run_backtest_and_strategies(
    config: dict[str, Any] | None = None,
    preds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Etapa 5: backtest de vol-timing con la LSTM (test).

    Al cierre de cada sesión ``d`` se fija la posición de ``d+1``: siempre
    comprado, con tamaño ``clip(σ̄_t / σ̂, 0, 1)`` (sin señal de momentum), donde
    ``σ̄_t`` es la mediana rodante de la σ realizada de las últimas
    ``sigma_ref_window`` sesiones (``shift(1)``).  Re-ejecutable sin reentrenar (p. ej. al
    cambiar ``cost_bps``).

    Returns
    -------
    dict[str, Any]
        ``backtest``, ``summary`` (Vol-Timed, Buy & Hold),
        ``asset_stats`` y ``bt_dates``.
    """
    cfg = _merge_config(config)
    preds = preds if preds is not None else load_predictions(cfg)

    print("\n[BACKTEST] Vol-timing en test, rebalanceo diario...")
    bt = _backtest(preds, preds["y_lstm"], cfg)
    asset_stats = summarize_returns(np.expm1(preds["bt_ret"]), rf_annual=cfg["rf_annual"])

    summary = pd.DataFrame(
        [
            {
                "strategy": "Vol-Timed",
                "total_return": bt["total_vol"],
                "sharpe": bt["sharpe_vol"],
                "maxdd": bt["maxdd_vol"],
                "calmar": bt["calmar_vol"],
            },
            {
                "strategy": "Buy & Hold",
                "total_return": asset_stats["total_return"],
                "sharpe": asset_stats["sharpe"],
                "maxdd": asset_stats["maxdd"],
                "calmar": asset_stats["calmar"],
            },
        ]
    )
    print(summary.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"  Mejora Sharpe vs buy & hold: {bt['sharpe_vs_bh']:+.4f}")
    if bt["sharpe_vs_bh"] > 0.2:
        print("  ✓ Mejora > 0.2 Sharpe: la predicción de vol agrega valor.")
    else:
        print("  ✗ Mejora ≤ 0.2: la predicción de vol es marginal para el sizing.")
    return {
        "backtest": bt,
        "summary": summary,
        "asset_stats": asset_stats,
        "bt_dates": preds["bt_dates"],
    }


# %%
def run_controls(
    config: dict[str, Any] | None = None,
    preds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Etapa 5b: la misma regla de posicionamiento con distintos ``σ̂``.

    LSTM, HAR-RV, la regresión lineal (mismos predictores y rezagos que la
    LSTM) y la persistencia (volatilidad realizada de la sesión ``d``), con
    la misma ``σ̄`` y el mismo rebalanceo diario (siempre comprado).

    Returns
    -------
    dict[str, Any]
        ``strategies`` (retorno, Sharpe, caída máxima y exposición media).
    """
    cfg = _merge_config(config)
    preds = preds if preds is not None else load_predictions(cfg)
    sigma_hats = {
        "Vol (LSTM)": preds["y_lstm"],
        "Vol (HAR-RV)": preds["y_har"],
        "Vol (lineal)": preds["y_lin"],
        "Vol (persistencia)": preds["persistence"],
    }
    rows = []
    for name, sig in sigma_hats.items():
        bt = _backtest(preds, sig, cfg)
        rows.append(
            {
                "strategy": name,
                "total_return": bt["total_vol"],
                "sharpe": bt["sharpe_vol"],
                "maxdd": bt["maxdd_vol"],
                "exposure": bt["exposure_vol"],
            }
        )
    strategies = pd.DataFrame(rows)
    print("\n[CONTROLES] Estrategia con distintos sigma_hat (test):")
    print(strategies.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    return {"strategies": strategies}


# %%
def run_experiment(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pipeline completo (sin HPO): datos → entrenamiento → métricas → backtest."""
    cfg = _merge_config(config)
    prepared = prepare_data(cfg)
    trained = train_and_infer(cfg, prepared)
    preds = load_predictions(cfg)
    metrics = compute_metrics(cfg, preds)
    backtest = run_backtest_and_strategies(cfg, preds)
    controls = run_controls(cfg, preds)
    return {
        "prepared": prepared,
        "trained": trained,
        "preds": preds,
        "metrics": metrics,
        "backtest": backtest,
        "controls": controls,
    }


# %%
# ## Ejecución por etapas
#
# Cada etapa tiene su propia celda para poder re-ejecutar el post-proceso
# (métricas, backtest y figuras) sin volver a entrenar.

# %%
# ### Etapa 0: optimización de hiperparámetros
#
# ``CONFIG["hparams_mode"]`` elige el origen de los hiperparámetros:
# ``"manual"`` usa ``CONFIG["manual_params"]``; ``"auto"`` usa Optuna (con
# ``HPO["run"] = True`` corre o reanuda los estudios; con ``False`` carga los
# que existan, y si no hay ninguno usa :data:`CONFIG` tal cual).
# ``BEST_CONFIG`` es la configuración con la que corren las etapas siguientes.

if __name__ == "__main__":
    if CONFIG["hparams_mode"] == "auto":
        hpo_result = run_hpo(CONFIG, HPO)
        BEST_CONFIG = {**CONFIG, **hpo_result["best"]}
    elif CONFIG["hparams_mode"] == "manual":
        hpo_result = _empty_hpo()  # las celdas de figuras/exportación lo esperan
        BEST_CONFIG = {**CONFIG, **CONFIG["manual_params"]}
        print(f"[HPO] Modo manual: {CONFIG['manual_params']}")
    else:
        raise ValueError(
            f"hparams_mode debe ser 'auto' o 'manual', no {CONFIG['hparams_mode']!r}."
        )

# %%
# ### Etapas 1-2: datos y entrenamiento

if __name__ == "__main__":
    prepared = prepare_data(BEST_CONFIG)
    trained = train_and_infer(BEST_CONFIG, prepared)

# %%
# ### Etapa 3: predicciones (crudas)

if __name__ == "__main__":
    preds = load_predictions(BEST_CONFIG)

# %%
# ### Etapa 4: métricas

if __name__ == "__main__":
    metrics = compute_metrics(BEST_CONFIG, preds)

# %%
# ### Etapa 5: backtest y estrategias
#
# Cambiar ``CONFIG["cost_bps"]`` y re-ejecutar **esta celda** actualiza el
# backtest sin reentrenar.

if __name__ == "__main__":
    backtest = run_backtest_and_strategies(BEST_CONFIG, preds)

# %%
# ### Etapa 5b: controles (regresión lineal, HAR-RV y persistencia)

if __name__ == "__main__":
    controls = run_controls(BEST_CONFIG, preds)

# %%
# ## Gráficas
#
# Las figuras se dibujan *in situ* para poder personalizarlas sin tocar las
# funciones de ``src/``.  Todas llevan el prefijo ``lstm_vol_alpaca_``.

# %%
# ### Estilo
#
# Estilo común de la tesis (``styles/thesis.mplstyle``): ancho de texto de
# 155 mm, cuerpo a 12 pt y LaTeX.

if __name__ == "__main__":
    plt.style.use(_ROOT / "styles" / "thesis.mplstyle")
    from thesis.plotting import instalar_year_axis
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas

    #: Figuras de este cuaderno: ``figures/Volatilidad_LSTM_Alpaca/``.
    FIG_DIR = _ROOT / "figures" / "Volatilidad_LSTM_Alpaca"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    PLOT_PATHS = {
        "loss": FIG_DIR / "lstm_vol_alpaca_loss.pdf",
        "predictions": FIG_DIR / "lstm_vol_alpaca_predictions.pdf",
        "timeseries": FIG_DIR / "lstm_vol_alpaca_timeseries.pdf",
        "adaptability": FIG_DIR / "lstm_vol_alpaca_adaptability.pdf",
        "backtest": FIG_DIR / "lstm_vol_alpaca_backtest.pdf",
        "ranks": FIG_DIR / "lstm_vol_alpaca_ranks.pdf",
        "april2025": FIG_DIR / "lstm_vol_alpaca_april2025.pdf",
        "hpo_bars": FIG_DIR / "lstm_vol_alpaca_hpo_bars.pdf",
        "pca_scree": FIG_DIR / "lstm_vol_alpaca_pca_scree.pdf",
        "pca_loadings": FIG_DIR / "lstm_vol_alpaca_pca_loadings.pdf",
    }

# %%
# ### Datos comunes
#
# Un punto por sesión de test: el pronóstico hecho al cierre de ``d`` para
# la volatilidad de ``d+1``.

if __name__ == "__main__":
    y_true = preds["y_true"]
    y_lstm = preds["y_lstm"]
    y_har = preds["y_har"]
    y_lin = preds["y_lin"]
    dates = pd.DatetimeIndex(preds["dates"])
    bt_dates = pd.DatetimeIndex(preds["bt_dates"])

# %%
# ### 1. Pérdida de entrenamiento

if __name__ == "__main__":
    history = preds["history"]
    fig, ax = plt.subplots()
    ax.plot(history["train_loss"], color=pal.BLUE, lw=1.2, label="Entrenamiento")
    ax.plot(history["val_loss"], color=pal.ROSE, lw=1.2, label="Validación")
    ax.set_xlabel("Época")
    ax.set_ylabel(
        r"$\ell_{\text{MSE}}$" if BEST_CONFIG.get("loss") == "mse" else r"$\ell_{\text{LINEX}}$"
    )
    ax.legend()
    fig.savefig(PLOT_PATHS["loss"])
    plt.show()

# %%
# ### 2. Predicción frente a realidad

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(W, 0.8 * W))
    ax.scatter(y_true, y_lstm, s=8, alpha=0.5, color=pal.BLUE, label="LSTM")
    ax.scatter(
        y_true, y_lin, s=8, alpha=0.5, color=pal.GREEN, marker="^", label="Lineal"
    )
    lo = min(y_true.min(), y_lstm.min(), y_lin.min())
    hi = max(y_true.max(), y_lstm.max(), y_lin.max())
    ax.plot([lo, hi], [lo, hi], "--", color=pal.INK, lw=1.0, alpha=0.6)
    ax.set_xlabel("Volatilidad real (anualizada)")
    ax.set_ylabel("Volatilidad predicha (anualizada)")
    ax.text(
        0.05,
        0.93,
        rf"$R^2_{{\text{{LSTM}}}} = {metrics['lstm']['R2']:.3f}$, "
        rf"$R^2_{{\text{{lineal}}}} = {metrics['lin']['R2']:.3f}$",
        transform=ax.transAxes,
    )
    ax.legend(loc="lower right")
    fig.savefig(PLOT_PATHS["predictions"])
    plt.show()

# %%
# ### 3. Evolución de la volatilidad

if __name__ == "__main__":
    # Un panel por modelo: la realizada (referencia) y la predicción, con el
    # área entre ambas sombreada (= error).
    panels = (
        ("LSTM", y_lstm, pal.BLUE),
        ("HAR-RV", y_har, pal.ROSE),
        ("Lineal", y_lin, pal.GREEN),
    )
    fig, axes = plt.subplots(
        len(panels), 1, figsize=(W, 1.1 * W), sharex=True, sharey=True
    )
    for ax, (name, pred, color) in zip(axes, panels):
        ax.plot(dates, y_true, color=pal.INK, lw=0.7, zorder=2)
        ax.plot(dates, pred, color=color, lw=0.9, zorder=3)
        ax.fill_between(dates, y_true, pred, color=color, alpha=0.25, zorder=1)
        ax.text(0.02, 0.9, name, transform=ax.transAxes, va="top", color=color)
        ax.set_ylim(bottom=0)
    axes[-1].set_xlabel("Fecha")
    fig.supylabel(r"$\sigma_{t+1}$ anual")
    fig.savefig(PLOT_PATHS["timeseries"])
    plt.show()

# %%
# ### 4. Adaptabilidad post-shock

if __name__ == "__main__":
    k_max = 5  # días hábiles post-shock: 0 (día del shock) a 5
    curves = {
        name: calculate_adaptability(y_true, p, horizon=k_max, threshold=2.5, start=0)
        for name, p in (("LSTM", y_lstm), ("HAR-RV", y_har), ("Lineal", y_lin))
    }
    if all(np.allclose(c[0], 0.0) for c in curves.values()):
        print("[ADAPTABILIDAD] No hay shocks en el test; se omite la figura.")
    else:
        k = np.arange(0, k_max + 1)
        k_fine = np.linspace(0, k_max, 101)  # ajuste exponencial, mayor resolución
        fig, ax = plt.subplots(figsize=(W, 0.55 * W))
        styles = {
            "LSTM": (pal.BLUE, "o", "-"),
            "HAR-RV": (pal.ROSE, "s", "--"),
            "Lineal": (pal.GREEN, "^", ":"),
        }
        for name, (mae, hl) in curves.items():
            color, marker, ls = styles[name]
            label = rf"{name} ($t_{{1/2}} = {hl:.1f}$ d)" if not np.isnan(hl) else name
            ax.plot(k, mae, color=color, marker=marker, ms=4, lw=0, label=label)
            popt = fit_decay(k, mae)
            if popt is not None:
                ax.plot(k_fine, decay_func(k_fine, *popt), color=color, lw=1.2, ls=ls)
        ax.set_xlabel(r"Días hábiles post-shock ($k$)")
        ax.set_ylabel("Error medio absoluto (MAE)")
        ax.set_xticks(k)
        ax.legend()
        fig.savefig(PLOT_PATHS["adaptability"])
        plt.show()

# %%
# ### 5. Backtest de vol-timing

if __name__ == "__main__":
    bt = backtest["backtest"]
    fig, ax = plt.subplots()
    ax.plot(
        bt_dates,
        np.cumprod(1.0 + bt["ret_vol"]),
        color=pal.BLUE,
        lw=1.3,
        label=f"Con Volatilidad (SR = {bt['sharpe_vol']:.2f})",
    )
    ax.plot(
        bt_dates,
        np.cumprod(1.0 + bt["ret_bh"]),
        color=pal.INK,
        lw=1.3,
        ls=":",
        label=rf"Buy \& Hold (SR = {bt['sharpe_bh']:.2f})",
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Capital (inicial = 1)")
    ax.legend(loc="upper left")
    fig.savefig(PLOT_PATHS["backtest"])
    plt.show()

# %%
# ### 6. Correlación de rangos

if __name__ == "__main__":
    rank_true = stats.rankdata(y_true)
    fig, ax = plt.subplots(figsize=(W, 0.8 * W))
    ax.scatter(
        rank_true, stats.rankdata(y_lstm), s=8, alpha=0.5, color=pal.BLUE, label="LSTM"
    )
    ax.scatter(
        rank_true, stats.rankdata(y_har), s=8, alpha=0.5, color=pal.ROSE, label="HAR-RV"
    )
    ax.scatter(
        rank_true,
        stats.rankdata(y_lin),
        s=8,
        alpha=0.5,
        color=pal.GREEN,
        marker="^",
        label="Lineal",
    )
    ax.set_xlabel("Rango: volatilidad real")
    ax.set_ylabel("Rango: volatilidad predicha")
    ax.legend()
    fig.savefig(PLOT_PATHS["ranks"])
    plt.show()

# %%
# ### 7. Abril 2025: tarifas
#
# Volatilidad realizada forward frente a los pronósticos durante 2025, con
# los anuncios de las tarifas recíprocas marcados: "Liberation Day" (2 de
# abril) y la pausa de 90 días (9 de abril).  El filtrado es exclusivamente
# temporal (no por magnitud), para no introducir sesgo de selección.

if __name__ == "__main__":
    mask = (dates >= "2025-01-01") & (dates <= "2025-08-01")
    if not mask.any():
        print("[ABRIL 2025] El test no cubre 2025; se omite la figura.")
    else:
        eventos = [
            (pd.Timestamp("2025-04-02"), "2 abr"),
            (pd.Timestamp("2025-04-09"), "9 abr"),
        ]
        fig, ax = plt.subplots()
        ax.plot(
            dates[mask],
            y_true[mask],
            color=pal.INK,
            lw=1.2,
            label="Realizada (forward)",
        )
        ax.plot(dates[mask], y_lstm[mask], color=pal.BLUE, lw=1.0, label="LSTM")
        ax.plot(
            dates[mask], y_har[mask], color=pal.ROSE, lw=1.0, ls="--", label="HAR-RV"
        )
        ax.plot(
            dates[mask], y_lin[mask], color=pal.GREEN, lw=1.0, ls=":", label="Lineal"
        )
        for fecha, texto in eventos:
            ax.axvline(fecha, color=pal.PURPLE, ls="--", lw=1.0, alpha=0.9)
            ax.annotate(
                texto,
                xy=(fecha, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4),
                textcoords="offset points",
                va="top",
                ha="left",
                color=pal.PURPLE,
            )
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo, y_hi + 0.25 * (y_hi - y_lo))
        ax.set_xlabel("Fecha")
        ax.set_ylabel("Volatilidad anualizada")
        ax.legend(loc="upper right")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        fig.savefig(PLOT_PATHS["april2025"])
        plt.show()

# %%
# ### 8. HPO: tamaño de barra
#
# Para cada tamaño de barra, *skill* de validación frente al HAR-RV
# (``1 - MSE / MSE_HAR`` en log-volatilidad; 0 = igual que el HAR-RV) del
# trial con menor LINEX, para la LSTM y para el modelo lineal con la misma
# entrada.

if __name__ == "__main__":
    trials = hpo_result["trials"]
    if trials.empty or "user_attrs_skill_lstm" not in trials:
        print("[HPO] Sin trials completos: no hay figura de la optimización.")
    else:
        done = trials[trials["state"] == "COMPLETE"]
        best_tr = done.loc[done.groupby("params_bar_minutes")["value"].idxmin()]
        best_tr = best_tr.sort_values("params_bar_minutes")
        x = np.arange(len(best_tr))
        fig, ax = plt.subplots(figsize=(W, 0.6 * W))
        ax.axhline(0.0, color=pal.GRID, lw=0.8)
        ax.plot(x, best_tr["user_attrs_skill_lstm"], color=pal.BLUE, marker="o", label="LSTM")
        ax.plot(
            x,
            best_tr["user_attrs_skill_lineal"],
            color=pal.ROSE,
            marker="s",
            ls="--",
            label="Lineal",
        )
        ax.set_xticks(x, [str(int(b)) for b in best_tr["params_bar_minutes"]])
        ax.set_xlabel("Barra (minutos)")
        ax.set_ylabel(r"\textit{Skill} vs HAR-RV (validación)")
        ax.legend()
        fig.savefig(PLOT_PATHS["hpo_bars"])
        plt.show()

# %%
# ### 9. PCA: varianza explicada
#
# Fracción de la varianza (en train) de las features estandarizadas que
# explica cada una de las componentes retenidas, y la acumulada.

if __name__ == "__main__":
    evr = prepared["explained_variance_ratio"]
    k = np.arange(1, len(evr) + 1)
    fig, ax = plt.subplots(figsize=(W, 0.55 * W))
    ax.bar(k, 100 * evr, color=pal.BLUE, label="Por componente")
    ax.plot(
        k, 100 * np.cumsum(evr), color=pal.ROSE, marker="o", ms=3, label="Acumulada"
    )
    ax.set_xlabel("Componente principal")
    ax.set_ylabel(r"Varianza explicada (\%)")
    ax.set_xticks(k[(k - 1) % 2 == 0])
    ax.set_ylim(0, 100)
    ax.legend(loc="center right")
    fig.savefig(PLOT_PATHS["pca_scree"])
    plt.show()

# %%
# ### 10. PCA: peso de cada grupo de features
#
# Para cada componente, la suma de las cargas al cuadrado de las features de
# cada grupo (las cargas de una componente tienen norma 1, así que cada
# columna suma 1).  Resume qué familias de features dominan cada componente.

if __name__ == "__main__":
    groups = {"Base": BASE_FEATURES, **EXTENDED_FEATURE_GROUPS}
    feat_names = list(BEST_CONFIG["features"])
    load2 = pd.DataFrame(prepared["pca"].components_.T ** 2, index=feat_names)
    share = pd.DataFrame(
        {g: load2.loc[[f for f in cols if f in load2.index]].sum() for g, cols in groups.items()}
    ).T
    share = share.loc[share.sum(axis=1) > 0]
    fig, ax = plt.subplots(figsize=(W, 0.6 * W))
    im = ax.imshow(share.to_numpy(), aspect="auto", cmap=pal.CMAP_SEQ, vmin=0)
    cols = np.arange(0, share.shape[1], 2)
    ax.set_xticks(cols, [str(i + 1) for i in cols])
    ax.set_yticks(np.arange(share.shape[0]), share.index)
    ax.grid(False)
    ax.set_xlabel("Componente principal")
    fig.colorbar(im, ax=ax, label="Suma de cargas al cuadrado")
    fig.savefig(PLOT_PATHS["pca_loadings"])
    plt.show()

# %%
# ## Publicación de métricas en el ledger
#
# Reutiliza ``BEST_CONFIG``, ``metrics``, ``backtest`` y ``hpo_result``.

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="volatility/lstm_alpaca",
        payload={
            "config": BEST_CONFIG,
            "best_params": hpo_result["best"],
            "metrics": {
                "LSTM": metrics["lstm"],
                "HAR-RV": metrics["har"],
                "Lineal": metrics["lin"],
            },
            "backtest": backtest["backtest"],
            "summary": backtest["summary"],
        },
        chapter="Volatilidad",
    )

# %%
