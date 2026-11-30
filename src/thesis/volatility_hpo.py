"""Optimización de hiperparámetros de la LSTM de volatilidad (Optuna).

Explora el tamaño de barra de las secuencias, la historia de cada secuencia
y la arquitectura y el entrenamiento de :class:`VolatilityLSTM`, con un
**estudio por horizonte** de pronóstico.

Por qué un estudio por horizonte
--------------------------------
Con horizontes más largos la volatilidad realizada es más suave y cualquier
pérdida baja por sí sola, así que comparar pérdidas entre horizontes
favorecería siempre al más largo.  Dentro de un horizonte el objetivo es la
**mejor pérdida LINEX de validación**, comparable entre trials porque el
escalador del target y las fechas de validación no dependen ni de la barra
ni del lookback (ver :class:`thesis.volatility_bars.BarExperimentFactory`).
Entre horizontes se comparan métricas neutrales, todas en validación:

* *skill* frente al HAR-RV del mismo horizonte,
  ``1 - MSE_modelo / MSE_HAR`` en log-volatilidad;
* R² en volatilidad anualizada;
* Sharpe de la estrategia de vol-timing con rebalanceo cada ``H`` sesiones.

El conjunto de test **no** interviene en ninguna decisión.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import r2_score

from thesis.config import SEED
from thesis.volatility_bars import (
    BarExperimentFactory,
    bars_per_session,
    make_bar_sequences,
    sequence_gram,
)
from thesis.volatility_evaluation import run_vol_timing_backtest
from thesis.volatility_models import (
    HARRVModel,
    LinearLagModel,
    VolatilityLSTM,
    WindowBatchLoader,
    set_volatility_seed,
    train_lstm,
)

#: Espacio de búsqueda por defecto.  Listas = categóricas; tuplas
#: ``(lo, hi)`` = continuas (``lr`` y ``weight_decay`` en escala log).
DEFAULT_SPACE: dict[str, Any] = {
    # Deben dividir la sesión (390 min) y ser múltiplos de 5 min.  15 min se
    # descarta: 10-60x más lento por trial y nunca mejoró a 30 min.
    "bar_minutes": [30, 65, 130, 195, 390],
    # Los mejores trials usan 1 sesión; 13 solo costaba tiempo (sin mejora).
    "lookback_days": [1, 2, 3, 4, 5, 8],
    # Óptimos en 7 y 13 con meseta entre ambos: se amplía hacia arriba.
    "hidden": [5, 7, 9, 11, 13, 16, 20, 24],
    # El óptimo estaba pegado al tope previo (0.3).
    "dropout": (0.1, 0.5),
    # Óptimo ~1e-4; los extremos nunca ganaron.
    "lr": (3e-5, 3e-4),
    # Curva plana: se mantiene el rango.
    "weight_decay": (1e-6, 1e-3),
    # Óptimo en 16 (borde inferior); 64 nunca ganó.
    "batch_size": [8, 16, 32],
}

#: Parámetros de :data:`DEFAULT_SPACE` muestreados en escala logarítmica.
_LOG_PARAMS: frozenset[str] = frozenset({"lr", "weight_decay"})

#: Grilla de ``alpha`` del ridge del modelo lineal (se elige en validación).
DEFAULT_ALPHAS: tuple[float, ...] = tuple(np.logspace(-2, 4, 13).tolist())


def suggest_params(
    trial: Any,
    space: dict[str, Any] | None = None,
    max_seq_len: int | None = None,
) -> dict[str, Any]:
    """Muestrea un juego de hiperparámetros del espacio ``space``.

    Parameters
    ----------
    trial : optuna.Trial
        Trial en curso.
    space : dict[str, Any] | None
        Espacio de búsqueda; por defecto :data:`DEFAULT_SPACE`.  Un valor
        escalar fija el parámetro.
    max_seq_len : int | None
        Tope de ``lookback_days * bars_per_day``.  Las combinaciones que lo
        superan se podan sin entrenar.

    Returns
    -------
    dict[str, Any]
        Parámetros muestreados más ``lookback_bars``.

    Raises
    ------
    optuna.TrialPruned
        Si la secuencia resultante supera ``max_seq_len``.
    """
    import optuna

    space = DEFAULT_SPACE if space is None else space
    params: dict[str, Any] = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            params[name] = trial.suggest_categorical(name, spec)
        elif isinstance(spec, tuple):
            lo, hi = spec
            params[name] = trial.suggest_float(name, lo, hi, log=name in _LOG_PARAMS)
        else:
            params[name] = spec
    params["lookback_bars"] = params["lookback_days"] * bars_per_session(
        params["bar_minutes"]
    )
    if max_seq_len is not None and params["lookback_bars"] > max_seq_len:
        trial.set_user_attr("skip_reason", "lookback_bars > max_seq_len")
        raise optuna.TrialPruned()
    return params


def build_experiment(factory: BarExperimentFactory, cfg: dict[str, Any]) -> dict[str, Any]:
    """Atajo: :meth:`BarExperimentFactory.build` con las claves de ``cfg``."""
    return factory.build(
        bar_minutes=cfg["bar_minutes"],
        horizon=cfg["forecast_horizon"],
        lookback_days=cfg["lookback_days"],
        features=cfg["features"],
        train_end=cfg["train_end"],
        val_end=cfg["val_end"],
        pca_components=cfg["pca_components"],
        train_stride=cfg.get("train_stride", 1),
        eval_offset=cfg.get("eval_offset", 0),
        seed=cfg.get("seed", SEED),
    )


def _to_log(exp: dict[str, Any], pred_s: np.ndarray) -> np.ndarray:
    """Pronóstico estandarizado → log-volatilidad anualizada."""
    return exp["y_scaler"].inverse_transform(np.asarray(pred_s).reshape(-1, 1)).ravel()


def train_lstm_on_experiment(
    exp: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    epoch_callback: Callable[[int, float], None] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Entrena la LSTM sobre un experimento de barras y predice val/test.

    Parameters
    ----------
    exp : dict[str, Any]
        Salida de :meth:`BarExperimentFactory.build`.
    cfg : dict[str, Any]
        Hiperparámetros (``hidden``, ``dropout``, ``batch_size``, ``lr``,
        ``weight_decay``, ``min_epochs``, ``max_epochs``, ``patience``,
        ``grad_clip``, ``linex_b``, ``model_path``, ``seed``).
    device : torch.device
        Dispositivo de entrenamiento.
    epoch_callback : Callable[[int, float], None] | None
        Ver :func:`thesis.volatility_models.train_lstm`.
    verbose : bool
        Imprime el progreso del entrenamiento.

    Returns
    -------
    dict[str, Any]
        ``model``, ``history``, ``n_params`` y ``pred_log`` (``val``/``test``,
        log-volatilidad anualizada).
    """
    set_volatility_seed(cfg.get("seed", SEED))
    L = exp["lookback_bars"]
    X = exp["X"]
    loader = WindowBatchLoader(
        X, exp["origins"]["train"], exp["y_s"]["train"], L, cfg["batch_size"]
    )
    X_vl = torch.from_numpy(make_bar_sequences(X, exp["origins"]["val"], L))
    y_vl = torch.from_numpy(exp["y_s"]["val"])
    X_te = torch.from_numpy(make_bar_sequences(X, exp["origins"]["test"], L))

    model = VolatilityLSTM(X.shape[1], cfg["hidden"], cfg["dropout"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history = train_lstm(
        model, loader, X_vl, y_vl, cfg, device,
        epoch_callback=epoch_callback, verbose=verbose,
    )
    model.eval()
    with torch.no_grad():
        p_vl = model(X_vl.to(device)).cpu().numpy()
        p_te = model(X_te.to(device)).cpu().numpy()
    return {
        "model": model,
        "history": history,
        "n_params": n_params,
        "pred_log": {"val": _to_log(exp, p_vl), "test": _to_log(exp, p_te)},
    }


def fit_linear_on_experiment(
    exp: dict[str, Any],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> dict[str, Any]:
    """Modelo lineal con los mismos predictores y rezagos que la LSTM.

    Entra exactamente la misma secuencia (``lookback_bars`` barras de las
    componentes estandarizadas) aplanada, con constante, y el mismo target
    estandarizado y los mismos orígenes de train.  ``alpha`` del ridge se
    elige por MSE de validación (``0`` = MCO).

    Returns
    -------
    dict[str, Any]
        ``model``, ``alpha``, ``val_mse`` (por ``alpha``, en escala
        estandarizada) y ``pred_log`` (``val``/``test``).
    """
    L = exp["lookback_bars"]
    X = exp["X"]
    ztz, zty = sequence_gram(X, exp["origins"]["train"], L, exp["y_s"]["train"])
    X_vl = make_bar_sequences(X, exp["origins"]["val"], L)
    y_vl = exp["y_s"]["val"]

    val_mse: dict[float, float] = {}
    best: LinearLagModel | None = None
    for alpha in [0.0, *alphas]:
        m = LinearLagModel(alpha=alpha).fit_gram(ztz, zty)
        val_mse[alpha] = float(np.mean((m.predict(X_vl) - y_vl) ** 2))
        if best is None or val_mse[alpha] < val_mse[best.alpha]:
            best = m
    assert best is not None
    X_te = make_bar_sequences(X, exp["origins"]["test"], L)
    return {
        "model": best,
        "alpha": best.alpha,
        "val_mse": val_mse,
        "pred_log": {
            "val": _to_log(exp, best.predict(X_vl)),
            "test": _to_log(exp, best.predict(X_te)),
        },
    }


def fit_har_on_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    """HAR-RV diario del mismo horizonte, con origen al cierre de cada sesión.

    Returns
    -------
    dict[str, Any]
        ``model`` y ``pred_log`` (``val``/``test``).
    """
    har = HARRVModel(feature_cols=exp["har_cols"])
    har.fit(exp["har_X"]["train"], exp["har_y_train"])
    return {
        "model": har,
        "pred_log": {k: har.predict(exp["har_X"][k]) for k in ("val", "test")},
    }


def split_scores(
    exp: dict[str, Any],
    preds_log: dict[str, np.ndarray],
    split: str,
    cfg: dict[str, Any],
    reference: str = "HAR-RV",
) -> dict[str, float]:
    """Métricas neutrales al horizonte de varios pronósticos en un split.

    Parameters
    ----------
    exp : dict[str, Any]
        Experimento de barras.
    preds_log : dict[str, np.ndarray]
        Pronósticos en log-volatilidad por modelo (incluye ``reference``).
    split : str
        ``"val"`` o ``"test"``.
    cfg : dict[str, Any]
        Usa ``cost_bps``, ``mom_window`` y ``rf_annual``.
    reference : str
        Modelo de referencia para el *skill*.

    Returns
    -------
    dict[str, float]
        ``mse_log_<m>``, ``skill_<m>`` (vs ``reference``), ``r2_<m>`` (en
        sigma) y ``sharpe_<m>`` por modelo, más ``sharpe_base`` y ``n``.
    """
    y_log = exp["y_log"][split]
    bt = exp["backtest"][split]
    out: dict[str, float] = {"n": float(len(y_log))}
    mse_ref = float(np.mean((preds_log[reference] - y_log) ** 2))
    for name, p in preds_log.items():
        key = name.lower().replace("-", "")
        mse = float(np.mean((p - y_log) ** 2))
        out[f"mse_log_{key}"] = mse
        out[f"skill_{key}"] = 1.0 - mse / mse_ref
        out[f"r2_{key}"] = float(r2_score(np.exp(y_log), np.exp(p)))
        res = run_vol_timing_backtest(
            bt["ret"],
            np.exp(p),
            exp["sigma_bar"],
            cfg.get("cost_bps", 0.0),
            mom_window=cfg.get("mom_window", 252),
            ret_warmup=bt["ret_warmup"],
            rf_annual=cfg.get("rf_annual", 0.0),
            rebalance_every=exp["horizon"],
            momentum=cfg.get("momentum", True),
        )
        out[f"sharpe_{key}"] = res["sharpe_vol"]
        out["sharpe_base"] = res["sharpe_base"]
    return out


def _objective(
    factory: BarExperimentFactory,
    base_cfg: dict[str, Any],
    horizon: int,
    space: dict[str, Any] | None,
    max_seq_len: int | None,
    model_path: Path,
    device: torch.device,
    alphas: Sequence[float],
) -> Callable[[Any], float]:
    import optuna

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, space, max_seq_len)
        cfg = {
            **base_cfg,
            **params,
            "forecast_horizon": horizon,
            "model_path": str(model_path),
        }
        exp = build_experiment(factory, cfg)

        def report(epoch: int, val_loss: float) -> None:
            trial.report(val_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        fit = train_lstm_on_experiment(exp, cfg, device, epoch_callback=report, verbose=False)
        lin = fit_linear_on_experiment(exp, alphas)
        har = fit_har_on_experiment(exp)
        preds = {
            "LSTM": fit["pred_log"]["val"],
            "Lineal": lin["pred_log"]["val"],
            "HAR-RV": har["pred_log"]["val"],
        }
        scores = split_scores(exp, preds, "val", cfg)
        val_loss = np.asarray(fit["history"]["val_loss"])
        for k, v in {
            **scores,
            "lookback_bars": exp["lookback_bars"],
            "bars_per_day": exp["bars_per_day"],
            "n_train": len(exp["origins"]["train"]),
            "n_params": fit["n_params"],
            "best_epoch": int(np.argmin(val_loss)) + 1,
            "lin_alpha": lin["alpha"],
        }.items():
            trial.set_user_attr(k, float(v))
        return float(val_loss.min())

    return objective


def run_lstm_hpo(
    factory: BarExperimentFactory,
    base_cfg: dict[str, Any],
    horizons: Sequence[int],
    n_trials: int,
    storage_dir: Path,
    space: dict[str, Any] | None = None,
    max_seq_len: int | None = 260,
    overrides: dict[str, Any] | None = None,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    device: torch.device | None = None,
) -> dict[int, Any]:
    """Un estudio de Optuna por horizonte, reanudable desde SQLite.

    Parameters
    ----------
    factory : BarExperimentFactory
        Fuente de barras y features (cachea por tamaño de barra).
    base_cfg : dict[str, Any]
        Configuración base del cuaderno (features, splits, PCA, pérdida…).
    horizons : Sequence[int]
        Horizontes ``H`` (sesiones); uno por estudio.
    n_trials : int
        Trials **totales** por estudio; si el estudio ya tiene trials
        terminados solo se corren los que faltan.
    storage_dir : Path
        Carpeta del SQLite (``hpo.db``), de los checkpoints temporales y de
        ``hpo_trials.csv``.
    space : dict[str, Any] | None
        Espacio de búsqueda (:data:`DEFAULT_SPACE` por defecto).
    max_seq_len : int | None
        Tope de barras por secuencia (ver :func:`suggest_params`).
    overrides : dict[str, Any] | None
        Claves de ``base_cfg`` que se sustituyen durante la búsqueda (p. ej.
        menos épocas).
    alphas : Sequence[float]
        Grilla del ridge del modelo lineal.
    device : torch.device | None
        Dispositivo; por defecto CUDA si está disponible.

    Returns
    -------
    dict[int, optuna.Study]
        Estudio por horizonte.
    """
    import optuna

    storage_dir = Path(storage_dir)
    storage_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{storage_dir / 'hpo.db'}"
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = {**base_cfg, **(overrides or {})}
    seed = int(cfg.get("seed", SEED))

    studies: dict[int, Any] = {}
    for H in horizons:
        study = optuna.create_study(
            storage=storage,
            study_name=f"lstm_vol_H{int(H)}",
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed + int(H)),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10),
            load_if_exists=True,
        )
        done = sum(
            t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
            for t in study.trials
        )
        remaining = max(0, int(n_trials) - done)
        print(f"\n[HPO] H = {H}: {done} trials previos, {remaining} por correr.")
        if remaining:
            study.optimize(
                _objective(
                    factory, cfg, int(H), space, max_seq_len,
                    storage_dir / f"trial_H{int(H)}.pt", device, alphas,
                ),
                n_trials=remaining,
                gc_after_trial=True,
            )
        studies[int(H)] = study

    trials_dataframe(studies).to_csv(storage_dir / "hpo_trials.csv", index=False)
    return studies


def trials_dataframe(studies: dict[int, Any]) -> pd.DataFrame:
    """Todos los trials de todos los estudios, con columna ``horizon``."""
    frames = [s.trials_dataframe().assign(horizon=H) for H, s in studies.items()]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_hpo(studies: dict[int, Any]) -> pd.DataFrame:
    """Mejor trial de cada horizonte con sus métricas de validación.

    Returns
    -------
    pd.DataFrame
        Una fila por horizonte: ``val_loss`` (objetivo), los parámetros
        del mejor trial y los atributos guardados (*skill*, R², Sharpe…).
    """
    import optuna

    rows = []
    for H, study in sorted(studies.items()):
        complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
        if not complete:
            continue
        best = study.best_trial
        rows.append(
            {
                "horizon": H,
                "val_loss": best.value,
                "n_complete": len(complete),
                **best.params,
                **best.user_attrs,
            }
        )
    return pd.DataFrame(rows)


def best_params(studies: dict[int, Any], horizon: int) -> dict[str, Any]:
    """Parámetros del mejor trial de ``horizon`` listos para ``CONFIG``."""
    best = studies[int(horizon)].best_trial
    out = dict(best.params)
    out["forecast_horizon"] = int(horizon)
    if "lin_alpha" in best.user_attrs:
        out["linear_alpha"] = float(best.user_attrs["lin_alpha"])
    return out


def select_horizon(summary: pd.DataFrame, by: str = "skill_lstm") -> int:
    """Horizonte con mejor métrica de validación neutral (por defecto *skill*)."""
    if summary.empty:
        raise ValueError("No hay trials completos para elegir horizonte.")
    return int(summary.loc[summary[by].idxmax(), "horizon"])
