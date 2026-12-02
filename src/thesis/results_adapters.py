"""Adaptadores de payload de notebooks a :class:`thesis.results.ResultRecord`.

Cada notebook canónico declara un ``experiment_id`` al publicar.  Este módulo
mapea el payload estructurado de cada experimento a records con unidades y
protocolo correctos.  Los experimentos sin adapter cerrado se marcan como
``candidate`` con nota ``adapter pendiente``; nunca fallan la publicación.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from thesis.results import _UNKNOWN, ResultRecord, derive_result_id

#: Unidad por nombre de métrica (inferencia común).
_METRIC_UNITS: dict[str, str] = {
    "R2": "adimensional",
    "RMSE": "sigma anualizada",
    "MAE": "sigma anualizada",
    "Spearman_r": "adimensional",
    "Spearman_p": "adimensional",
    "Dir_Acc": "adimensional",
    "Dir_p": "adimensional",
    "QLIKE": "adimensional",
    "MZ_alpha": "adimensional",
    "MZ_beta": "adimensional",
    "MZ_F_pval": "adimensional",
    "total_return": "fracción",
    "sharpe": "adimensional",
    "maxdd": "fracción",
    "max_drawdown": "fracción",
    "ann_return": "fracción",
    "vol": "fracción",
    "calmar": "adimensional",
    "sharpe_improvement": "adimensional",
    "sharpe_vs_bh": "adimensional",
}

#: Nombre amigable por métrica.
_METRIC_LABELS: dict[str, str] = {
    "R2": "R²",
    "Dir_Acc": "Directional Accuracy",
}


#: Contextos entre paréntesis que en realidad son la unidad de la métrica.
_UNIT_LABELS: dict[str, str] = {"USD": "USD", "%": "%", "nats": "nats", "sesiones": "sesiones", "años": "años"}

#: Reglas (regex sobre el nombre en minúsculas → unidad) para métricas que no
#: están en :data:`_METRIC_UNITS`.  Se evalúan en orden; gana la primera.
_UNIT_RULES: tuple[tuple[str, str], ...] = (
    (r"p[-_ ]?val|p-valor|pvalue", "adimensional"),
    (r"^mi ksg", "nats"),
    (r"half_life|vida media", "sesiones"),
    (r"_years$|tau_years", "años"),
    (r"^(close|piso|price_(min|max))", "USD"),
    (r"^(observaciones|n|trades)$|^n_", "conteo"),
    (
        (
            r"^(pearson|spearman|r2|r²|ari|ami|v_measure|weighted_purity|normalized_entropy"
            r"|mean_hhi|hhi|entropy|acf|beta|alpha|z_score|sharpe|hedge_ratio|ou_r_squared"
            r"|asimetr|exceso de curtosis|grados de libertad|adf_statistic|hit_rate|f\d"
            r"|max_corr|mean_avg_corr|median_corr|bootstrap_(point|median|ci)|calmar"
            r"|precision|recall)"
        ),
        "adimensional",
    ),
)


def _split_label(label: str) -> tuple[str, str | None]:
    """Separa ``"métrica (contexto)"`` en ``("métrica", "contexto")``.

    Respeta paréntesis anidados (``"resid_ma (Pico P1 (2014-04-04))"``).  Sin
    paréntesis final devuelve ``(label, None)``.
    """
    label = label.strip()
    if not label.endswith(")"):
        return label, None
    depth = 0
    for i in range(len(label) - 1, -1, -1):
        if label[i] == ")":
            depth += 1
        elif label[i] == "(":
            depth -= 1
            if depth == 0:
                metric = label[:i].strip()
                return (metric, label[i + 1 : -1].strip()) if metric else (label, None)
    return label, None


def _infer_unit(metric_name: str, value: Any) -> str:
    """Unidad de una métrica: tabla explícita, luego ``%`` en el valor, luego reglas."""
    if metric_name in _METRIC_UNITS:
        return _METRIC_UNITS[metric_name]
    if isinstance(value, str) and value.strip().endswith("%"):
        return "%"
    name = metric_name.lower().strip()
    for pattern, unit in _UNIT_RULES:
        if re.search(pattern, name):
            return unit
    return _UNKNOWN


def _sample_size_from_row(row: pd.Series, payload: dict[str, Any]) -> int | str:
    """``sample_size`` desde una columna ``n``/``N`` de la fila o del payload."""
    for col in ("n", "N", "n_obs"):
        if col in row.index and pd.notna(row[col]):
            try:
                return int(row[col])
            except (TypeError, ValueError):
                break
    size = payload.get("sample_size")
    return int(size) if isinstance(size, (int, np.integer)) else _UNKNOWN


def _coerce_str(value: Any) -> str:
    if value is None:
        return _UNKNOWN
    if isinstance(value, (pd.Timestamp,)):
        return str(value.date())
    if isinstance(value, (float, int)):
        return str(value)
    return str(value)


def _extract_period(config: dict[str, Any]) -> tuple[str, str, str, str]:
    """Extrae periodo de datos y fechas de split desde la config."""
    start = config.get("start_date", config.get("start", _UNKNOWN))
    train_end = config.get("train_end", _UNKNOWN)
    val_end = config.get("val_end", _UNKNOWN)
    end = config.get("end_date", config.get("end", _UNKNOWN))

    data_period = f"{start} → {end}" if start != _UNKNOWN and end != _UNKNOWN else _UNKNOWN
    train_dates = f"{_UNKNOWN} → {train_end}" if train_end != _UNKNOWN else _UNKNOWN
    val_dates = f"{train_end} → {val_end}" if train_end != _UNKNOWN and val_end != _UNKNOWN else _UNKNOWN
    test_dates = f"{val_end} → {end}" if val_end != _UNKNOWN and end != _UNKNOWN else _UNKNOWN
    return data_period, train_dates, val_dates, test_dates


def _protocol_from_config(config: dict[str, Any]) -> str:
    parts: list[str] = []
    if "forecast_horizon" in config:
        parts.append(f"h={config['forecast_horizon']}d")
    if "cost_bps" in config:
        parts.append(f"cost={config['cost_bps']}bps")
    if "lookback" in config:
        parts.append(f"lookback={config['lookback']}")
    return "; ".join(parts) if parts else _UNKNOWN


def _sample_size_from_metrics(metrics: dict[str, Any]) -> int | str:
    if "N" in metrics:
        return int(metrics["N"]) if pd.notna(metrics["N"]) else _UNKNOWN
    return _UNKNOWN


def _records_from_model_metrics(
    chapter: str,
    experiment: str,
    config: dict[str, Any],
    metrics_by_model: dict[str, dict[str, Any]],
    code_path: str = _UNKNOWN,
    asset: str = _UNKNOWN,
    baseline: str = _UNKNOWN,
    target_definition: str = _UNKNOWN,
) -> list[ResultRecord]:
    """Crea records a partir de un dict ``{modelo: métricas}``."""
    data_period, train_dates, val_dates, test_dates = _extract_period(config)
    protocol = _protocol_from_config(config)
    records: list[ResultRecord] = []

    for model, metrics in metrics_by_model.items():
        sample_size = _sample_size_from_metrics(metrics)
        for metric_name, value in metrics.items():
            if metric_name in ("model", "N"):
                continue
            label = _METRIC_LABELS.get(metric_name, metric_name)
            fingerprint = {"model": model, "metric": metric_name, "config_keys": sorted(config.keys())}
            rec = ResultRecord(
                result_id=derive_result_id(
                    chapter=chapter,
                    experiment=experiment,
                    metric_name=label,
                    model=model,
                    asset=asset,
                    fingerprint=fingerprint,
                ),
                chapter=chapter,
                experiment=experiment,
                metric_name=label,
                metric_value=value,
                unit=_METRIC_UNITS.get(metric_name, _UNKNOWN),
                model=model,
                baseline=baseline,
                asset=asset,
                data_source=config.get("data_source", "yfinance"),
                frequency=config.get("frequency", "daily"),
                adjustments=config.get("adjustments", _UNKNOWN),
                data_period=data_period,
                train_dates=train_dates,
                val_dates=val_dates,
                test_dates=test_dates,
                target_definition=target_definition or config.get("target_definition", _UNKNOWN),
                horizon=_coerce_str(config.get("forecast_horizon", _UNKNOWN)),
                sample_size=sample_size,
                protocol=protocol,
                code_path=code_path,
                status="published",
            )
            records.append(rec)
    return records


def _records_from_summary(
    chapter: str,
    experiment: str,
    config: dict[str, Any],
    summary: pd.DataFrame,
    code_path: str = _UNKNOWN,
    asset: str = _UNKNOWN,
    baseline: str = _UNKNOWN,
) -> list[ResultRecord]:
    """Crea records a partir de un DataFrame de comparación de estrategias."""
    records: list[ResultRecord] = []
    data_period, train_dates, val_dates, test_dates = _extract_period(config)
    protocol = _protocol_from_config(config)

    for _, row in summary.iterrows():
        model = str(row.get("strategy", _UNKNOWN))
        for metric_name in ("total_return", "sharpe", "maxdd", "calmar"):
            if metric_name not in row:
                continue
            label = f"{model} {metric_name}"
            fingerprint = {"strategy": model, "metric": metric_name}
            rec = ResultRecord(
                result_id=derive_result_id(
                    chapter=chapter,
                    experiment=experiment,
                    metric_name=label,
                    model=model,
                    asset=asset,
                    fingerprint=fingerprint,
                ),
                chapter=chapter,
                experiment=experiment,
                metric_name=label,
                metric_value=row[metric_name],
                unit=_METRIC_UNITS.get(metric_name, _UNKNOWN),
                model=model,
                baseline=baseline,
                asset=asset,
                data_source=config.get("data_source", "yfinance"),
                frequency=config.get("frequency", "daily"),
                data_period=data_period,
                train_dates=train_dates,
                val_dates=val_dates,
                test_dates=test_dates,
                horizon=_coerce_str(config.get("forecast_horizon", _UNKNOWN)),
                sample_size=_UNKNOWN,
                protocol=protocol,
                code_path=code_path,
                status="published",
            )
            records.append(rec)
    return records


def _lstm_adapter(
    experiment: str,
    code_path: str,
    asset_default: str = "SPY",
) -> Callable[[str, Any], list[ResultRecord]]:
    """Factory de adapters para los experimentos de volatilidad con LSTM.

    El payload esperado es ``{"config": ..., "metrics": {modelo: métricas},
    "backtest": {...}, "summary": DataFrame}``: las métricas de cada modelo
    se expanden en un record por métrica, el backtest aporta las métricas de
    vol-timing y el ``summary`` la comparación de estrategias.
    """

    def adapter(experiment_id: str, payload: Any) -> list[ResultRecord]:
        if not isinstance(payload, dict):
            return _candidate_record(experiment_id, "payload no es dict")

        config = payload.get("config", {})
        metrics = payload.get("metrics", {})
        backtest = payload.get("backtest", {})
        summary = payload.get("summary")
        chapter = "Volatilidad"
        asset = config.get("ticker", asset_default)
        target = "log-vol realizada forward 5d anualizada"

        records: list[ResultRecord] = []
        if isinstance(metrics, dict):
            records.extend(
                _records_from_model_metrics(
                    chapter=chapter,
                    experiment=experiment,
                    config=config,
                    metrics_by_model=metrics,
                    code_path=code_path,
                    asset=asset,
                    baseline="HAR-RV",
                    target_definition=target,
                )
            )

        # Métricas de vol-timing del backtest.
        if isinstance(backtest, dict):
            data_period, train_dates, val_dates, test_dates = _extract_period(config)
            protocol = _protocol_from_config(config)
            bt_metrics = {
                k: v
                for k, v in backtest.items()
                if k in ("sharpe_improvement", "sharpe_vs_bh", "total_vol", "total_base", "total_bh")
            }
            for metric_name, value in bt_metrics.items():
                label = metric_name.replace("_", " ")
                rec = ResultRecord(
                    result_id=derive_result_id(
                        chapter=chapter,
                        experiment=experiment,
                        metric_name=label,
                        model="Vol-Timed",
                        asset=asset,
                        fingerprint={"metric": metric_name},
                    ),
                    chapter=chapter,
                    experiment=experiment,
                    metric_name=label,
                    metric_value=value,
                    unit=_METRIC_UNITS.get(metric_name, _UNKNOWN),
                    model="Vol-Timed",
                    baseline="Buy & Hold",
                    asset=asset,
                    data_period=data_period,
                    train_dates=train_dates,
                    val_dates=val_dates,
                    test_dates=test_dates,
                    target_definition=target,
                    protocol=protocol,
                    code_path=code_path,
                    status="published",
                )
                records.append(rec)

        if isinstance(summary, pd.DataFrame):
            records.extend(
                _records_from_summary(
                    chapter=chapter,
                    experiment=experiment,
                    config=config,
                    summary=summary,
                    code_path=code_path,
                    asset=asset,
                    baseline="Buy & Hold",
                )
            )

        if not records:
            return _candidate_record(experiment_id, "sin métricas estructuradas")
        return records

    return adapter


def _generic_dataframe_adapter(
    chapter: str,
    code_path: str,
) -> Callable[[str, Any], list[ResultRecord]]:
    """Factory de adapters para notebooks que exportan un ``metrics_df``.

    ``code_path`` es la ruta real del notebook que produce el experimento;
    se declara de forma explícita porque el nombre del archivo no coincide
    con el ``experiment_id`` en la mayoría de los casos.
    """

    def adapter(experiment_id: str, payload: Any) -> list[ResultRecord]:
        if not isinstance(payload, dict):
            return _candidate_record(experiment_id, "payload no es dict")
        df = payload.get("metrics_df")
        config = payload.get("config", {})
        if not isinstance(df, pd.DataFrame) or df.empty:
            return _candidate_record(experiment_id, "metrics_df vacío")

        experiment = experiment_id.split("/")[-1]
        records: list[ResultRecord] = []
        data_period, train_dates, val_dates, test_dates = _extract_period(config)
        protocol = _protocol_from_config(config)

        # Intentar detectar columna de modelo/estrategia.
        model_col = None
        for col in ("model", "strategy", "Method", "method"):
            if col in df.columns:
                model_col = col
                break

        # Formato largo: una columna de etiquetas y una ``value``.  La etiqueta
        # (``"alpha (q=0.10)"``) es la métrica, con el contexto entre paréntesis
        # como modelo o, si es una unidad, como ``unit``.
        value_cols = [c for c in df.columns if c != model_col]
        long_format = model_col is not None and value_cols == ["value"]

        for _, row in df.iterrows():
            model = str(row.get(model_col, _UNKNOWN)) if model_col else _UNKNOWN
            sample_size = _sample_size_from_row(row, payload)
            for metric_name in df.columns:
                if metric_name == model_col:
                    continue
                value = row[metric_name]
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    # La métrica no aplica a esta fila (p. ej. el drawdown de
                    # un benchmark): no se publica una fila con ``nan``.
                    continue
                label = _METRIC_LABELS.get(metric_name, metric_name)
                # El ``result_id`` se deriva siempre igual que antes de separar
                # la etiqueta, para que los ids ya citados no cambien.
                result_id = derive_result_id(
                    chapter=chapter,
                    experiment=experiment,
                    metric_name=label,
                    model=model,
                    fingerprint={"row": int(_), "metric": metric_name},
                )
                rec_metric, rec_model, unit = label, model, None
                if long_format:
                    rec_metric, context = _split_label(model)
                    rec_model = _UNKNOWN
                    if context is not None:
                        if context in _UNIT_LABELS:
                            unit = _UNIT_LABELS[context]
                        else:
                            rec_model = context
                rec = ResultRecord(
                    result_id=result_id,
                    chapter=chapter,
                    experiment=experiment,
                    metric_name=rec_metric,
                    metric_value=value,
                    unit=unit or _infer_unit(rec_metric, value),
                    sample_size=sample_size,
                    model=rec_model,
                    asset=config.get("ticker", _UNKNOWN),
                    data_period=data_period,
                    train_dates=train_dates,
                    val_dates=val_dates,
                    test_dates=test_dates,
                    protocol=protocol,
                    code_path=code_path,
                    status="candidate",
                    notes="adapter genérico; revisar unidades y protocolo",
                )
                records.append(rec)
        return records

    return adapter


def _candidate_record(experiment_id: str, reason: str) -> list[ResultRecord]:
    """Genera un record ``candidate`` cuando no hay adapter cerrado."""
    rec = ResultRecord(
        result_id=derive_result_id(
            chapter="unknown",
            experiment=experiment_id,
            metric_name="adapter_pending",
            fingerprint=experiment_id,
        ),
        experiment=experiment_id,
        metric_name="adapter_pending",
        metric_value="unknown",
        status="candidate",
        notes=f"adapter pendiente: {reason}",
    )
    return [rec]


#: Ruta real del notebook que produce cada experimento canónico.
#:
#: Es la fuente de verdad del vínculo *resultado ↔ código*: el nombre del
#: archivo no coincide con el ``experiment_id`` en la mayoría de los casos
#: (``feature_analysis/momentum`` → ``momentum_analysis.py``).
CODE_PATHS: dict[str, str] = {
    "volatility/lstm_daily": "notebooks/volatility/Volatilidad_LSTM.py",
    "volatility/lstm_alpaca": "notebooks/volatility/Volatilidad_LSTM_Alpaca.py",
    "volatility/lstm_description": "notebooks/volatility/Volatilidad_LSTM_Descripcion.py",
    "feature_analysis/momentum": "notebooks/feature_analysis/momentum_analysis.py",
    "feature_analysis/volatility": "notebooks/feature_analysis/volatility_analysis.py",
    "feature_analysis/momentum_volatility": (
        "notebooks/feature_analysis/momentum_volatility_analysis.py"
    ),
    "feature_analysis/moving_average_distance": (
        "notebooks/feature_analysis/moving_average_distance_analysis.py"
    ),
    "feature_analysis/per": "notebooks/feature_analysis/per_analysis.py",
    "trend_following/strategy_v2": (
        "notebooks/trend_following_strategy/Trend_Following_Strategy_v2.py"
    ),
    "pair_trading/selection_mi": "notebooks/pair_trading/1_PairSelectionMutualInformation.py",
    "pair_trading/selection_pearson": "notebooks/pair_trading/2_PairSelectionPearson.py",
    "pair_trading/practical": "notebooks/pair_trading/PracticalPairTrading.py",
    "pair_trading/spread": "notebooks/pair_trading/Spread.py",
    "pair_trading/ou": "notebooks/pair_trading/OUProcess.py",
    "btc/btc": "notebooks/btc/BTC.py",
    "spy/characterization": "notebooks/spy/SPY_caracterizacion.py",
    "spy/sectors": "notebooks/spy/SPY_sectores.py",
    "spy/orderbook": "notebooks/spy/OrderBook.py",
}

#: Nombre con el que el experimento aparece en el ledger cuando no coincide
#: con el sufijo del ``experiment_id``.
DISPLAY_NAMES: dict[str, str] = {
    "volatility/lstm_daily": "LSTM diario",
    "volatility/lstm_alpaca": "LSTM Alpaca",
}


def display_name(experiment_id: str) -> str:
    """Nombre del experimento tal como aparece en el ledger."""
    return DISPLAY_NAMES.get(experiment_id, experiment_id.split("/")[-1])


def resolve_code_path(experiment: str) -> str:
    """Ruta real del notebook para un experimento del ledger.

    Devuelve ``unknown`` si el experimento no está en :data:`CODE_PATHS`.
    """
    for experiment_id, path in CODE_PATHS.items():
        if display_name(experiment_id) == experiment:
            return path
    return _UNKNOWN


#: Registro global de adaptadores.  Los ``experiment_id`` ausentes se marcan
#: automáticamente como ``candidate`` en :func:`thesis.results.publish`.
ADAPTERS: dict[str, Callable[[str, Any], list[ResultRecord]]] = {
    "volatility/lstm_daily": _lstm_adapter(
        experiment=DISPLAY_NAMES["volatility/lstm_daily"],
        code_path=CODE_PATHS["volatility/lstm_daily"],
        asset_default="SPY",
    ),
    "volatility/lstm_alpaca": _lstm_adapter(
        experiment=DISPLAY_NAMES["volatility/lstm_alpaca"],
        code_path=CODE_PATHS["volatility/lstm_alpaca"],
        asset_default="SPY",
    ),
    # Feature analysis
    "feature_analysis/momentum": _generic_dataframe_adapter(
        "Momentum", CODE_PATHS["feature_analysis/momentum"]
    ),
    "feature_analysis/volatility": _generic_dataframe_adapter(
        "Volatilidad", CODE_PATHS["feature_analysis/volatility"]
    ),
    "feature_analysis/momentum_volatility": _generic_dataframe_adapter(
        "Momentum-Volatilidad", CODE_PATHS["feature_analysis/momentum_volatility"]
    ),
    "feature_analysis/moving_average_distance": _generic_dataframe_adapter(
        "Moving Average Distance",
        CODE_PATHS["feature_analysis/moving_average_distance"],
    ),
    "feature_analysis/per": _generic_dataframe_adapter(
        "PER", CODE_PATHS["feature_analysis/per"]
    ),
    # Trend following
    "trend_following/strategy_v2": _generic_dataframe_adapter(
        "Trend Following", CODE_PATHS["trend_following/strategy_v2"]
    ),
    # Pair trading
    "pair_trading/selection_mi": _generic_dataframe_adapter(
        "Pair Trading", CODE_PATHS["pair_trading/selection_mi"]
    ),
    "pair_trading/selection_pearson": _generic_dataframe_adapter(
        "Pair Trading", CODE_PATHS["pair_trading/selection_pearson"]
    ),
    "pair_trading/practical": _generic_dataframe_adapter(
        "Pair Trading", CODE_PATHS["pair_trading/practical"]
    ),
    "pair_trading/spread": _generic_dataframe_adapter(
        "Pair Trading", CODE_PATHS["pair_trading/spread"]
    ),
    "pair_trading/ou": _generic_dataframe_adapter(
        "Pair Trading", CODE_PATHS["pair_trading/ou"]
    ),
    # BTC / SPY
    "btc/btc": _generic_dataframe_adapter("Bitcoin", CODE_PATHS["btc/btc"]),
    "spy/characterization": _generic_dataframe_adapter(
        "SPY", CODE_PATHS["spy/characterization"]
    ),
    "spy/sectors": _generic_dataframe_adapter("SPY", CODE_PATHS["spy/sectors"]),
    "spy/orderbook": _generic_dataframe_adapter("SPY", CODE_PATHS["spy/orderbook"]),
    # Descripción del problema de volatilidad
    "volatility/lstm_description": _generic_dataframe_adapter(
        "Volatilidad", CODE_PATHS["volatility/lstm_description"]
    ),
}
