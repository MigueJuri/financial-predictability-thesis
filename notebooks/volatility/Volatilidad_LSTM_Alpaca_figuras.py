# %% [markdown]
# # Volatilidad intradía (Alpaca): figuras y tablas de la tesis
#
# Reabre una corrida ya entrenada de ``Volatilidad_LSTM_Alpaca.py`` desde su
# caché (``data/volatility_alpaca/<fingerprint>/``), **sin reentrenar**, y
# guarda en ese mismo directorio lo que el cuaderno solo imprime:
#
# - ``dm_pvalues.csv``: test de Diebold-Mariano por par de modelos.
# - ``har_coefs.csv``: coeficientes del HAR-RV con errores estándar HAC.
# - ``backtest_summary.csv``: vol-timing con cada pronóstico y Buy & Hold.
# - ``pca_explained.csv``: varianza explicada por componente (train).
# - ``lag_corr.csv``: corr(ŷ_t, σ_{t+k}) por modelo y rezago.
#
# y las figuras de ``figures/Volatilidad_LSTM_Alpaca/`` que usa la tesis.
#
# La corrida se elige con ``RUN_ID``; su ``lstm_vol_alpaca_config.json`` se
# pasa como sobreescritura de :data:`CONFIG` y se verifica que el
# fingerprint coincida (``hparams_mode`` no entra en el fingerprint).

# %%
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import Volatilidad_LSTM_Alpaca as nb

from thesis import palette as pal
from thesis.config import TRADING_DAYS
from thesis.volatility_hpo import fit_har_on_experiment

#: Corrida usada en la tesis (barras de 30 min, 13 sesiones, H = 11).
RUN_ID = "2bd3b38eb07cffee"
RUN_DIR = nb.ALPACA_DIR / RUN_ID

#: Rezagos de la correlación cruzada (en sesiones).
LAGS = np.arange(-5, 6)

#: Anuncio de los aranceles recíprocos (marca en el error acumulado).
APRIL_2025 = pd.Timestamp("2025-04-02")


# %%
def load_run_config(run_dir: Path = RUN_DIR) -> dict:
    """Config de la corrida, lista para pasar como sobreescritura de CONFIG."""
    with open(run_dir / "lstm_vol_alpaca_config.json") as f:
        cfg = json.load(f)
    drop = {"cache_dir", *nb._OUTPUT_PATH_KEYS}
    cfg = {k: v for k, v in cfg.items() if k not in drop}
    cfg.setdefault("loss", None)  # corrida anterior a la opción ``loss`` (LINEX)
    fp = nb.config_fingerprint({**nb.CONFIG, **cfg, "seed": cfg.get("seed", nb.SEED)})
    if fp != run_dir.name:
        raise ValueError(f"El fingerprint {fp} no coincide con la corrida {run_dir.name}.")
    return cfg


def daily_sigma(cfg: dict) -> pd.Series:
    """σ realizada diaria anualizada, ``sqrt(252 · RV_intradía)``, por sesión."""
    daily = nb.load_factory(cfg).daily
    return np.sqrt(TRADING_DAYS * daily["rv_intraday"])


def lag_correlations(
    dates: pd.DatetimeIndex, preds: dict[str, np.ndarray], sigma: pd.Series
) -> pd.DataFrame:
    """corr(σ̂_t, σ_{t+k}), con σ̂_t el pronóstico de la sesión ``t``.

    ``σ̂_t`` se emite al cierre de ``t − 1``: ``k = 0`` es el objetivo y
    ``k = −1`` la volatilidad ya observada al emitir el pronóstico.
    """
    idx = sigma.index
    pos = idx.get_indexer(dates)
    if (pos < 0).any():
        raise ValueError("Hay orígenes de test fuera del índice diario.")
    rows = []
    for k in LAGS:
        p = pos + 1 + k  # pos = origen (t − 1)
        ok = (p >= 0) & (p < len(idx))
        s = sigma.to_numpy()[p[ok]]
        for name, yhat in preds.items():
            rows.append(
                {"model": name, "k": int(k), "corr": float(np.corrcoef(yhat[ok], s)[0, 1])}
            )
    return pd.DataFrame(rows)


# %%
if __name__ == "__main__":
    cfg = load_run_config()
    full = nb._merge_config(cfg)
    out = Path(full["cache_dir"])
    print(f"[RUN] {RUN_ID} → {out}")

    prepared = nb.prepare_data(cfg)
    preds = nb.load_predictions(cfg)
    metrics = nb.compute_metrics(cfg, preds)
    sigma = daily_sigma(full)

    dates = pd.DatetimeIndex(preds["dates"])
    y_true = preds["y_true"]
    models = {"LSTM": preds["y_lstm"], "HAR-RV": preds["y_har"], "Lineal": preds["y_lin"]}

    # Alineación: el objetivo de cada origen es la σ de la sesión siguiente.
    pos = sigma.index.get_indexer(dates)
    err = np.max(np.abs(sigma.to_numpy()[pos + 1] - y_true) / y_true)
    print(f"[CHECK] máx |σ_(t+1) − y_true| / y_true = {err:.2e}")

    # ---- Tablas ----------------------------------------------------------
    dm = pd.DataFrame(
        [{"pair": k, **v} for k, v in metrics["dm"].items()]
    )
    dm.to_csv(out / "dm_pvalues.csv", index=False)

    har = fit_har_on_experiment(prepared)["model"].ols_res_
    names = ["const", *prepared["har_cols"]]
    har_df = pd.DataFrame(
        {"coef": har.params, "se_hac": har.bse, "pvalue": har.pvalues}, index=names
    )
    har_df.attrs["r2"] = har.rsquared
    har_df.to_csv(out / "har_coefs.csv")
    print(har_df.to_string(float_format=lambda x: f"{x:.4f}"))
    print(f"  R² (train, log) = {har.rsquared:.4f} | N = {int(har.nobs)}")

    evr = prepared["explained_variance_ratio"]
    pd.DataFrame(
        {"component": np.arange(1, len(evr) + 1), "evr": evr, "cum": np.cumsum(evr)}
    ).to_csv(out / "pca_explained.csv", index=False)
    print(f"[PCA] {len(evr)} componentes: {evr.sum():.4f} de la varianza")

    sigma_hats = {
        "LSTM": preds["y_lstm"],
        "HAR-RV": preds["y_har"],
        "Lineal": preds["y_lin"],
        "Persistencia": preds["persistence"],
    }
    rows, curves = [], {}
    n_years = len(preds["bt_ret"]) / TRADING_DAYS
    for name, sig in sigma_hats.items():
        bt = nb._backtest(preds, sig, full)
        r = bt["ret_vol"]
        curves[name] = np.cumprod(1.0 + r)
        rows.append(
            {
                "strategy": f"Vol ({name})",
                "total_return": bt["total_vol"],
                "cagr": curves[name][-1] ** (1 / n_years) - 1,
                "vol": np.std(r, ddof=1) * np.sqrt(TRADING_DAYS),
                "sharpe": bt["sharpe_vol"],
                "maxdd": bt["maxdd_vol"],
                "exposure": bt["exposure_vol"],
            }
        )
    r_bh = bt["ret_bh"]
    curves["Buy & Hold"] = np.cumprod(1.0 + r_bh)
    rows.append(
        {
            "strategy": "Buy & Hold",
            "total_return": bt["total_bh"] if "total_bh" in bt else curves["Buy & Hold"][-1] - 1,
            "cagr": curves["Buy & Hold"][-1] ** (1 / n_years) - 1,
            "vol": np.std(r_bh, ddof=1) * np.sqrt(TRADING_DAYS),
            "sharpe": bt["sharpe_bh"],
            "maxdd": bt["maxdd_bh"],
            "exposure": 1.0,
        }
    )
    bt_df = pd.DataFrame(rows)
    bt_df.to_csv(out / "backtest_summary.csv", index=False)
    bt_dates = pd.DatetimeIndex(preds["bt_dates"])
    print(
        f"\n[BACKTEST] {bt_dates[0].date()} → {bt_dates[-1].date()} "
        f"({len(bt_dates)} sesiones)"
    )
    print(bt_df.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))

    lag = lag_correlations(
        dates, {**models, "Persistencia": preds["persistence"]}, sigma
    )
    lag.to_csv(out / "lag_corr.csv", index=False)
    print("\n[REZAGOS] corr(ŷ_t, σ_{t+k}):")
    print(lag.pivot(index="k", columns="model", values="corr").round(3).to_string())

    sq = {name: (y_true - p) ** 2 for name, p in models.items()}
    cum = {name: np.cumsum(sq[name]) for name in ("HAR-RV", "LSTM", "Lineal")}
    after = dates >= APRIL_2025
    for name, c in cum.items():
        i0 = np.argmax(after) - 1
        print(
            f"[ERROR ACUM.] {name}: total {c[-1]:.4f}; antes del 2/4/2025 "
            f"{c[i0]:.4f}; desde entonces {c[-1] - c[i0]:.4f}"
        )

    # ---- Figuras ---------------------------------------------------------
    plt.style.use(nb._ROOT / "styles" / "thesis.mplstyle")
    from thesis.plotting import instalar_year_axis
    instalar_year_axis()  # años en los ejes de fecha al guardar
    W = plt.rcParams["figure.figsize"][0]
    FIG_DIR = nb._ROOT / "figures" / "Volatilidad_LSTM_Alpaca"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    style = {
        "LSTM": (pal.BLUE, "-", "o"),
        "HAR-RV": (pal.ROSE, "--", "s"),
        "Lineal": (pal.GREEN, ":", "^"),
        "Persistencia": (pal.GREY, "-.", "d"),
        "Buy & Hold": (pal.INK, ":", None),
    }

    # 1. Pérdida por época
    h = preds["history"]
    ep = np.arange(1, len(h["train_loss"]) + 1)
    best = int(np.argmin(h["val_loss"])) + 1
    fig, ax = plt.subplots()
    ax.plot(ep, h["train_loss"], color=pal.BLUE, lw=1.2, label="Entrenamiento")
    ax.plot(ep, h["val_loss"], color=pal.ROSE, lw=1.2, label="Validación")
    ax.axvline(best, color=pal.GRID, ls="--", lw=0.8)
    ax.set_xlabel("Época")
    ax.set_ylabel(r"$\ell_{\text{LINEX}}$")
    ax.set_xticks(ep[(ep - 1) % 2 == 1])
    ax.set_ylim(0.02, 0.06)
    ax.legend()
    fig.savefig(FIG_DIR / "lstm_vol_alpaca_loss.pdf")
    plt.close(fig)

    # 2. Error cuadrático acumulado de cada modelo (σ anualizada, en %²)
    fig, ax = plt.subplots()
    for name, c in cum.items():
        color, ls, _ = style[name]
        ax.plot(dates, 1e4 * c, color=color, ls=ls, lw=1.3, label=name)
    ax.axvline(APRIL_2025, color=pal.PURPLE, ls="--", lw=1.0)
    ax.annotate(
        "2 abr 2025",
        xy=(APRIL_2025, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        ha="left",
        va="top",
        color=pal.PURPLE,
    )
    ax.set_xlabel("Fecha")
    ax.set_ylabel(r"$\sum e^2$ [\%$^2$]")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88))
    fig.savefig(FIG_DIR / "lstm_vol_alpaca_cum_sqerr.pdf")
    plt.close(fig)

    # 3. Correlación por rezago (k = 0 es el objetivo)
    fig, ax = plt.subplots()
    for name in ("LSTM", "HAR-RV", "Lineal", "Persistencia"):
        color, ls, marker = style[name]
        d = lag[lag["model"] == name].sort_values("k")
        label = r"$\sigma_{t-1}$" if name == "Persistencia" else name
        ax.plot(d["k"], d["corr"], color=color, ls=ls, marker=marker, ms=4, lw=1.2, label=label)
        kmax = d.loc[d["corr"].idxmax()]
        ax.plot(kmax["k"], kmax["corr"], marker=marker, ms=9, mfc="none", color=color)
    ax.axvline(0, color=pal.GRID, ls="--", lw=0.8)
    ax.annotate(
        "objetivo",
        xy=(0, 0.02),
        xycoords=("data", "axes fraction"),
        xytext=(4, 0),
        textcoords="offset points",
        color=pal.GRID,
    )
    ax.set_xticks(LAGS)
    ax.set_xlabel(r"Rezago $k$ (días)")
    ax.set_ylabel(r"$\mathrm{corr}(\hat\sigma_{t},\, \sigma_{t+k})$")
    ax.legend(loc="lower left")
    fig.savefig(FIG_DIR / "lstm_vol_alpaca_lag_corr.pdf")
    plt.close(fig)

    # 4. Curvas de capital del vol-timing
    fig, ax = plt.subplots()
    for name in ("Buy & Hold", "LSTM"):
        color, ls, _ = style[name]
        sr = bt_df.loc[
            bt_df["strategy"].isin([name, f"Vol ({name})"]), "sharpe"
        ].iloc[0]
        label = rf"Buy \& Hold (SR = {sr:.2f})" if name == "Buy & Hold" else (
            f"Ajustada, {name} (SR = {sr:.2f})"
        )
        ax.plot(bt_dates, curves[name], color=color, ls=ls, lw=1.3, label=label)
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Capital (inicial = 1)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left")
    fig.savefig(FIG_DIR / "lstm_vol_alpaca_backtest.pdf")
    plt.close(fig)

    # 5. PCA: varianza explicada
    k = np.arange(1, len(evr) + 1)
    fig, ax = plt.subplots(figsize=(W, 0.55 * W))
    ax.bar(k, 100 * evr, color=pal.BLUE, label="Por componente")
    ax.plot(k, 100 * np.cumsum(evr), color=pal.ROSE, marker="o", ms=3, label="Acumulada")
    ax.set_xlabel("Componente principal")
    ax.set_ylabel(r"Varianza explicada (\%)")
    ax.set_xticks(k[(k - 1) % 2 == 0])
    ax.set_ylim(0, 100)
    ax.legend(loc="center right")
    fig.savefig(FIG_DIR / "lstm_vol_alpaca_pca_scree.pdf")
    plt.close(fig)

    print(f"\n[FIGURAS] → {FIG_DIR}")
