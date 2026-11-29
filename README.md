# Stochastic Dynamics and Predictability of Financial Assets

Code for my undergraduate thesis in Physics (*Tesis de Licenciatura en Física*,
original title: *Dinámica estocástica y predictibilidad de activos
financieros*), Instituto Balseiro, Argentina. Advisor: Dr. Sebastián Bouzat.

The thesis asks which statistical regularities in prices, returns and
volatility have predictive power, and whether they translate into investment
strategies that hold up out of sample once risk is taken into account. It uses
the SPY ETF as a proxy for the S&P 500, constituents of the index for pairs
analysis, and Bitcoin as a descriptive contrast.

## Main findings

- **Direction is barely predictable.** Daily noise dominates the drift, and
  momentum and volatility predictors show weak correlations with future
  returns, with confidence intervals that include zero.
- **Magnitude is partly predictable.** An LSTM forecasts realized volatility
  better than the HAR-RV benchmark, with the difference tested via
  Diebold–Mariano.
- **Strategies trade return for risk.** Trend-following, volatility targeting
  and cointegration-based pairs trading lower volatility and drawdowns, but
  do not beat buy-and-hold on return over the periods studied.

## Repository layout

```text
src/thesis/          Shared Python package
  market_data.py       Cached price downloads (yfinance)
  timeseries.py        Log returns and rolling windows
  characterization.py  Stylized facts: heavy tails, autocorrelations, bootstrap bands
  correlation.py       Correlation estimators
  features.py          Predictors and targets
  gbm.py               Geometric Brownian motion
  orderbook.py         Limit order book simulation
  volatility*.py       Volatility features, intraday bars, LSTM / HAR-RV models,
                       hyperparameter search (Optuna) and evaluation
  event_labeling.py    Triple-barrier labeling
  backtest_diagnostics.py  Strategy backtests and risk metrics
  pair_trading.py      Spread, Ornstein–Uhlenbeck fit, mutual information, clustering
  portfolio.py         Long-only portfolio construction
  btc.py               Bitcoin power-law regression and cycles
  plotting.py, palette.py  Shared figure style
  results*.py          Bookkeeping of the numbers reported in the thesis
notebooks/           Analyses, one folder per chapter (Jupytext .py notebooks)
  spy/                 SPY characterization, sector composition, order book, GBM
  feature_analysis/    Predictability of momentum, volatility and moving-average features
  volatility/          Volatility forecasting with LSTM vs. HAR-RV
  trend_following_strategy/  Momentum and volatility-adjusted strategies
  pair_trading/        Pair selection (Pearson, mutual information), OU spread, trading
  portfolio/           1/N, inverse-volatility and HRP portfolios
  btc/                 Bitcoin power law and market cycles
tests/               pytest suite
scripts/             Command-line helpers
```

Each notebook folder has its own README describing the analysis (in Spanish).

## Installation

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MigueJuri/financial-predictability-thesis.git
cd financial-predictability-thesis
uv sync
```

PyTorch is installed from the CPU wheel index, so no CUDA dependencies are
downloaded. Without uv:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Notebooks are stored as Jupytext percent-format `.py` files. They can be run
cell by cell in an editor, or converted to `.ipynb`:

```bash
uv run jupytext --to notebook notebooks/volatility/Volatilidad_LSTM.py
```

## Data

- Daily prices are downloaded with `yfinance` and cached in `data/`, which is
  not tracked.
- Intraday bars come from the Alpaca API. They require the `ALPACA_API_KEY`
  and `ALPACA_SECRET_KEY` environment variables, for example in a `.env`
  file, which is not tracked.
- Defaults (tickers, dates, random seed) live in `src/thesis/config.py`.

## Tests and linting

```bash
uv run pytest                    # offline tests on synthetic data
uv run pytest -m integration     # tests that need network access and real data
uv run ruff check src tests
uv run ruff format --check src tests
```

## License

[MIT](LICENSE)
