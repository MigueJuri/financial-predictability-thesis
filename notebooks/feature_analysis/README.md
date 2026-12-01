# Análisis de predictibilidad de características

Este módulo cuantifica la predictibilidad de distintas características de
mercado —momentum, volatilidad, distancia a la media móvil— sobre el
ETF `SPY` y un universo de ETFs sectoriales.

La pregunta central es: **¿la característica histórica
$f_t(\tau_p)$ ayuda a explicar el retorno futuro acumulado
$R_{t,\tau_f} = \log P_{t+\tau_f} - \log P_t$?**

Para responderla se estiman correlaciones (Pearson o Spearman) entre
ambas magnitudes y se visualizan en una rejilla 2D donde el eje
horizontal representa $\tau_p$ (lookback) y el vertical $\tau_f$
(lookahead).

---

## Estructura

```text
notebooks/feature_analysis/
├── README.md                          ← este archivo
├── momentum_analysis.py               ← análisis de momentum
├── volatility_analysis.py             ← análisis de volatilidad
├── momentum_volatility_analysis.py    ← momentum rescalado por volatilidad
├── moving_average_distance_analysis.py ← análisis de distancia a la MA
├── per_analysis.py                    ← análisis del PER (S&P 500)
└── sharpe_analysis.py                 ← Sharpe pasado → Sharpe futuro
```

Las utilidades comunes viven en `src/thesis/` (paquete Python del
repositorio) y se importan desde cada cuaderno. Cada análisis es un
cuaderno Jupytext (`# %%`) que puede ejecutarse celda a celda.

---

## Paquete `src/thesis`

```text
src/thesis/
├── __init__.py        ← exporta los símbolos más frecuentes
├── config.py          ← constantes globales (fechas, ticker, directorios, estilo)
├── market_data.py     ← descarga de precios y caché CSV
├── timeseries.py      ─ retornos, ventanas móviles (fijas/exponenciales)
├── features.py        ─ características y targets específicos
├── correlation.py     ─ estimadores de correlación (temporal y cross-sectional)
├── plotting.py        ─ visualizaciones reutilizables
└── event_labeling.py  ─ etiquetado de eventos y triple barrera
```

La manera recomendada de usarlo desde un notebook situado en
`notebooks/feature_analysis/` es añadir `src/` al path e importar los
módulos que se necesiten:

```python
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]  # raíz del repositorio
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis.config import DATA_DIR, END, START, TICKER, TRADING_DAYS
from thesis.market_data import load_single_price
from thesis.correlation import compute_correlation_matrix
from thesis.plotting import plot_correlation_matrix
```

## Datos

Los precios se descargan con `yfinance` y se persisten como CSV en la
carpeta `data/` del directorio principal del proyecto. La ruta se
resuelve a partir de la ubicación de `src/thesis/config.py`, por lo que
es independiente del directorio de trabajo.

| Variable    | Valor por defecto | Significado                          |
| ----------- | ----------------- | ------------------------------------ |
| `TICKER`    | `"SPY"`           | Activo principal.                    |
| `START`     | `"1993-01-01"`    | Inicio de la serie.                  |
| `END`       | `"2026-01-01"`    | Fin de la serie.                     |
| `TRADING_DAYS` | `252`          | Factor de anualización.              |
| `DATA_DIR`  | `<proyecto>/data` | Carpeta de caché de precios.         |

Para apuntar a otra carpeta de datos se puede exportar la variable de
entorno `THESIS_DATA_DIR` antes de ejecutar el cuaderno.

---

## Funciones generales (`functions.py`)

### Carga y series

Estas funciones se encuentran ahora en `src/thesis/`:

* `thesis.market_data.load_single_price(ticker, start, end, cache_dir, refresh) -> pd.Series`
  Precio de cierre ajustado con caché CSV local.
* `thesis.market_data.load_multiple_prices(tickers, ...) -> pd.DataFrame`
  Descarga varios tickers, persiste cada CSV y devuelve un frame
  combinado por fecha.
* `thesis.timeseries.log_returns(price)` y `thesis.timeseries.simple_returns(price)`
  Retornos diarios (logarítmico y simple) sin el primer valor.
* `thesis.timeseries.rolling_forward_window(series, window)`
  Suma de los próximos `window` valores, anclada en `t`.

### Ventanas: `thesis.timeseries.apply_window`

`apply_window(series, window, operation, window_type="fixed",
ewm_adjust=False, min_periods=None)` (en `src/thesis/timeseries.py`)
unifica el cálculo de reducciones sobre ventanas fijas o exponenciales:

| `window_type` | Implementación                  | Operaciones admitidas                  | Callables |
| ------------- | ------------------------------- | -------------------------------------- | --------- |
| `"fixed"`     | `series.rolling(window).<op>()` | cualquier método de `rolling`          | sí        |
| `"exponential"` | `series.ewm(span=window, adjust=...).<op>()` | `mean`, `std`, `var` | no        |

`ewm_adjust=False` usa la forma recursiva
$y_t = (1-\alpha) y_{t-1} + \alpha x_t$, que es la única que admite
actualizaciones incrementales sin recalcular la historia completa.

### Estimadores

* `thesis.correlation.compute_correlation_matrix(feature_series, target_series, ...)`
  Matriz de correlación $\tau_p \times \tau_f$.

  * `feature_op` define la operación móvil sobre la característica.
  * `feature_window_type` elige entre ventana fija o exponencial.
  * `feature_transform` permite combinar la salida de la ventana con
    la serie base (p. ej. `lambda w, s: s - w` para
    `s - MA(s)`).
  * El **target siempre es el retorno futuro acumulado** sobre el
    lookahead (`log_returns.rolling(τ_f).sum().shift(-τ_f)`), nunca
    una media exponencial.

* `thesis.correlation.compute_cross_sectional_correlation(log_returns_df, windows,
  feature_df=None, ...)`
  Análogo al anterior, pero aplicado a un universo de activos.
  `feature_df` permite calcular la característica sobre precios
  mientras el target se construye sobre retornos.  `target_df`
  selecciona la fuente del objetivo (por defecto `log_returns_df`);
  pasar `target_transform` lo redefine por completo, lo que permite
  objetivos relativos que dependen del propio lookback (ver
  `thesis.features.future_distance_to_moving_average`).

* `compute_correlation_matrix(...)` y `compute_cross_sectional_correlation(...)`
  aceptan `target_transform(series, tau_p, tau_f, **kwargs)` para
  redefinir el target cuando depende de ambas ventanas (por ejemplo,
  `log P_{t+τ_f} - MA_t(τ_p)`, la distancia futura a la media móvil
  histórica).  Sin él, el objetivo por defecto es el retorno futuro
  acumulado sobre `τ_f` (`target_op='sum'`).  `target_window_type`
  y `target_ewm_adjust` se reenvían al callable.

* `thesis.features.future_distance_to_moving_average(series, tau_p, tau_f,
  window_type='fixed', ewm_adjust=False)` calcula
  `log P_{t+τ_f} - MA_τ_p(log P)_t`, donde la media se construye
  exclusivamente con información disponible en `t` (sin lookahead
  bias).  Pensado para combinarse con `target_transform` en el
  análisis de distancia a la MA, donde tanto la característica como
  el target se miden en términos relativos a la misma media
  histórica para que sean comparables entre regímenes de precios.

* `thesis.features.volatility_scaled_return(returns, window, sigma_floor=1e-12,
  ddof=1)` devuelve la serie `suma(retornos pasados) / std(retornos
  pasados)`.  Los retornos se desplazan un día para no incluir `r_t`.
  `sigma_floor` evita divisiones por cero.

* `thesis.features.future_return_over_past_volatility(returns, tau_p, tau_f,
  sigma_floor=1e-12, ddof=1)` calcula
  `suma(retornos futuros) / std(retornos pasados de τ_p)`, donde la
  volatilidad pasada se calcula sin usar información futura.

* `thesis.features.make_scaled_return_op(sigma_floor=1e-12, ddof=1)` devuelve un
  callable pensado para usar como `feature_op` en ventanas fijas:
  recibe una ventana de retornos y devuelve `sum / std`.

* `thesis.features.past_sharpe_ratio(returns, window, periods_per_year=252,
  sigma_floor=1e-12, ddof=1)` devuelve el Sharpe realizado anualizado
  `√252 · mean / std` sobre `r_{t-w..t-1}` (excluye `r_t`).

* `thesis.features.future_sharpe_ratio(returns, tau_p, tau_f, ...)` devuelve
  el Sharpe realizado anualizado sobre `r_{t+1..t+τ_f}`.  Ignora `tau_p`;
  su firma permite usarlo como `target_transform`.

### Etiquetado de eventos (triple barrera)

En `src/thesis/event_labeling.py`:

* `get_ewma_crossover_events(close, fast_span, slow_span, burn_in)`
  Detecta cruces entre dos EWMA y devuelve un DataFrame con la señal
  (+1 alcista, -1 bajista).
* `ewma_volatility_target(returns, span, min_target)`
  Calcula la volatilidad EWM diaria para usar como target de barrera.
* `add_vertical_barrier(t_events, close_index, num_bars)`
  Crea barreras verticales a ``num_bars`` barras de cada evento.
* `apply_barriers(close, events, pt_sl)`
  Encuentra el primer toque de profit-take y stop-loss para cada evento.
* `get_events(close, t_events, pt_sl, trgt, min_ret, t1, side)`
  Construye la tabla completa de eventos triple barrera con etiqueta
  (+1 PT, -1 SL, 0 vertical).
* `compute_overlap_weights(labeled)`
  Pesos de solapamiento entre ventanas de eventos (AFML §4.3).

### Visualización

Todas en `src/thesis/plotting.py`:

* `plot_correlation_matrix(matrix, lookbacks, lookaheads, ...)`
  Heatmap con ticks en fracciones de año.
* `plot_scatter_grid(feature_by_window, target_by_window, ...)`
  Grilla de scatter feature × target para todas las combinaciones de
  ventanas.  Por defecto cada punto se colorea por fecha (mismo
  `cmap` y colorbar compartida en toda la rejilla); pasar
  `color_by_date=False` para volver al coloreado uniforme.
* `plot_feature_boxplots(feature, target, n_quantiles=5, x_axis="quantiles", show_cumulative=False, ...)`
  Boxplot del target agrupado por la característica.  `x_axis`
  selecciona la discretización del eje X: `"quantiles"` (cuantiles
  clásicos con etiquetas `Q1..Qn`, mismo número de observaciones por
  grupo, vía `pd.qcut`) o `"bins"` (intervalos de igual anchura sobre
  el rango del feature, vía `pd.cut`, con la etiqueta de cada grupo
  mostrando el valor medio del intervalo con hasta dos cifras
  significativas).  En ambos casos `n_quantiles` controla el número
  de grupos.  Si `show_cumulative=True`, añade debajo del boxplot la
  ECDF del feature para inspeccionar la frecuencia de los valores
  (la ECDF usa los valores crudos, no las etiquetas de los grupos).
  En ese caso la etiqueta del eje X aparece una sola vez, entre el
  boxplot y la ECDF, y los tick labels del boxplot quedan ocultos
  para no duplicar información.  Devuelve la correlación de Pearson
  sobre la muestra conjunta si `return_correlation=True`.
* `plot_cross_sectional_curves(corr_matrix, avg_corr, ...)`
  Curvas por activo con promedio cross-sectional. Usa
  `marker="o"` para que el caso de una sola ventana no quede en
  blanco.

---

## Características implementadas

### Momentum

```text
momentum_t(τ_p) = Σ_{k=1..τ_p}  r_{t-k+1}
```

donde $r = \log(P_t / P_{t-1})$ es el retorno logarítmico diario.

* Característica: `feature_op="sum"`.
* Eje $\tau_p$: ventana de lookback del momentum.
* Análisis: `momentum_analysis.py`.

### Volatilidad

```text
volatility_t(τ_p) = std( r_{t-τ_p+1..t} )
```

* Característica: `feature_op="std"`.
* Eje $\tau_p$: ventana de lookback de la desviación estándar móvil.
* Análisis: `volatility_analysis.py`.

### Distancia a la media móvil

```text
distance_t(τ_p) = log P_t − mean_window(log P, τ_p)
```

`mean_window` puede ser una **media simple fija** (SMA) o una **media
exponencial** (EMA). El cambio se controla con la constante
`WINDOW_TYPE` al inicio del cuaderno:

```python
WINDOW_TYPE = "fixed"        # o "exponential"
```

* Característica: `feature_op="mean"`,
  `feature_transform=lambda w, s: s - w`.
* Eje $\tau_p$: ventana de la media móvil.
* Análisis: `moving_average_distance_analysis.py`.

### Momentum rescalado por volatilidad

```text
f_t(τ_p) = ( Σ_{k=1..τ_p} r_{t-k} ) / std( r_{t-τ_p..t-1} )

y_t(τ_p, τ_f) = ( Σ_{k=1..τ_f} r_{t+k} ) / std( r_{t-τ_p+1..t-1} )
```

Característica tipo Sharpe Ratio: el retorno acumulado pasado se divide
por su propia volatilidad para hacer comparables regímenes con
distinta dispersión.  El target usa la **misma** volatilidad pasada
para mantener la consistencia y evitar lookahead bias.  Tanto el
numerador como el denominador usan información disponible en `t-1`,
de modo que toda la fórmula está anclada a `t`.

* Característica: `feature_op=make_scaled_return_op(...)` aplicada
  sobre `log_ret.shift(1)`.
* Target: `target_transform=future_return_over_past_volatility(...)`
  sobre `log_ret`.
* Eje $\tau_p$: ventana de lookback (volatilidad y momentum).
* Eje $\tau_f$: ventana del retorno futuro.
* Análisis: `momentum_volatility_analysis.py`.

### Sharpe ratio pasado → Sharpe ratio futuro

```text
S^p_t(τ_p) = √252 · mean( r_{t-τ_p..t-1} ) / std( r_{t-τ_p..t-1} )

S^f_t(τ_f) = √252 · mean( r_{t+1..t+τ_f} ) / std( r_{t+1..t+τ_f} )
```

Mide la persistencia del Sharpe realizado: a diferencia del momentum
rescalado, el target usa su **propia** volatilidad futura.  Ambas
ventanas son disjuntas y excluyen `r_t`.

* Característica: `feature_op=make_scaled_return_op(...)` sobre
  `log_ret.shift(1)`.  Como `sum / std = τ_p · mean / std` y el factor es
  constante por columna, la Pearson coincide con la de $S^p_t$.
* Target: `target_transform=future_sharpe_ratio`.
* Análisis: `sharpe_analysis.py`.

### PER (price/earnings ratio del S&P 500)

El PER **no** es una característica *windowed*: no hay eje $\tau_p$ de
lookback.  Es un **nivel puntual** en $t$, disponible mensualmente
(`data/sp500_pe_mensual.csv`, 1871–2026) y propagado al calendario de
sesiones con *forward fill*:

```text
PER_t = último valor mensual conocido en t
```

* Target: $F_t(\tau_f) = \log P_{t+\tau_f} - \log P_{t+1}$ con
  $\tau_f > 21$ sesiones (2, 3, 6, 12, 24 y 36 meses).
* Variantes de la característica: nivel (`pe_daily`), nivel con un día de
  retraso (`pe_daily_shifted = pe_daily.shift(1)`), logaritmo del nivel
  (`log_pe_daily`), logaritmo con retraso (`log_pe_daily_shifted`),
  *earnings yield* `1 / PER` y retraso real de un mes
  (`pe.shift(1).reindex(..., method="ffill")`), que es la variante
  conservadora si el CSV está fechado "as-of" (valor de fin de mes
  publicado el día 1 del mes siguiente).
* Se reportan Pearson y Spearman, con dos comprobaciones de robustez:
  submuestreo con paso $\tau_f$ (bloques de retorno futuro no
  solapados) y muestreo mensual (una observación por mes, que elimina
  los empates de rango del *forward fill*).
* Análisis: `per_analysis.py`.

---

## Matriz de correlación

La rejilla tiene:

* **Eje horizontal** ($\tau_p$): ventana con la que se calcula la
  característica histórica.
* **Eje vertical** ($\tau_f$): horizonte del retorno futuro
  acumulado que se intenta predecir.

El target es siempre:

```python
log_returns.rolling(τ_f).sum().shift(-τ_f)
```

no una media exponencial. Esta convención se mantiene para que todas
las características (momentum, volatilidad, distancia a la MA) sean
directamente comparables.

Por defecto se usa Spearman (rangos) porque es robusto a outliers y
monótono, lo que importa cuando la característica no se relaciona
linealmente con el retorno futuro.

---

## Análisis cross-sectional

`compute_cross_sectional_correlation` produce una matriz de tamaño
`(len(windows), n_assets)` con la correlación por activo y horizonte,
más el promedio cross-sectional.

Para la distancia a la MA, la característica se calcula sobre
`log_price_df` (precios) y el target sobre `log_ret_df` (retornos
logarítmicos):

```python
cross_corr, avg_corr = compute_cross_sectional_correlation(
    log_ret_df, lags,
    feature_df=log_price_df,
    feature_op="mean",
    feature_window_type=WINDOW_TYPE,
    feature_transform=lambda w, s: s - w,
    target_op="sum",
    correlation="pearson", min_valid_n=50,
    overlap=False, shift_lookahead_by_lookback=True,
)
```

`shift_lookahead_by_lookback=True` coloca el inicio del lookahead
inmediatamente después del final del lookback, de modo que el
intervalo total cubierto por la celda $(\tau_p, \tau_f)$ es
$\tau = \tau_p + \tau_f$.

---

## Ejemplos de uso

### Cambiar la característica distancia a SMA / EMA

Editar la primera celda de `moving_average_distance_analysis.py`:

```python
WINDOW_TYPE = "exponential"   # o "fixed"
```

No es necesario tocar el resto: el callable `subtract_from_log_price`
y los gráficos se actualizan automáticamente.

### Calcular la matriz manualmente

```python
from thesis.market_data import load_single_price
from thesis.timeseries import log_returns
from thesis.correlation import compute_correlation_matrix
from thesis.plotting import plot_correlation_matrix

price = load_single_price("SPY")
log_price = np.log(price)
log_ret = log_returns(price)

m, lb, lf = compute_correlation_matrix(
    log_price, log_ret,
    max_lookback=504, max_lookahead=504, steps=150,
    feature_op="mean",
    feature_window_type="exponential",
    feature_transform=lambda w, s: s - w,
    target_op="sum", correlation="spearman",
)
plot_correlation_matrix(m, lb, lf)
```

### Actualización incremental (ventana exponencial)

Con `feature_window_type="exponential"` y `ewm_adjust=False`, la
característica se puede actualizar al recibir un nuevo precio sin
recalcular toda la historia:

```python
y_t = (1 - alpha) * y_{t-1} + alpha * x_t
alpha = 2 / (1 + span)
```

Esto es especialmente útil en pipelines online o en producción, donde
llega un dato a la vez.

---

## Interpretación y precauciones

* **Signo**: una correlación positiva en la celda $(\tau_p, \tau_f)$
  sugiere que la característica en `t` anticipa el signo del retorno
  futuro. La magnitud absoluta mide fuerza, no rentabilidad
  esperable: en la práctica hay spreads, comisiones y riesgos de
  cola.
* **Escalas distintas**: la distancia a la MA es adimensional
  (log-precio), el momentum también (log-retorno acumulado) y la
  volatilidad es desviación estándar de log-retornos. Las
  correlaciones siguen siendo comparables entre características
  porque están acotadas en $[-1, 1]$.
* **Solapamiento de ventanas**: en `compute_correlation_matrix` se
  ofrece `overlap=False` para thin-ear la muestra con paso
  `min(τ_p, τ_f)` y reducir la autocorrelación inducida por las
  ventanas móviles.
* **Valores faltantes**: las primeras $\tau_p$ observaciones de la
  característica y las últimas $\tau_f$ del target son NaN; las
  celdas con menos de `min_valid` (3) o `min_valid_n` (50) muestras
  se devuelven como `NaN` en la matriz.
* **Ventanas exponenciales y callables**: pandas no admite callables
  en `Series.ewm.agg`. Por eso `apply_window` rechaza esa
  combinación y la distancia a la MA se construye con
  `feature_op="mean"` + `feature_transform` en lugar de un callable
  que devuelva `s - mean(s)`.
* **Backtest vs predictibilidad**: una correlación distinta de cero
  en la muestra no implica una oportunidad rentable: los
  coeficientes pueden no ser estables, el spread puede superar el
  edge y la inferencia múltiple (cientos de celdas) requiere
  corrección por tests múltiples.

---

## Verificación rápida

```bash
# Compilar todos los módulos
python -m py_compile \
    src/thesis/config.py \
    src/thesis/market_data.py \
    src/thesis/timeseries.py \
    src/thesis/features.py \
    src/thesis/correlation.py \
    src/thesis/plotting.py \
    src/thesis/event_labeling.py \
    notebooks/feature_analysis/momentum_analysis.py \
    notebooks/feature_analysis/volatility_analysis.py \
    notebooks/feature_analysis/momentum_volatility_analysis.py \
    notebooks/feature_analysis/moving_average_distance_analysis.py \
    notebooks/feature_analysis/per_analysis.py \
    notebooks/feature_analysis/sharpe_analysis.py \
    notebooks/trend_following_strategy/Trend_Following_Strategy_v2.py

# Smoke test aislado (no descarga datos)
python - <<'PY'
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
from thesis.timeseries import apply_window
from thesis.correlation import compute_correlation_matrix

rng = np.random.default_rng(0)
price = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.01, 2000))))
log_price = np.log(price)
log_ret_aligned = log_price - np.log(price.shift(1))

# Distancia con ventana fija
m, _, _ = compute_correlation_matrix(
    log_price, log_ret_aligned,
    max_lookback=200, max_lookahead=200, steps=20,
    feature_op="mean", feature_window_type="fixed",
    feature_transform=lambda w, s: s - w,
    target_op="sum", correlation="spearman",
)
print("fixed finite cells:", int(np.isfinite(m).sum()))

# Distancia con ventana exponencial
m_exp, _, _ = compute_correlation_matrix(
    log_price, log_ret_aligned,
    max_lookback=200, max_lookahead=200, steps=20,
    feature_op="mean", feature_window_type="exponential",
    feature_transform=lambda w, s: s - w,
    target_op="sum", correlation="spearman",
)
print("exp finite cells:", int(np.isfinite(m_exp).sum()))
PY
```