# Predicción de Volatilidad con LSTM

Este módulo entrena una red LSTM parsimoniosa para predecir la
volatilidad realizada forward del ETF ``SPY`` y la compara con el
benchmark HAR-RV (Corsi, 2009).

La pregunta central es: **¿una LSTM con features de microestructura y
estimadores de rango mejora la predicción de volatilidad respecto al
modelo HAR-RV canónico?**

---

## Estructura

```text
notebooks/volatility/
├── README.md                       ← este archivo
├── Volatilidad_LSTM.py             ← cuaderno Jupytext del experimento
├── Volatilidad_LSTM_Alpaca.py      ← variante intradía (barras configurables + HPO)
└── Volatilidad_LSTM_Descripcion.py ← figuras descriptivas del problema

src/thesis/
├── volatility.py          ← features, target, splits y secuencias
├── volatility_intraday.py ← descarga Alpaca, sesión regular y agregado diario
├── volatility_bars.py     ← barras de N minutos, features por barra y orígenes
├── volatility_hpo.py      ← optimización de hiperparámetros (Optuna)
├── volatility_models.py   ← HAR-RV, LSTM, pérdida LINEX y entrenamiento
└── volatility_evaluation.py ← métricas y backtest (sin figuras)
```

---

## Pipeline

1. **Datos**: descarga OHLCV de ``SPY`` desde 1995 con ``yfinance``.
2. **Features causales**: componentes HAR-RV, Parkinson, Garman-Klass,
   RSI, volumen relativo, rango intradía, gap y estadísticos de retornos.
3. **Target**: log-volatilidad realizada anualizada a ``H`` días.
4. **División temporal**: train (hasta 2016-01-01), validation
   (2016-2022) y test (desde 2022-01-01).
5. **Estandarización**: ``StandardScaler`` por partición para la LSTM;
   HAR-RV opera en espacio crudo.
6. **Modelos**:
   - **HAR-RV** ajustado por MCO con errores HAC (Newey-West).
   - **LSTM** con Pre-LayerNorm, conexión residual, dropout y cabeza densa.
7. **Entrenamiento**: AdamW, weight decay, scheduler ReduceLROnPlateau,
   gradient clipping y early stopping.
8. **Evaluación**: R², RMSE, MAE, Spearman, precisión direccional,
   QLIKE, Mincer-Zarnowitz y test de Diebold-Mariano.
9. **Backtest**: estrategia de vol-timing que escala por la volatilidad
   predicha inversa una señal base de momentum (signo de la media móvil de los
   retornos, con desplazamiento causal de una barra).
10. **Diagnóstico**: seis figuras independientes, dibujadas *in situ* en el
    cuaderno (pérdida, predicho vs real, series de volatilidad,
    adaptabilidad post-shock, equity del backtest y rangos), con estilo
    clásico de fondo blanco.

Las figuras se dibujan en celdas propias del cuaderno y no en
``src/thesis``, de modo que se pueden personalizar y volver a ejecutar sin
tocar las funciones generales ni repetir el entrenamiento.

---

## Funciones generales (`src/thesis`)

### `thesis.volatility`

* ``download_ohlcv(ticker, start, ...) -> pd.DataFrame``
  Descarga y valida datos OHLCV desde Yahoo Finance.

* ``compute_volatility_features(df) -> pd.DataFrame``
  Construye todas las características causales del modelo.

* ``compute_log_vol_target(df, horizon, annualize=252) -> pd.Series``
  Log-volatilidad realizada forward a ``horizon`` días.

* ``build_volatility_dataset(df, horizon) -> pd.DataFrame``
  Combina features y target y elimina ``NaN``.

* ``temporal_split(data, train_end, val_end) -> tuple[DataFrame, ...]``
  División cronológica disjunta.

* ``make_sequences(X, y, lookback) -> tuple[np.ndarray, np.ndarray]``
  Ventanas deslizantes para la LSTM.

* ``align_har_features_with_sequences(features_df, y_seq, lookback) -> pd.DataFrame``
  Alinea el benchmark HAR-RV con las secuencias de la LSTM.

* ``scale_splits(...) -> dict``
  Escala train/val/test y devuelve arrays y escaladores.

### `thesis.volatility_models`

* ``HARRVModel``
  Benchmark HAR-RV con covarianza HAC.

* ``VolatilityLSTM``
  Red LSTM con Pre-LayerNorm, residual y dropout.

* ``ExponentialAsymmetricLoss``
  Pérdida LINEX asimétrica para penalizar subestimaciones.

* ``train_lstm(model, train_loader, X_val_t, y_val_t, config, device) -> dict``
  Bucle de entrenamiento con early stopping y checkpointing.

### `thesis.volatility_evaluation`

* ``evaluate_forecasts(y_true, y_pred, label) -> dict``
  Métricas de pronóstico incluyendo Mincer-Zarnowitz.

* ``diebold_mariano_test(e1, e2, h) -> dict``
  Test de igualdad de precisión predictiva bajo MSE.

* ``run_vol_timing_backtest(ret, pred_vol, sigma_bar, cost_bps) -> dict``
  Backtest de vol-timing con señal base de momentum y costos.

* ``calculate_adaptability(y_true, y_pred, horizon, threshold) -> tuple``
  Curva Event-MAE y vida media tras shocks de volatilidad.

---

## Características implementadas

### Componentes HAR-RV

```text
RV_t^(d) = r_t^2
RV_t^(w) = (1/5) * Σ_{i=0..4} r_{t-i}^2
RV_t^(m) = (1/22) * Σ_{i=0..21} r_{t-i}^2
```

### Estimadores de rango

**Parkinson (1980)**

```text
σ_P = sqrt( rolling_mean[ log(H/L)^2 ] / (4 * log(2)) )
```

**Garman-Klass (1980)**

```text
σ_GK^2 = 0.5 * log(H/L)^2 - (2*log(2)-1) * log(C/O)^2
```

### Target

```text
y_t = log( sqrt( (252/H) * Σ_{i=1..H} r_{t+i}^2 ) )
```

Todas las features usan información hasta ``t``; el target usa
``r_{t+1}, ..., r_{t+H}``.

---

## Ejecución

Desde la raíz del repositorio:

```bash
# Instalar dependencias (incluye torch CPU, ~200 MB)
uv sync

# Con uv
uv run jupytext --to notebook notebooks/volatility/Volatilidad_LSTM.py
uv run jupyter notebook notebooks/volatility/Volatilidad_LSTM.ipynb

# O ejecutar directamente el script
uv run python notebooks/volatility/Volatilidad_LSTM.py
```

`pyproject.toml` fija `torch` al índice de wheels CPU de PyTorch
(`https://download.pytorch.org/whl/cpu`) para evitar descargar las
dependencias CUDA, que ocupan ~3 GB y no se usan en este proyecto.  El
entorno resultante reporta `torch.cuda.is_available() == False` y el
notebook entrena en CPU.

El notebook guarda los siguientes artefactos en el directorio de
trabajo actual:

| Archivo | Contenido |
| ------- | --------- |
| ``model_config.json`` | Hiperparámetros del experimento. |
| ``lstm_vol_model.pt`` | Pesos del mejor modelo LSTM. |
| ``scaler.pkl`` | Escalador de features. |
| ``target_scaler.pkl`` | Escalador del target. |
| ``metrics.csv`` | Métricas de LSTM y HAR-RV. |
| ``report.md`` | Reporte de resultados (reservado). |

Las figuras las guarda la sección de gráficos del cuaderno:

| Archivo | Contenido |
| ------- | --------- |
| ``lstm_vol_loss.png`` | Pérdida LINEX por época. |
| ``lstm_vol_predictions.png`` | Predicción LSTM frente a realidad. |
| ``lstm_vol_timeseries.png`` | Volatilidad real, LSTM y HAR-RV en el test. |
| ``lstm_vol_adaptability.png`` | Decaimiento del Event-MAE post-shock. |
| ``lstm_vol_backtest.png`` | Retorno acumulado del backtest de vol-timing. |
| ``lstm_vol_ranks.png`` | Correlación de rangos LSTM vs HAR-RV. |

---

## Variante intradía (Alpaca)

``Volatilidad_LSTM_Alpaca.py`` usa barras de **5 minutos** de **Alpaca**
(feed **SIP**, sesión regular 09:30–16:00) y las agrega a barras de
``bar_minutes`` minutos para alimentar la LSTM: desde 15 minutos hasta una
sesión completa (390, equivalente al pipeline diario).  Usa 102 features:
las 13 originales (con ventanas expresadas en sesiones) y 89 extendidas por
grupos (RV multiescala, semivarianzas, saltos, momentos realizados, rangos,
diarias, régimen, retornos, volumen, calendario y VIX).  El grupo VIX
(``^VIX``, ``^VIX9D``, ``^VIX3M`` de ``yfinance``, con un día de rezago) es
el único exógeno.  Las features se estandarizan y se proyectan sobre 20
componentes principales (PCA ajustado solo con train); la LSTM y el modelo
lineal reciben las componentes.  El HAR-RV no usa PCA.

| Ajuste | Diario | Intradía (Alpaca) |
| ------ | ------ | ----------------- |
| Fuente | Yahoo (`yfinance`), 1995-… | Alpaca (SIP, 5 min), 2015-… |
| Barra de la secuencia | 1 sesión | ``bar_minutes`` (divide 390, múltiplo de 5) |
| Historia de la secuencia | 5 sesiones | ``lookback_days`` sesiones |
| Target | RV forward a 5 sesiones | RV intradía de la sesión ``d+1`` (horizonte fijo de un día) |
| Orígenes de val/test | todas las sesiones | cierre de cada sesión |
| Suavizado | EWMA opcional | ninguno (todo crudo) |
| Predictores | 13 técnicos | 102 (incluye VIX) → PCA de 20 componentes |
| Modelos | LSTM, HAR-RV | LSTM, HAR-RV, lineal con los mismos predictores |

```bash
# Requiere credenciales en el entorno (el .env está ignorado por Git)
uv run --env-file .env python notebooks/volatility/Volatilidad_LSTM_Alpaca.py
```

Variables de entorno: ``ALPACA_API_KEY`` y ``ALPACA_SECRET_KEY``.  El feed
SIP requiere suscripción; sin acceso la descarga falla.

### Optimización de hiperparámetros

La etapa 0 (``HPO["run"] = True``) corre un estudio de Optuna sobre el
tamaño de barra, la historia de la secuencia, ``hidden``, ``dropout``,
``lr``, ``weight_decay`` y ``batch_size``.  El objetivo es la mejor LINEX de
validación; los trials malos se podan por época.  El horizonte no se
optimiza: es siempre de un día (``FORECAST_HORIZON = 1``), coherente con el
backtest, que rebalancea a diario.  Para cada trial se registra también el
*skill* frente al HAR-RV, ``1 - MSE/MSE_HAR``, de la LSTM y del modelo
lineal.  El test no interviene.  El estudio se guarda en SQLite y se
reanuda.

### Figuras y tablas de la tesis

``Volatilidad_LSTM_Alpaca_figuras.py`` reabre una corrida desde su caché
(``RUN_ID``, hoy ``2bd3b38eb07cffee``) sin reentrenar y guarda en su
``cache_dir`` lo que el cuaderno solo imprime: ``dm_pvalues.csv``,
``har_coefs.csv`` (errores estándar HAC), ``backtest_summary.csv``,
``pca_explained.csv`` y ``lag_corr.csv``.  Genera además las figuras
``lstm_vol_alpaca_{loss,cum_sqerr,lag_corr,backtest,pca_scree}.pdf``.

```bash
uv run python notebooks/volatility/Volatilidad_LSTM_Alpaca_figuras.py
```

### Caché y artefactos

| Ruta | Contenido |
| ---- | --------- |
| ``data/volatility_alpaca/raw/`` | Barras base descargadas (CSV). |
| ``data/volatility_alpaca/<fingerprint>/`` | Config, modelo, inferencia y métricas de una configuración. |
| ``data/volatility_alpaca/hpo/<fingerprint>/`` | ``hpo.db`` (Optuna) y ``hpo_trials.csv``. |
| ``figures/Volatilidad_LSTM_Alpaca/*.pdf`` | Figuras, con estilo de la tesis. |

Detalles de la implementación:

* El timestamp de Alpaca marca el **inicio** de la barra; el índice se
  convierte a hora local del mercado (``America/New_York``) sin zona
  horaria.  Las barras de pre-market y post-market se descartan.
* ``rv_bar`` / ``rv_intraday`` es la suma de ``r²`` de 5 minutos dentro de
  la barra / sesión, sin el salto overnight.  ``gap`` es el gap de apertura
  de la sesión (igual en todas sus barras) y ``rel_volume`` compara con la
  media del mismo slot intradía en 20 sesiones.
* En train cada barra es un origen (``train_stride`` para submuestrear); el
  target es la RV de las ``barras_por_sesión`` barras siguientes.  Las
  barras cuyo target cruza la frontera del split se purgan.
* El modelo lineal recibe la misma secuencia aplanada que la LSTM; ridge
  con ``alpha`` elegido en validación (0 = MCO).
* El backtest rebalancea a diario y el test de Diebold-Mariano usa
  ``h = 1`` (con horizonte de un día los errores no se solapan).
* El caché se invalida cuando cambia cualquier clave del fingerprint; los
  parámetros del backtest no entran, así que cambiarlos no reentrena.

---

## Figuras descriptivas

``Volatilidad_LSTM_Descripcion.py`` es un cuaderno paralelo que produce las
figuras de apoyo para describir el problema y el modelo en el texto de la
tesis.  No entrena la LSTM ni evalúa el modelo: sólo descarga la misma
serie que usa el experimento y la describe.

```bash
uv run python notebooks/volatility/Volatilidad_LSTM_Descripcion.py
```

| Archivo | Contenido |
| ------- | --------- |
| ``vol_desc_acf_squared_returns.png`` | Autocorrelación de los retornos cuadrados (persistencia de la volatilidad). |
| ``vol_desc_acf_returns.png`` | Autocorrelación de los retornos simples (efecto apalancamiento). |
| ``vol_desc_logprice_realized_vol.png`` | Precio logarítmico y volatilidad realizada, con las fechas de división de datos. |
| ``vol_desc_forward_vol_5d.png`` | Volatilidad hacia adelante a 5 sesiones (objetivo del modelo) frente a la causal de 20 sesiones. |

Detalles:

* La volatilidad realizada de la tercera figura es **hacia atrás** (ventana
  móvil de 20 sesiones, anualizada), por lo que no introduce look-ahead.  El
  objetivo del modelo es su versión *forward* a 5 sesiones.
* La cuarta figura muestra ese objetivo: el rolling hacia adelante de 5
  sesiones de los retornos cuadrados y su raíz cuadrada
  (``σ^H_t = sqrt(Σ_{i=1..H} r_{t+i}²)``), anualizado con el factor ``252/H``
  para compartir escala con la serie causal.  Usa información futura **por
  diseño** (es la etiqueta, no una feature) y sus últimas ``H`` observaciones
  son ``NaN`` porque no existe futuro para ellas.
* Las autocorrelaciones se calculan sobre la muestra completa: describen el
  proceso, no son una entrada del modelo.
* Las fechas de división (`train_end`, `val_end`) están replicadas en el
  ``CONFIG`` del cuaderno y deben coincidir con las de ``Volatilidad_LSTM.py``.

---

## Interpretación y precauciones

* **Look-ahead bias**: todas las features son causales.  El target es
  forward-looking por diseño y solo se usa como variable dependiente.
* **División temporal**: las particiones son estrictamente disjuntas.
  No se permite solapamiento entre train, validation y test.
* **Estandarización**: la LSTM trabaja en espacio estandarizado; las
  predicciones se invierten antes de calcular métricas.  HAR-RV se
  entrena y evalúa directamente en log-vol crudo.
* **Backtest**: ``sigma_bar`` se calcula sobre el conjunto de
  entrenamiento para evitar look-ahead.  El costo por defecto es 5 bps
  unilateral.
* **Semilla**: ``SEED=42`` se fija en ``thesis.volatility_models`` para
  reproducibilidad.
* **Dependencias**: requiere ``torch`` y ``statsmodels``.  Ver
  ``pyproject.toml``.
* **Consistencia OHLC**: ``validate_ohlcv`` reconstruye ``High``/``Low``
  para que contengan ``Open``/``Close``.  ``yfinance`` puede publicar
  barras intradía inconsistentes (el cierre de la sesión en curso antes
  que su máximo), lo que sesgaría los estimadores de Parkinson y
  Garman-Klass.

---

## Verificación rápida

```bash
# Compilar todos los módulos
python -m py_compile \
    src/thesis/volatility.py \
    src/thesis/volatility_models.py \
    src/thesis/volatility_evaluation.py \
    notebooks/volatility/Volatilidad_LSTM.py

# Tests unitarios (sintéticos, sin red)
uv run pytest tests/test_volatility.py tests/test_volatility_models.py tests/test_volatility_evaluation.py -v

# Tests de integración con datos reales (requiere red)
uv run pytest -m integration -v
```

Los tests de `tests/test_volatility_models.py` usan `pytest.importorskip`
y se omiten automáticamente si `torch` no está disponible en el entorno.

Los tests de integración están marcados con `integration` y se omiten por
defecto (`addopts = "-m 'not integration'"` en `pyproject.toml`) porque
requieren conexión a Yahoo Finance.  Entre ellos se incluye una prueba de
ausencia de *look-ahead*: se entrena el modelo, se corrompe la cola de la
serie y se comprueba que las features y las predicciones anteriores a la
corrupción son idénticas.
