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

# %% [markdown]
# # Selección de Pares vía Correlación de Pearson
#
# ## Definición
#
# La **correlación de Pearson** entre dos retornos $r_i$ y $r_j$ es:
#
# $$\rho_{ij} = \frac{\mathrm{Cov}(r_i, r_j)}
#                     {\sigma_i\, \sigma_j}$$
#
# Toma valores en $[-1, 1]$:
# - $\rho \approx 1$: movimientos altamente alineados;
# - $\rho \approx 0$: ausencia de dependencia lineal;
# - $\rho \approx -1$: movimientos opuestos.
#
# ## Limitaciones
#
# Pearson **sólo captura relaciones lineales**.  Dos activos con un
# acoplamiento monótono no lineal (por ejemplo $r_j = r_i^2$) pueden
# tener $\rho$ cercano a cero y aun así estar altamente coordinados.
# Por eso este notebook se complementa con
# [`1_PairSelectionMutualInformation.py`](./1_PairSelectionMutualInformation.py),
# que usa Información Mutua KSG para detectar dependencias no lineales.
#
# ## Flujo del notebook
#
# 1. Universo S&P 500 completo con ventana explícita y filtro de historia,
#    más el diagnóstico de cobertura del panel.
# 2. Matriz de correlación de Pearson.
# 3. Top 20 pares por correlación, filtrando emisores del mismo grupo.
# 4. Test ADF del spread de cada par sobre la historia completa, con el
#    tamaño muestral de cada par.
# 5. Clustering jerárquico de Ward sobre la distancia
#    $\sqrt{1 - \rho}$.
# 6. Evaluación de la calidad sectorial del clustering.
# 7. Visualización de matrices, composición sectorial y animación
#    rolling sobre el sub-manifold reducido.

# %%
import sys
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation

from thesis.config import (
    DATA_DIR,
    END,
    PAIR_SELECTION_MIN_HISTORY_OBS,
    START,
)
from thesis.pair_trading import (
    adf_test,
    compute_hedge_ratio,
    correlation_distance,
    evaluate_cluster_sector_alignment,
    export_pair_selection_table,
    hierarchical_clustering,
    load_asset_order,
    load_log_prices,
    prepare_pair_selection_universe,
    sector_average_matrix,
    top_pairs,
    translate_gics_sectors,
    unmapped_gics_sectors,
)
from thesis.plotting import (
    plot_cluster_sector_composition,
    plot_cluster_sector_heatmap,
    plot_cluster_sector_summary,
    plot_sector_average_heatmap,
    plot_sector_reordered_matrix,
)

#: Estilo de la tesis (155 mm, 12 pt, usetex); re-ejecutar tras editarlo.
STYLE = _ROOT / "styles" / "thesis.mplstyle"
plt.style.use(STYLE)
from thesis.plotting import instalar_year_axis
instalar_year_axis()  # años en los ejes de fecha al guardar
W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas

#: Figuras de este cuaderno: ``figures/2_PairSelectionPearson/`` en la raíz del repositorio.
FIG_DIR = _ROOT / "figures" / "2_PairSelectionPearson"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# %%
# ## Universo, ventana de análisis y retornos
#
# ``prepare_pair_selection_universe`` ejecuta la fase compartida con
# ``1_PairSelectionMutualInformation.py``: descarta los constituyentes cuyo
# ticker no se puede descargar de forma consistente (``FDXF``, ``HONA`` y
# ``VYLR``), elimina una clase de acción por emisor (ej. ``GOOGL``/``GOOG`` o
# ``FOXA``/``FOX``), construye el panel de log-retornos con
# ``load_returns_panel`` y alinea sectores y emisores.
#
# ## Por qué el panel filtra por historia antes de alinear
#
# ``load_returns_panel`` descarta primero los activos sin historia
# suficiente y **sólo después** alinea las fechas.  Sin ese orden, ``dropna``
# conserva únicamente las fechas en las que cotizan los ~500 activos a la
# vez, y basta un único emisor recién salgado a bolsa para que un rango de
# treinta años se convierta en dos meses.  Medido sobre la caché actual, la
# intersección sin filtro da 43 sesiones (2025-10-28 → 2025-12-31) en lugar
# de las ~8.300 del rango pedido.
#
# El umbral ``PAIR_SELECTION_MIN_HISTORY_OBS`` vive en ``thesis.config`` y
# fija el equilibrio entre historia y número de activos.  Con la ventana
# completa 1993-2026 sobre el universo actual:
#
# ==========  ========  ==========  =============
# mínimo      activos   sesiones    desde
# ==========  ========  ==========  =============
# 0           497       43         2025-10-28
# 1260 (~5a)  484       1 267      2020-12-11
# 5040 (~20a) 388       5 047      2005-12-06
# 7560 (~30a) 301       7 557      1995-12-18
# ==========  ========  ==========  =============
#
# El valor por defecto son veinte años: mantiene 388 activos (suficientes
# para el clustering sectorial) y veinte años de observaciones para la
# correlación.  Subir el umbral acorta la intersección; bajarlo obliga a
# usar un panel reciente o directamente inservible.
#
# El diagnóstico que devuelve el panel (sesiones, cobertura frente al
# calendario disponible, ritmo anual, historia por activo y descartes) se
# imprime para que cualquier recorte sea visible antes de interpretar los
# resultados.
universe = prepare_pair_selection_universe(
    start=START,
    end=END,
    cache_dir=DATA_DIR,
    min_history_obs=PAIR_SELECTION_MIN_HISTORY_OBS,
)

returns_full = universe.returns
issuer_map = universe.issuers
n_clusters = universe.n_sectors

#: Constituyentes excluidos del universo porque su ticker no se puede
#: descargar de forma consistente.  Se documentan en los metadatos y en las
#: notas de las tablas exportadas para que el universo sea reproducible.
TICKERS_SIN_DESCARGA = sorted(universe.excluded_undownloadable["Symbol"])

# Los sectores GICS llegan en inglés desde Wikipedia y se traducen aquí para
# que toda la salida de la tesis (métricas, figuras y tablas) esté en
# castellano.  Traducir no altera los resultados: las métricas de alineación
# sólo dependen de la partición.
sectors_en = universe.sectors
available_sectors = translate_gics_sectors(sectors_en)

sin_traducir = unmapped_gics_sectors(sectors_en)
if sin_traducir:
    print(f"⚠ Sectores GICS sin traducción CASTELLANO: {sin_traducir}")
print("Sectores GICS (traducidos):")
for sector in sorted(available_sectors.unique()):
    n_activos = int((available_sectors == sector).sum())
    print(f"  {sector}: {n_activos} activos")

# %%
# ## Correlación de Pearson sobre el universo completo
#
# ``pandas.DataFrame.corr`` calcula todas las correlaciones de forma
# vectorizada.  La diagonal queda implícita en 1; los ``NaN`` se
# descartan automáticamente par a par.
corr_matrix = returns_full.corr(method="pearson")
top_20_pairs = top_pairs(corr_matrix, n=200, issuer_map=issuer_map)

print("\nTop 20 pares por correlación de Pearson:")
for rank, (t1, t2, val) in enumerate(top_20_pairs, 1):
    print(f"{rank:>3}. {t1} - {t2} : {val:.4f}")

# %%
# ## Tabla de pares principales con sector, cluster y test de ADF
#
# Cada par lleva el sector GICS de ambos miembros.  Permite distinguir
# combinaciones intra-sectoriales (Utilities, Energy, ...) de
# combinaciones inter-sectoriales.
#
# Para cada par se toman los log-precios de las observaciones comunes a
# ambos activos mediante ``load_log_prices`` y se estima el hedge ratio por
# OLS de
# $\log A_t = \alpha + \beta \log B_t + \varepsilon_t$.  El spread
# resultante $\varepsilon_t$ es la serie sobre la que se aplica el test
# Augmented Dickey-Fuller:
#
# - ``estadistico_adf``: valores muy negativos rechazan la raíz unitaria;
# - ``p_valor_adf``: por debajo de 0.05 el spread se considera
#   estacionario;
# - ``estacionario``: bandera booleana con ese mismo criterio.
#
# El ADF se estima sobre $\log P$ y no sobre retornos: acumular los
# log-retornos con ``cumsum`` perdería el primer nivel y todas las fechas en
# las que un activo no cotizó, dando series distintas de las que produce
# ``PairTrading.py`` para un mismo par.
#
# ## Dos ventanas distintas y por qué
#
# El panel de correlación y el ADF no usan exactamente la misma muestra.  La
# correlación se estima sobre el panel alineado (intersección de fechas de
# los activos con historia suficiente), mientras que el ADF usa
# ``load_log_prices`` sobre las fechas comunes de **ese par**, que recupera
# historia adicional de los activos que no cotizaban en el periodo en que
# empezó el último superviviente del universo.
#
# La diferencia no es un descuido: la selección de candidatos necesita un
# panel común para poder clusterizar, mientras que la cointegración se
# estima mejor sobre toda la historia del par.  Ambas consultas parten de
# ``START`` y terminan en ``END``, y la del ADF **coincide con el rango de
# ``PairTrading.py`**, así que el estadístico de un mismo par es
# directamente comparable entre ambos cuadernos.  La columna
# ``n_sesiones_par`` deja explícito cuánto soporte tiene cada resultado.
#
# El objetivo del estadístico es el spread, no la correlación: dos
# activos muy correlacionados pueden tener un spread no estacionario.
SIGNIFICANCIO_ADF = 0.05

#: Inicio de la ventana del ADF: el mismo 2006-2026 que el panel y que
#: ``Spread.py``.  Con ``START`` (1993) el ADF usaría historia previa.
START_ADF = "2006-01-01"

#: Un ADF sobre menos de un año de sesiones no es interpretable.
MIN_SESIONES_ADF = 252

top_pairs_df = pd.DataFrame(
    top_20_pairs,
    columns=["ticker_a", "ticker_b", "correlacion_pearson"],
)
top_pairs_df["sector_a"] = top_pairs_df["ticker_a"].map(available_sectors)
top_pairs_df["sector_b"] = top_pairs_df["ticker_b"].map(available_sectors)


def adf_para_par(ticker_a, ticker_b):
    """Calcula el estadístico, el p-value y el tamaño muestral del par.

    Devuelve ``(np.nan, np.nan, n)`` si faltan datos, no se puede calcular
    el spread o la muestra es demasiado corta, para no interrumpir la tabla
    completa.  ``n`` es el número de sesiones comunes del par, que acota
    cuánta evidencia respalda cada estadístico.
    """
    try:
        log_precios = load_log_prices([ticker_a, ticker_b], START_ADF, END, DATA_DIR)
    except ValueError:
        return np.nan, np.nan, 0

    n = len(log_precios)
    if n < MIN_SESIONES_ADF:
        return np.nan, np.nan, n

    try:
        hedge = compute_hedge_ratio(log_precios[ticker_a], log_precios[ticker_b])
        spread = log_precios[ticker_a] - (
            hedge.alpha + hedge.beta * log_precios[ticker_b]
        )
        adf = adf_test(spread, significance=SIGNIFICANCIO_ADF)
    except (ValueError, np.linalg.LinAlgError):
        return np.nan, np.nan, n
    return adf.statistic, adf.pvalue, n


adf_stats = [
    adf_para_par(row.ticker_a, row.ticker_b)
    for row in top_pairs_df.itertuples(index=False)
]
top_pairs_df["n_sesiones_par"] = [n for _, _, n in adf_stats]
top_pairs_df["estadistico_adf"] = [s for s, _, _ in adf_stats]
top_pairs_df["p_valor_adf"] = [p for _, p, _ in adf_stats]
top_pairs_df["estacionario"] = top_pairs_df["p_valor_adf"] < SIGNIFICANCIO_ADF

print("\nTop 20 pares con sector y diagnóstico ADF del spread:")
print(top_pairs_df.to_string(index=False))
print(
    f"\nSpread estacionario al {SIGNIFICANCIO_ADF:.0%} en "
    f"{int(top_pairs_df['estacionario'].sum())} de {len(top_pairs_df)} pares."
)
print(
    f"Muestra del ADF: mediana {top_pairs_df['n_sesiones_par'].median():.0f} "
    f"sesiones, rango {top_pairs_df['n_sesiones_par'].min()}-"
    f"{top_pairs_df['n_sesiones_par'].max()}."
)

# %%
# ## Exportación de la tabla
#
# ``export_pair_selection_table`` escribe tres versiones de la tabla en
# ``outputs/tables``: el CSV con los valores sin formatear, el LaTeX listo
# para insertar en la tesis y un JSON con las condiciones de cálculo.
#
# El ``.tex`` incluye como nota las condiciones que producen la tabla:
# método, ventanas solicitada y efectiva, sesiones, ritmo anual, tamaño
# del universo, filtro de historia y cobertura.  Sin ellas la tabla sería
# irreproducible: los mismos tickers sobre otra ventana dan ADF distintos.
#
# Los valores ausentes (``NaN``) se imprimen como ``--`` y los booleanos
# como ``Sí``/``No``, con el ``Sí`` en negrita para localizar de un vistazo
# los spreads estacionarios.
#
# ## Columnas de la tabla
#
# ``COLUMNAS_TABLA`` decide qué se exporta al CSV y al LaTeX, y en qué
# orden.  Edita esta lista para recortar la tabla de la tesis sin tocar
# nada más; el DataFrame completo sigue disponible arriba.  Para una tabla
# más estrecha, por ejemplo sin las columnas del ADF:
#
# ```python
# COLUMNAS_TABLA = [
#     "rank",
#     "ticker_a", "ticker_b", "sector_a", "sector_b",
#     "correlacion_pearson", "p_valor_adf",
# ]
# ```
COLUMNAS_TABLA = [
    # "rank",
    "ticker_a",
    "ticker_b",
    "sector_a",
    "sector_b",
    "correlacion_pearson",
    # "n_sesiones_par",
    # "estadistico_adf",
    "p_valor_adf",
    "estacionario",
]

export_paths = export_pair_selection_table(
    top_pairs_df,
    universe.report,
    stem="pearson_top20",
    columns=COLUMNAS_TABLA,
    method="correlación de Pearson sobre log-retornos diarios",
    caption=(
        "Principales pares por correlación de Pearson y diagnóstico ADF "
        "de su spread"
    ),
    label="tab:pearson_top20",
    extra_metadata={
        "significancia_adf": SIGNIFICANCIO_ADF,
        "sesiones_minimas_adf": MIN_SESIONES_ADF,
        "n_sesiones_adf_mediana": float(
            top_pairs_df["n_sesiones_par"].median()
        ),
        "pares_estacionarios": int(top_pairs_df["estacionario"].sum()),
        "tickers_sin_descarga": TICKERS_SIN_DESCARGA,
    },
    notes=[
        (
            f"Test ADF sobre el spread con significancia "
            f"{SIGNIFICANCIO_ADF:.0%} y al menos {MIN_SESIONES_ADF} sesiones "
            f"por par; mediana de {top_pairs_df['n_sesiones_par'].median():.0f} "
            f"sesiones (rango {top_pairs_df['n_sesiones_par'].min()}-"
            f"{top_pairs_df['n_sesiones_par'].max()})."
        ),
        (
            f"Spread estacionario en "
            f"{int(top_pairs_df['estacionario'].sum())} de "
            f"{len(top_pairs_df)} pares."
        ),
        (
            "Activos excluidos del universo por no tener descarga "
            f"consistente: {', '.join(TICKERS_SIN_DESCARGA)}."
        ),
    ],
)
print(f"LaTeX: {export_paths['tex']}")

# %%
# ## Tabla de pares cointegrados
#
# La tabla anterior ordena los candidatos por **correlación de Pearson** y
# adjunta el diagnóstico ADF de cada uno, pero mezcla pares estacionarios con
# pares que no lo son.  Esta sección aísla los pares **cointegrados**: de los
# candidatos ya evaluados se conservan sólo aquellos cuyo spread rechaza la
# raíz unitaria, y de ellos se toman los ``TOP_N_COINTEGRADOS`` de mayor
# correlación.
#
# ## Criterio de cointegración
#
# El criterio es el **p-value del test ADF**, no el t-estadístico:
#
# $$\text{cointegrado} \iff p_{\text{ADF}} < \alpha.$$
#
# Se usa el p-value y no un umbral fijo sobre el t-stat porque el valor
# crítico del ADF depende del número de observaciones del par (a mayor
# muestra, el mismo nivel de significancia exige un t-stat más negativo) y de
# la especificación del test.  Fijar ``t < -3`` sería incomparable entre
# pares con muestras de tamaños distintos; el p-value ya tiene en cuenta
# ambos efectos.  El t-stat se conserva en la tabla como diagnóstico, porque
# es el estadístico que el test contrasta contra su valor crítico.
#
# ``SIGNIFICANCIO_ADF`` (5 % por defecto) es el único parámetro que controla
# el filtro: subirlo exige evidencia más fuerte para declarar un par
# cointegrado.
#
# ## Alcance del filtro
#
# El filtro se aplica **dentro del conjunto de candidatos ya evaluados** por
# el notebook (los pares con mayor correlación de Pearson), y no sobre el
# universo completo.  Es una decisión deliberada: el ADF requiere un test por
# par y estimarlo para los ~75.000 pares del universo completo multiplica por
# unas dos horas el tiempo de ejecución, frente a los minutos que tarda el
# panel ya calculado.  La consecuencia metodológica es explícita: la tabla
# identifica los pares **más correlacionados y cointegrados a la vez**, no una
# lista exhaustiva de todos los pares cointegrados del S&P 500.  Un par
# cointegrado cuya correlación lo situara fuera del conjunto de candidatos
# evaluados no aparece aquí.
#
# Dentro de ese conjunto, al ordenarse por correlación descendente, los
# ``TOP_N_COINTEGRADOS`` primeros son exactamente los pares cointegrados con
# mayor correlación.

#: Número de pares cointegrados que se exports.
TOP_N_COINTEGRADOS = 20

cointegrated_df = (
    top_pairs_df.loc[top_pairs_df["p_valor_adf"] < SIGNIFICANCIO_ADF]
    .sort_values("correlacion_pearson", ascending=False)
    .head(TOP_N_COINTEGRADOS)
    .reset_index(drop=True)
)

n_cointegrados = int((top_pairs_df["p_valor_adf"] < SIGNIFICANCIO_ADF).sum())
if n_cointegrados == 0:
    raise ValueError(
        f"Ninguno de los {len(top_pairs_df)} candidatos supera el filtro ADF "
        f"con p-value < {SIGNIFICANCIO_ADF:.0%}.  Baja SIGNIFICANCIO_ADF o "
        "amplía el conjunto de candidatos evaluados."
    )

print(
    f"\nTop {len(cointegrated_df)} pares cointegrados "
    f"(ADF p-value < {SIGNIFICANCIO_ADF:.0%}) por correlación de Pearson:"
)
print(cointegrated_df.to_string(index=False))
print(
    f"\nPares cointegrados en el conjunto de candidatos: "
    f"{n_cointegrados} de {len(top_pairs_df)}."
)

# %%
# ## Exportación de la tabla de pares cointegrados
#
# Se exports en el mismo formato que la tabla anterior (CSV, LaTeX y JSON),
# con su propio ``stem`` para no sobrescribirla.  La nota del ``.tex``
# documenta el criterio de cointegración, el número de candidatos evaluados
# y el tamaño muestral, que es lo que hace falta para reproducir el filtro.
#
# ## Columnas de la tabla
#
# ``COLUMNAS_TABLA_COINTEGRADOS`` fija el subconjunto y el orden de las
# columnas exportadas.  Hereda de la tabla principal las columnas de
# identificación y de correlación, y añade el diagnóstico ADF completo
# (t-stat, p-value y bandera de estacionariedad) más el soporte muestral.
COLUMNAS_TABLA_COINTEGRADOS = [
    "rank",
    "ticker_a",
    "ticker_b",
    "sector_a",
    "sector_b",
    "correlacion_pearson",
    "n_sesiones_par",
    "estadistico_adf",
    "p_valor_adf",
    "estacionario",
]

export_paths_cointegrated = export_pair_selection_table(
    cointegrated_df,
    universe.report,
    stem="pearson_cointegrated_top20",
    columns=COLUMNAS_TABLA_COINTEGRADOS,
    method=(
        f"correlación de Pearson sobre log-retornos diarios, filtrando por "
        f"cointegración (test ADF con p-value < {SIGNIFICANCIO_ADF:.0%})"
    ),
    caption=(
        "Principales pares cointegrados por correlación de Pearson "
        "(spread estacionario según ADF)"
    ),
    label="tab:pearson_cointegrated_top20",
    extra_metadata={
        "significancia_adf": SIGNIFICANCIO_ADF,
        "sesiones_minimas_adf": MIN_SESIONES_ADF,
        "candidatos_evaluados": len(top_pairs_df),
        "candidatos_cointegrados": n_cointegrados,
        "n_sesiones_adf_mediana": float(
            cointegrated_df["n_sesiones_par"].median()
        ),
        "tickers_sin_descarga": TICKERS_SIN_DESCARGA,
    },
    notes=[
        (
            f"Criterio de cointegración: p-value del test ADF "
            f"< {SIGNIFICANCIO_ADF:.0%}, sobre el spread de cada par y con "
            f"al menos {MIN_SESIONES_ADF} sesiones; mediana de "
            f"{cointegrated_df['n_sesiones_par'].median():.0f} sesiones "
            f"(rango {cointegrated_df['n_sesiones_par'].min()}-"
            f"{cointegrated_df['n_sesiones_par'].max()})."
        ),
        (
            f"Filtro aplicado a los {len(top_pairs_df)} candidatos con mayor "
            f"correlación de Pearson: {n_cointegrados} resultaron "
            f"cointegrados."
        ),
        (
            "El filtro no recorre el universo completo de pares: la tabla "
            "lista los pares más correlacionados y cointegrados a la vez, no "
            "todos los pares cointegrados del índice."
        ),
        (
            "Activos excluidos del universo por no tener descarga "
            f"consistente: {', '.join(TICKERS_SIN_DESCARGA)}."
        ),
    ],
)
print(f"LaTeX: {export_paths_cointegrated['tex']}")

# %%
# ## Clustering jerárquico de Ward con k = número de sectores
#
# Para clustering se usa la distancia ``sqrt(1 - rho)`` porque cumple
# la desigualdad triangular y estabiliza el método de Ward (que asume
# distancias euclidianas).
#
# El número de clusters se fija igual al número de sectores GICS para
# facilitar la evaluación sectorial 1-a-1.
distance_pearson = correlation_distance(corr_matrix, use_sqrt=True)
cluster_labels, leaf_order = hierarchical_clustering(
    distance_pearson, n_clusters=n_clusters,
)
labels_ordered = corr_matrix.columns[leaf_order]
corr_ordered = corr_matrix.loc[labels_ordered, labels_ordered]

clusters = pd.Series(cluster_labels, index=corr_matrix.columns, name="cluster")
print(f"\nClustering jerárquico de Ward (k = {n_clusters}):")
for cid in sorted(clusters.unique()):
    members = clusters.index[clusters == cid].tolist()
    print(f"  Cluster {cid}: {members[:10]}{'...' if len(members) > 10 else ''}")

# %%
# ## Evaluación de la calidad sectorial del clustering
#
# Métricas globales y por cluster (ver ``evaluate_cluster_sector_alignment``
# para las fórmulas de purity, entropía normalizada, HHI, ARI, AMI,
# homogeneity, completeness y V-measure).  No miden calidad
# financiera: miden cuánto se parece el clustering a la partición
# oficial del S&P 500.
report = evaluate_cluster_sector_alignment(clusters, available_sectors)

print("\nMétricas globales de alineación sectorial:")
print(f"  Purity ponderada        : {report.weighted_purity:.4f}")
print(f"  Entropía normalizada    : {report.normalized_entropy:.4f}")
print(f"  HHI medio               : {report.mean_hhi:.4f}")
print(f"  Adjusted Rand Index     : {report.ari:.4f}")
print(f"  Adjusted Mutual Info    : {report.ami:.4f}")
print(f"  Homogeneity             : {report.homogeneity:.4f}")
print(f"  Completeness            : {report.completeness:.4f}")
print(f"  V-measure               : {report.v_measure:.4f}")

print("\nMétricas por cluster:")
print(report.per_cluster.to_string())

# %%
# ## Visualización sectorial
#
# Tres vistas complementarias:
# - **Heatmap**: cuántos activos de cada sector caen en cada cluster.
# - **Composición apilada**: porcentaje del cluster ocupado por cada
#   sector.
# - **Resumen**: purity, entropía normalizada y HHI por cluster.
fig = plot_cluster_sector_heatmap(
    report.contingency,
    title=f"Sectores vs clusters (Pearson, k = {n_clusters})",
)
fig.savefig(FIG_DIR / "pearson_sp500_cluster_sector_heatmap.pdf")

fig = plot_cluster_sector_composition(
    report.contingency,
    title=f"Composición sectorial por cluster (Pearson, k = {n_clusters})",
)
fig.savefig(FIG_DIR / "pearson_sp500_cluster_sector_composition.pdf")

fig = plot_cluster_sector_summary(report.per_cluster)
fig.savefig(FIG_DIR / "pearson_sp500_cluster_sector_summary.pdf")

# %%
# ## Matriz de correlación en el orden leaf order de MI
#
# La matriz se reordena con el **leaf order** del dendrograma de
# información mutua, el mismo que usa el heatmap de
# ``1_PairSelectionMutualInformation.py``.  Así ambos heatmaps son
# comparables fila a fila: un bloque del heatmap de MI corresponde al
# mismo bloque en el de Pearson.
#
# El orden se recupera del JSON que escribe el cuaderno de MI
# (``data/pair_trading/mi/asset_order.json``), de modo que **este cuaderno
# debe ejecutarse después** de ``1_PairSelectionMutualInformation.py``.  Si
# el fichero no existe, ``load_asset_order`` falla con un mensaje que
# indica el orden de ejecución correcto.
#
# El orden se intersecta con las columnas de la matriz: si el universo
# difiere (por ejemplo, por una descarga incompleta), los tickers que no
# están en el orden de MI se descartan en lugar de quedar filas enteras de
# ``NaN``.
#
# ## Escala de color comparable con la de información mutua
#
# La escala se fija con los valores **medidos** en la matriz (``vmin`` y
# ``vmax`` reales, ignorando la diagonal ``NaN``) y la paleta es la misma
# que usa el cuaderno de información mutua.  No se transforma ningún valor:
# la correlación se dibuja tal cual, en su rango real.
#
# Eso permite comparar **visualmente** ambas matrices con el mismo criterio
# de intensidad, pero un mismo color no significa el mismo valor numérico:
# Pearson e información mutua tienen unidades distintas, y cada barra de
# color sigue labeling las suyas.  Lo comparable es el patrón de bloques,
# no la magnitud.
CMAP_COMPARABLE = "thesis_seq_rose"

mi_order = load_asset_order()
order = [t for t in mi_order if t in corr_matrix.columns]
print(f"\nOrden leaf order de MI recuperado: {len(order)} tickers")
missing = [t for t in corr_matrix.columns if t not in set(order)]
if missing:
    print(f"Tickers fuera del orden de MI (descartados): {missing}")

# La reordenación va a una copia: ``corr_matrix`` se usa después para la
# matriz sector × sector, que debe seguir viendo el universo completo.
corr_matrix_ordered = corr_matrix.reindex(index=order, columns=order)

fig = plot_sector_reordered_matrix(
    corr_matrix_ordered,
    order=order,
    cmap=CMAP_COMPARABLE,
    title="Correlación Pearson ordenada por leaf order",
    cbar_label="Correlación de Pearson",
    cluster_labels_visible = False,
    separator_color = None,
)
fig.savefig(FIG_DIR / "pearson_sp500_leaf_order_matrix.pdf")

# Versión a media columna (subfiguras de 0.49\textwidth), con el mismo cuerpo de 12 pt.
fig = plot_sector_reordered_matrix(
    corr_matrix_ordered,
    order=order,
    cmap=CMAP_COMPARABLE,
    title="Correlación Pearson ordenada por leaf order",
    cbar_label="Correlación de Pearson",
    cluster_labels_visible = False,
    separator_color = None,
    figsize=(0.49 * W, 0.46 * W),
    cbar_fraction=0.05,
)
# Barra de color a 9 pt para que quepa a media columna (ajuste in situ).
_cbar = fig.axes[-1]
_cbar.tick_params(labelsize=9)
_cbar.yaxis.label.set_size(9)
fig.savefig(FIG_DIR / "pearson_sp500_leaf_order_matrix_half.pdf")

# %%
# ## Matriz promedio sector × sector
#
# ``sector_average_matrix`` agrega la matriz de correlación de
# activos a una matriz sector × sector usando la media.  La diagonal
# mide el acoplamiento intra-sectorial promedio.
#
# Usa la misma paleta y la misma escala medida que el heatmap de la
# matriz de activos, de modo que las dos vistas son directamente
# comparables entre sí y con las del cuaderno de información mutua.
sector_corr = sector_average_matrix(corr_matrix, available_sectors, operation="mean")

fig = plot_sector_average_heatmap(
    sector_corr,
    cmap=CMAP_COMPARABLE,
    title="Correlación Pearson promedio entre sectores GICS",
    cbar_label="Correlación media",
)
fig.savefig(FIG_DIR / "pearson_sp500_sector_average_heatmap.pdf")

# %%
# ## Correlación rolling (animación) sobre el sub-manifold reducido
#
# Para visualizar la estabilidad temporal de la correlación se calcula
# una ventana móvil de ``WINDOW_SIZE`` sesiones y se avanza con
# ``STEP_SIZE`` entre fotogramas:
#
# - WINDOW_SIZE = 126 sesiones ≈ 6 meses bursátiles.
# - STEP_SIZE   = 5 sesiones   ≈ 1 semana.
#
# El orden de los activos se fija con el clustering de la ventana
# completa para que los bloques visuales no salten entre frames.
#
# **Celda desactivada**: generar el GIF (~1000 fotogramas) tarda más de
# 20 minutos.  Para regenerarlo, descomentar el bloque siguiente.
# surviving_nodes = sorted({t1 for t1, _, _ in top_20_pairs}
#                          | {t2 for _, t2, _ in top_20_pairs})
# print(f"\nSub-manifold para animación: {len(surviving_nodes)} activos")
# print(f"Tickers: {surviving_nodes}")
#
# # El sub-manifold se recorta del panel ya calculado: recargar los mismos
# # tickers volvería a alinear (y potencialmente a descargar) por duplicado.
# returns_rolling = returns_full[surviving_nodes]
# print(
#     f"Panel rolling: {len(returns_rolling)} sesiones "
#     f"({returns_rolling.index[0]:%Y-%m-%d} → "
#     f"{returns_rolling.index[-1]:%Y-%m-%d}), "
#     f"{returns_rolling.shape[1]} activos"
# )
#
# corr_static = returns_rolling.corr(method="pearson")
# distance_static = correlation_distance(corr_static, use_sqrt=True)
# _, static_order = hierarchical_clustering(distance_static, n_clusters=n_clusters)
# static_labels = corr_static.columns[static_order]
#
# WINDOW_SIZE = 126
# STEP_SIZE = 5
#
# n_frames = max(0, (len(returns_rolling) - WINDOW_SIZE) // STEP_SIZE)
# if n_frames == 0:
#     raise ValueError(
#         f"El panel tiene {len(returns_rolling)} sesiones, "
#         f"insuficientes para una ventana de {WINDOW_SIZE}. "
#         "Amplía la ventana de análisis o reduce WINDOW_SIZE."
#     )
# print(f"Fotogramas de la animación: {n_frames}")
#
# matrices, dates = [], []
# for i in range(0, len(returns_rolling) - WINDOW_SIZE, STEP_SIZE):
#     window = returns_rolling.iloc[i : i + WINDOW_SIZE]
#     rolling = window.corr(method="pearson").reindex(
#         index=static_labels, columns=static_labels,
#     )
#     matrices.append(rolling.values)
#     dates.append(window.index[-1].strftime("%Y-%m-%d"))
#
# # El GIF no va a la tesis, así que se aparta del estilo para que sea barato:
# # sin usetex (cada fotograma, con una fecha distinta en el título, compilaría
# # un documento LaTeX), sin constrained_layout (se recalcularía en cada uno de
# # los ~1000 fotogramas; basta un tight_layout inicial) y a 72 dpi.
# with plt.rc_context({"text.usetex": False, "font.family": "serif",
#                      "font.serif": ["DejaVu Serif"],
#                      "figure.constrained_layout.use": False}):
#     fig, ax = plt.subplots(figsize=(W, 0.8 * W))
#     cax = ax.imshow(matrices[0], cmap="coolwarm", interpolation="nearest",
#                     vmin=-1, vmax=1)
#     ax.set_xticks(range(len(static_labels)), static_labels, rotation=45)
#     ax.set_yticks(range(len(static_labels)), static_labels)
#     fig.colorbar(cax, label="Correlación de Pearson")
#     title = ax.set_title(
#         f"Correlación rolling ({WINDOW_SIZE} días) — {dates[0]}"
#     )
#
#
#     def update(frame_idx):
#         cax.set_data(matrices[frame_idx])
#         title.set_text(
#             f"Correlación rolling ({WINDOW_SIZE} días) — {dates[frame_idx]}"
#         )
#         return [cax, title]
#
#
#     fig.tight_layout()
#
#     ani = animation.FuncAnimation(
#         fig, update, frames=len(matrices), interval=30, blit=True,
#     )
#
#     OUTPUT_FILENAME = FIG_DIR / "pearson_sp500_rolling_correlation.gif"
#     ani.save(OUTPUT_FILENAME, writer="pillow", dpi=72)
# print(f"GIF guardado en {OUTPUT_FILENAME}")

 # %%
# ## Símbolos finales del top 20 Pearson
#
# Lista única de tickers que aparecen en el top-20.  Estos son los
# candidatos a estudiar en `PairTrading.py` para el análisis del
# spread y el modelo OU.
final_symbols = sorted({t1 for t1, _, _ in top_20_pairs}
                       | {t2 for _, t2, _ in top_20_pairs})
print(final_symbols)

# %%
# ## Símbolos finales de los pares cointegrados
#
# Los tickers de los pares que superan el filtro ADF.  Es un subconjunto
# más restrictivo del anterior: los mismos candidatos, pero con el spread
# verificado como estacionario.
cointegrated_symbols = sorted(
    set(cointegrated_df["ticker_a"]) | set(cointegrated_df["ticker_b"])
)
print(cointegrated_symbols)
# %%
# ## Configuración del experimento
#
# ``CONFIG`` reúne los parámetros que definen la selección de pares.

CONFIG: dict[str, Any] = {
    "start_date": START,
    "end_date": END,
    "min_history_obs": PAIR_SELECTION_MIN_HISTORY_OBS,
    "n_clusters": n_clusters,
    "n_candidatos": 200,
    "significancia_adf": SIGNIFICANCIO_ADF,
    "min_sesiones_adf": MIN_SESIONES_ADF,
}

# %%
# ## Métricas del experimento
#
# ``metrics_df`` recoge las magnitudes ya calculadas en las celdas
# anteriores (no se recalcula nada): los pares con mayor correlación de
# Pearson y las métricas de alineación sectorial del clustering de Ward.
#
# Las dos familias de magnitudes no comparten columnas, así que el frame va
# en formato largo: una fila por magnitud, con ``model`` como etiqueta de la
# magnitud y ``value`` como su valor.

N_TOP_PARES_METRICAS = 10

metrics_df = pd.DataFrame(
    [
        *[
            {"model": f"Pearson ({t1}–{t2})", "value": float(val)}
            for t1, t2, val in top_20_pairs[:N_TOP_PARES_METRICAS]
        ],
        {"model": "weighted_purity", "value": float(report.weighted_purity)},
        {"model": "normalized_entropy", "value": float(report.normalized_entropy)},
        {"model": "mean_hhi", "value": float(report.mean_hhi)},
        {"model": "ari", "value": float(report.ari)},
        {"model": "ami", "value": float(report.ami)},
        {"model": "v_measure", "value": float(report.v_measure)},
    ]
)

# %%

# %%
# ## Publicación de métricas en el ledger
#
# Celda final que envía las métricas disponibles al ledger estandarizado de la
# tesis.  No recalcula resultados; captura las variables del notebook.

if __name__ == "__main__":
    from thesis.results import publish

    publish(
        experiment_id="pair_trading/selection_pearson",
        payload={"config": CONFIG, "metrics_df": metrics_df},
        chapter="Pair Trading",
    )

# %%
