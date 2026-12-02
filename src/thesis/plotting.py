"""Funciones de visualización reutilizables para análisis de características."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from mpl_toolkits.axes_grid1 import make_axes_locatable

from thesis import palette as pal
from thesis.config import TRADING_DAYS


# =============================================================================
# Utilidades de ejes / ticks
# =============================================================================


def _year_ticks(
    windows: Sequence[int],
    trading_days: int = TRADING_DAYS,
    ticks_per_year: int = 4,
) -> Tuple[List[float], List[str]]:
    """Posiciones (centro de celda) y etiquetas en fracciones de año."""
    windows = np.asarray(windows)
    n_fractions = int(np.floor(windows[-1] / trading_days * ticks_per_year))
    fractions = np.arange(n_fractions + 1) / ticks_per_year

    positions, labels, used = [], [], set()
    for frac in fractions:
        j = 0 if frac == 0 else int(np.argmin(np.abs(windows - frac * trading_days)))
        if j in used:
            continue
        used.add(j)
        positions.append(j + 0.5)
        labels.append(f"{frac:.2f}")

    return positions, labels


def _figsize(
    figsize: tuple[float, float] | None, ratio: float | None = None
) -> tuple[float, float] | None:
    """Tamaño explícito o, si es ``None``, ancho del estilo activo × ``ratio``.

    Con ``ratio=None`` devuelve ``None`` y matplotlib usa ``figure.figsize``.
    El ancho se lee de ``rcParams`` en cada llamada, de modo que sigue al
    estilo cargado (``styles/thesis.mplstyle``: 155 mm = ``\\textwidth``).
    """
    if figsize is not None or ratio is None:
        return figsize
    width = plt.rcParams["figure.figsize"][0]
    return (width, ratio * width)


_YEAR_BASES = (1, 2, 5, 10, 20)
_INCHES_PER_YEAR_LABEL = 0.8  # "2024" a 12 pt ocupa ~0.4 in; el resto es aire



def _ejes(ax: plt.Axes | None, figsize) -> tuple[plt.Figure, plt.Axes]:
    """Figura y eje nuevos, o los de ``ax`` si se pasa uno."""
    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def _ejes_multi(axes, n: int, *args, **kwargs) -> tuple[plt.Figure, np.ndarray]:
    """Como :func:`plt.subplots`, salvo que se pasen ``n`` ejes ya creados."""
    if axes is None:
        return plt.subplots(*args, **kwargs)
    axes = np.asarray(axes, dtype=object).ravel()
    if axes.size != n:
        raise ValueError(f"se esperaban {n} ejes, se recibieron {axes.size}")
    return axes[0].figure, axes


def _aplicar_gids(gids: dict[str, str] | None, **artistas) -> None:
    """Asigna ``gid`` (id del grupo en el SVG) a los artistas pedidos en ``gids``.

    Cada clave de ``gids`` nombra un artista (o una lista de artistas) de la
    función; las claves desconocidas se ignoran.  Una lista de varios
    artistas recibe ``<gid>-0``, ``<gid>-1``, … para que los ids no se
    repitan.  La defensa usa estos ids para animar las figuras por pasos.
    """
    if not gids:
        return
    for clave, gid in gids.items():
        artista = artistas.get(clave)
        if artista is None:
            continue
        if isinstance(artista, (list, tuple)):
            items = [a for a in artista if a is not None]
            if len(items) == 1:
                items[0].set_gid(gid)
            else:
                for i, a in enumerate(items):
                    a.set_gid(f"{gid}-{i}")
        else:
            artista.set_gid(gid)


def _gids_paneles(gids: dict[str, str] | None, axes) -> None:
    """``gids`` con claves ``panel0``, ``panel1``, … sobre los ejes de la figura."""
    _aplicar_gids(gids, **{f"panel{i}": a for i, a in enumerate(np.ravel(axes))})

def year_axis(ax: plt.Axes, min_years: float = 2.5) -> bool:
    """Eje x de fechas con una marca por año (``%Y``), sin solaparse.

    Elige el paso en años (1, 2, 5, 10 o 20) más chico con el que las
    etiquetas entran en el ancho del eje, las deja sin rotar y elimina las
    marcas secundarias.  No toca ejes que no son de fechas ni tramos de
    menos de ``min_years`` años (ahí el año solo no distingue las marcas).
    Devuelve ``True`` si modificó el eje.
    """
    axis = ax.xaxis
    is_date = isinstance(axis.get_major_locator(), mdates.DateLocator) or isinstance(
        axis.get_major_formatter(), mdates.DateFormatter
    )
    if not is_date:
        return False
    lo, hi = ax.get_xlim()
    span_years = abs(hi - lo) / 365.25
    if span_years < min_years:
        return False

    width_in = ax.get_position().width * ax.figure.get_figwidth()
    max_labels = max(2, int(width_in / _INCHES_PER_YEAR_LABEL))
    base = next((b for b in _YEAR_BASES if span_years / b <= max_labels), _YEAR_BASES[-1])

    axis.set_major_locator(mdates.YearLocator(base=base))
    axis.set_major_formatter(mdates.DateFormatter("%Y"))
    axis.set_minor_locator(plt.NullLocator())
    ax.tick_params(axis="x", which="both", labelrotation=0)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("center")
    ax.set_xlim(lo, hi)
    return True


def instalar_year_axis() -> None:
    """Aplica :func:`year_axis` a toda figura justo antes de guardarla.

    Reemplaza ``Figure.savefig`` por una versión que llama a :func:`year_axis`
    sobre cada eje antes de guardar, para que las figuras de la tesis
    compartan el eje de fechas sin repetir el código.  Es opt-in: importar
    :mod:`thesis` no la activa; la llaman los cuadernos en su celda de setup.
    Es idempotente; :func:`desinstalar_year_axis` la deshace.
    """
    from matplotlib.figure import Figure

    if getattr(Figure.savefig, "_thesis_year_axes", False):
        return
    original = Figure.savefig

    def savefig(self, *args, **kwargs):
        for ax in self.axes:
            year_axis(ax)
        return original(self, *args, **kwargs)

    savefig._thesis_year_axes = True  # type: ignore[attr-defined]
    savefig._thesis_original = original  # type: ignore[attr-defined]
    savefig.__doc__ = original.__doc__
    Figure.savefig = savefig  # type: ignore[method-assign]


def desinstalar_year_axis() -> None:
    """Restaura el ``Figure.savefig`` original (deshace :func:`instalar_year_axis`)."""
    from matplotlib.figure import Figure

    original = getattr(Figure.savefig, "_thesis_original", None)
    if original is not None:
        Figure.savefig = original  # type: ignore[method-assign]


# =============================================================================
# Visualización
# =============================================================================


def plot_correlation_matrix(
    corr_matrix: np.ndarray,
    lookbacks: Sequence[int],
    lookaheads: Sequence[int],
    title: str = "Rank Correlation by Lag",
    xlabel: str = r"$\tau_p$ (años)",
    ylabel: str = r"$\tau_f$ (años)",
    trading_days: int = TRADING_DAYS,
    ticks_per_year: int = 4,
    cbar_label: str = "Correlación",
    cmap: str = "thesis_div",
    figsize: tuple[float, float] | None = None,
    mark_cell: tuple[int, int] | None = None,
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Heatmap de la matriz de correlación con ticks en fracciones de año.

    ``mark_cell=(tau_p, tau_f)`` encuadra la celda de la malla más cercana a
    esas ventanas (en días), p. ej. la celda fija con la que se informan los
    predictores en el texto.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``matriz``, ``celda``.
    """
    propio = ax is None
    fig, ax = _ejes(ax, figsize)
    sns.heatmap(
        corr_matrix, cmap=cmap, center=0, cbar_kws={"label": cbar_label}, ax=ax
    )
    # La matriz se dibuja cuadrada (no la figura): sin esto el heatmap se
    # estira hasta llenar el ancho de texto.
    ax.set_box_aspect(1)
    ax.grid(False)  # la rejilla del estilo se dibujaría sobre las celdas
    # Solo la malla se rasteriza (a ``savefig.dpi``): como polígonos
    # vectoriales, los visores dibujan costuras blancas entre celdas.  Ejes y
    # texto siguen siendo vectoriales.
    ax.collections[0].set_rasterized(True)

    xticks, xlabels = _year_ticks(lookbacks, trading_days, ticks_per_year)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, rotation=45)

    yticks, ylabels = _year_ticks(lookaheads, trading_days, ticks_per_year)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, rotation=0)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if mark_cell is not None:
        ix = int(np.argmin(np.abs(np.asarray(lookbacks) - mark_cell[0])))
        iy = int(np.argmin(np.abs(np.asarray(lookaheads) - mark_cell[1])))
        celda = ax.add_patch(
            plt.Rectangle((ix, iy), 1, 1, fill=False, edgecolor="black", linewidth=1.5)
        )
    else:
        celda = None
    ax.invert_yaxis()
    if propio:
        _center_square_heatmap(fig, ax)
    _aplicar_gids(gids, matriz=ax.collections[0], celda=celda)
    return fig


def _center_square_heatmap(fig: plt.Figure, ax: plt.Axes, gap: float = 0.015) -> None:
    """Pega la colorbar a la matriz cuadrada y centra el bloque en la figura.

    Con ``set_box_aspect(1)`` el eje queda más angosto que el espacio que le
    reserva ``constrained_layout``, y la colorbar (a la derecha del espacio
    reservado) deja el conjunto corrido del centro.  Se fija el layout, se
    acerca la colorbar y se desplaza todo el bloque (rótulos incluidos) para
    que su centro coincida con el de la figura.
    """
    fig.canvas.draw()  # resuelve constrained_layout y fija las posiciones
    cax = next(a for a in fig.axes if a is not ax)
    fig.set_layout_engine("none")

    pos, cpos = ax.get_position(), cax.get_position()
    cax.set_position([pos.x1 + gap, cpos.y0, cpos.width, cpos.height])

    renderer = fig.canvas.get_renderer()
    fig_w = fig.bbox.width
    x0 = min(a.get_tightbbox(renderer).x0 for a in (ax, cax)) / fig_w
    x1 = max(a.get_tightbbox(renderer).x1 for a in (ax, cax)) / fig_w
    dx = 0.5 - (x0 + x1) / 2
    for a in (ax, cax):
        p = a.get_position()
        a.set_position([p.x0 + dx, p.y0, p.width, p.height])


def plot_scatter_grid(
    feature_by_window: Dict[int, pd.Series],
    target_by_window: Dict[int, pd.Series],
    feature_label: str = "Feature",
    target_label: str = "Target",
    feature_format: Callable[[int], str] = str,
    target_format: Callable[[int], str] = str,
    figsize: Tuple[float, float] | None = None,
    scatter_kwargs: Optional[dict] = None,
    color_by_date: bool = True,
    cmap: str = "thesis_time",
    date_format: str = "%Y",
    alpha: float = 0.6,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Grilla de scatter feature × target para todas las combinaciones de ventanas.

    ``feature_by_window`` y ``target_by_window`` deben compartir índices (o,
    al menos, solapar en sus fechas).  Las claves determinan los rótulos de
    cada eje.

    Si ``color_by_date`` es ``True`` (por defecto), cada punto se colorea
    según su fecha con el ``cmap`` indicado y se añade una colorbar
    compartida por toda la rejilla con marcas formateadas con
    ``date_format`` (por defecto sólo el año).  El rango de colores se
    computa una vez sobre la unión de fechas válidas de todos los
    paneles, de modo que paneles distintos comparten escala.
    ``scatter_kwargs`` puede ajustar el resto de propiedades del scatter
    (``s``, ``alpha``, ...); ``c``, ``cmap``, ``vmin`` y ``vmax`` los
    gestiona siempre la función.

    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    (orden de filas).
    """
    base_kwargs = {"s": 2, "alpha": 0.6, "rasterized": True}
    extra_kwargs = {
        k: v
        for k, v in (scatter_kwargs or {}).items()
        if k not in {"c", "cmap", "vmin", "vmax"}
    }
    kwargs = {**base_kwargs, **extra_kwargs}
    feature_windows = list(feature_by_window.keys())
    target_windows = list(target_by_window.keys())

    fig, axes = plt.subplots(
        len(target_windows),
        len(feature_windows),
        figsize=_figsize(figsize, 0.85),
        sharex=False,
        sharey=False,
    )

    global_min, global_max = None, None
    for fw in feature_windows:
        for tw in target_windows:
            common_idx = feature_by_window[fw].index.intersection(
                target_by_window[tw].index,
            )
            if len(common_idx) == 0:
                continue
            if global_min is None or common_idx.min() < global_min:
                global_min = common_idx.min()
            if global_max is None or common_idx.max() > global_max:
                global_max = common_idx.max()
    if global_min is None:
        return fig
    vmin = mdates.date2num(global_min)
    vmax = mdates.date2num(global_max)

    first_scatter = None
    kwargs.setdefault("alpha", alpha)
    last_row = len(target_windows) - 1
    for i, tw in enumerate(target_windows):
        for j, fw in enumerate(feature_windows):
            ax = axes[i, j]
            data = pd.concat(
                [
                    feature_by_window[fw].rename(feature_label),
                    target_by_window[tw].rename(target_label),
                ],
                axis=1,
            ).dropna()
            if data.empty:
                continue
            if color_by_date:
                scatter = ax.scatter(
                    data.iloc[:, 0],
                    data.iloc[:, 1],
                    c=mdates.date2num(data.index),
                    cmap=cmap,
                    vmin=vmin,
                    vmax=vmax,
                    **kwargs,
                )
                if first_scatter is None:
                    first_scatter = scatter
            else:
                ax.scatter(data.iloc[:, 0], data.iloc[:, 1], **kwargs)
            ax.axhline(0, color="black", lw=0.8, alpha=0.6)
            ax.axvline(0, color="black", lw=0.8, alpha=0.6)
            if i == last_row:
                ax.set_xlabel(f"{feature_label}{feature_format(fw)}")
            if j == 0:
                ax.set_ylabel(f"{target_label}{target_format(tw)}")

    if color_by_date and first_scatter is not None:
        cbar = fig.colorbar(first_scatter, ax=axes, fraction=0.025, pad=0.02)
        cbar.ax.yaxis.set_major_formatter(mdates.DateFormatter(date_format))
        cbar.set_label("Fecha")

    _gids_paneles(gids, axes)
    return fig


def plot_feature_boxplots(
    feature: pd.Series,
    target: pd.Series,
    n_quantiles: int = 5,
    x_axis: str = "quantiles",
    feature_name: str = "feature",
    target_name: str = "target",
    feature_window: Optional[int] = None,
    target_window: Optional[int] = None,
    ax: Optional[plt.Axes] = None,
    palette: str = "thesis_seq",
    return_correlation: bool = True,
    show_cumulative: bool = False,
    show_density: bool = False,
) -> Optional[float]:
    """Boxplot del objetivo agrupado por la característica.

    El eje X puede construirse de dos formas equivalentes:

    * ``x_axis='quantiles'`` (por defecto): usa :func:`pandas.qcut` para
      dividir la característica en ``n_quantiles`` grupos con el mismo
      número de observaciones cada uno (cuantiles clásicos).
    * ``x_axis='bins'``: usa :func:`pandas.cut` para dividir el rango
      ``[min(feature), max(feature)]`` en ``n_quantiles`` intervalos de
      igual anchura en valor crudo.

    ``n_quantiles`` controla el número de grupos en ambos casos.

    Si ``show_cumulative`` es ``True``, añade debajo del boxplot la
    función de distribución acumulada empírica (ECDF) de la
    característica, permitiendo ver la frecuencia con la que aparecen
    los distintos valores del feature.  La ECDF usa los valores
    crudos del feature, no las etiquetas de cuantiles o bins, ya que
    la frecuencia por cuantil es aproximadamente uniforme y poco
    informativa.

    Si ``show_density`` es ``True``, el panel inferior muestra en su lugar
    la densidad de probabilidad de la característica estimada con un
    kernel gaussiano (:class:`scipy.stats.gaussian_kde`, ancho de banda
    por la regla de Scott).  Tiene prioridad sobre ``show_cumulative``.

    Si ``return_correlation`` es ``True`` devuelve la correlación de
    Pearson entre ``feature`` y ``target`` sobre la muestra conjunta; si
    es ``False`` devuelve ``None``.
    """
    if x_axis not in ("quantiles", "bins"):
        raise ValueError(
            f"x_axis debe ser 'quantiles' o 'bins'; se recibió '{x_axis}'."
        )

    data = pd.concat(
        [feature.rename(feature_name), target.rename(target_name)],
        axis=1,
    ).dropna()

    if x_axis == "quantiles":
        labels = [f"Q{i + 1}" for i in range(n_quantiles)]
        if n_quantiles >= 2:
            labels[0] = "Q1\n(más bajo)"
            labels[-1] = f"Q{n_quantiles}\n(más alto)"
        data["quantile"] = pd.qcut(data[feature_name], q=n_quantiles, labels=labels)
        x_label_suffix = f"Cuantiles {feature_name}"
    else:
        f_min = float(data[feature_name].min())
        f_max = float(data[feature_name].max())
        edges = np.linspace(f_min, f_max, n_quantiles + 1)
        edges = np.unique(edges)
        if len(edges) < 2:
            raise ValueError(
                "No se pueden construir bins: la característica es constante."
            )
        bin_labels = [f"{(lo + hi) / 2:.2g}" for lo, hi in zip(edges[:-1], edges[1:])]
        data["quantile"] = pd.cut(
            data[feature_name], bins=edges, include_lowest=True, labels=bin_labels
        )
        x_label_suffix = f"{feature_name}"

    fw_str = (
        rf" ($\tau_p = {feature_window / TRADING_DAYS:.2f}$ años)"
        if feature_window is not None else ""
    )
    tw_str = (
        rf" ($\tau_f = {target_window / TRADING_DAYS:.2f}$ años)"
        if target_window is not None else ""
    )
    y_label = f"{target_name}{tw_str}".strip()
    x_label_full = f"{x_label_suffix}{fw_str}".strip()

    if show_cumulative or show_density:
        created_fig = ax is None
        if created_fig:
            # Con constrained_layout los dos ejes salen de la misma grilla.
            fig, (ax_box, ax_ecdf) = plt.subplots(
                2, 1, figsize=_figsize(None, 0.75), height_ratios=[1.0, 0.3]
            )
        else:
            ax_box = ax
            divider = make_axes_locatable(ax_box)
            ax_ecdf = divider.append_axes("bottom", size="30%", pad=0.2)

        sns.boxplot(
            data=data,
            x="quantile",
            y=target_name,
            ax=ax_box,
            palette=palette,
            width=0.6,
            fliersize=3,
        )
        ax_box.axhline(0, color="black", lw=1, ls="--", alpha=0.7)
        # La etiqueta del eje X se muestra debajo de la figura inferior.
        ax_box.tick_params(labelbottom=False)
        ax_box.set_xlabel("")
        ax_box.set_ylabel(y_label)

        sorted_feat = data[feature_name].dropna().sort_values().to_numpy()
        if show_density:
            from scipy.stats import gaussian_kde

            grid = np.linspace(sorted_feat[0], sorted_feat[-1], 512)
            dens = gaussian_kde(sorted_feat)(grid)
            ax_ecdf.plot(grid, dens, color="C0", lw=1.5)
            ax_ecdf.fill_between(grid, dens, color="C0", alpha=0.2, lw=0)
            ax_ecdf.set_ylim(0.0, 1.1 * dens.max())
            ax_ecdf.set_ylabel("Densidad")
        else:
            ecdf_y = np.arange(1, len(sorted_feat) + 1) / len(sorted_feat)
            ax_ecdf.plot(sorted_feat, ecdf_y, color="C0", lw=1.5)
            ax_ecdf.set_ylim(0.0, 1.05)
            ax_ecdf.set_ylabel("Frec. acum.")
        ax_ecdf.set_xlim(sorted_feat[0], sorted_feat[-1])
        ax_ecdf.set_xlabel(x_label_full)
    else:
        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots()

        sns.boxplot(
            data=data,
            x="quantile",
            y=target_name,
            ax=ax,
            palette=palette,
            width=0.6,
            fliersize=3,
        )
        ax.axhline(0, color="black", lw=1, ls="--", alpha=0.7)
        ax.set_xlabel(x_label_full)
        ax.set_ylabel(y_label)

    if return_correlation:
        return data[feature_name].corr(data[target_name])
    return None


def plot_cross_sectional_curves(
    corr_matrix: pd.DataFrame,
    avg_corr: pd.Series,
    asset_groups: Optional[Dict[str, Sequence[str]]] = None,
    group_colors: Optional[Dict[str, str]] = None,
    avg_label: str = "Promedio",
    xlabel: str = r"$\tau$ (años)",
    ylabel: str = "Correlación de Pearson",
    figsize: Tuple[float, float] | None = None,
    tau_to_yf: Optional[Callable[[Sequence[int]], np.ndarray]] = None,
    trading_days: int = TRADING_DAYS,
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Curvas de correlación por activo con promedio cross-sectional.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``activos`` (una curva por activo), ``promedio``, ``cero``.
    """
    fig, ax = _ejes(ax, figsize)
    n0 = len(ax.lines)

    if tau_to_yf is None:
        tau = 2 * corr_matrix.index.to_numpy() / trading_days
    else:
        tau = tau_to_yf(corr_matrix.index.to_numpy())

    if asset_groups is None:
        for asset in corr_matrix.columns:
            ax.plot(
                tau,
                corr_matrix[asset],
                linewidth=1,
                alpha=0.9,
                # marker="o",
                markersize=5,
                label=asset,
            )
    else:
        for group_name, assets in asset_groups.items():
            color = (group_colors or {}).get(group_name)
            for asset in assets:
                if asset not in corr_matrix.columns:
                    continue
                kwargs = {
                    "linewidth": 1,
                    "alpha": 0.9,
                    # "marker": "o",
                    "markersize": 5,
                    "label": group_name,
                }
                if color is not None:
                    kwargs["color"] = color
                ax.plot(tau, corr_matrix[asset], **kwargs)

    activos = ax.lines[n0:]
    (promedio,) = ax.plot(
        tau,
        avg_corr,
        color="black",
        linewidth=2.5,
        linestyle="--",
        # marker="o",
        markersize=6,
        label=avg_label,
    )
    cero = ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="best")
    _aplicar_gids(gids, activos=list(activos), promedio=promedio, cero=cero)
    return fig


# =============================================================================
# Evaluación sectorial de clusters
# =============================================================================


def plot_sector_average_heatmap(
    matrix: pd.DataFrame,
    cmap: str = "thesis_seq",
    figsize: tuple[float, float] | None = None,
    title: str = "Matriz promedio sector x sector",
    cbar_label: str = "Valor medio",
    xlabel: str = "Sector GICS",
    ylabel: str = "Sector GICS",
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> Optional[plt.Figure]:
    """Heatmap de una matriz sector x sector con escala medida.

    Comparte la política de color de :func:`plot_sector_reordered_matrix`:
    la paleta se recibe como parámetro y los límites salen de los valores
    realmente presentes en la matriz.  Así una correlación de Pearson y una
    información mutua se dibujan con la misma paleta y el mismo criterio de
    intensidad, sin transformar los datos ni sus unidades.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``matriz``.
    """
    valores = matrix.to_numpy(dtype=float)
    finitos = valores[np.isfinite(valores)]
    if finitos.size == 0:
        print("La matriz no contiene valores finitos.")
        return None

    fig, ax = _ejes(ax, _figsize(figsize, 0.8))
    im = ax.imshow(
        matrix,
        cmap=cmap,
        interpolation="nearest",
        vmin=float(finitos.min()),
        vmax=float(finitos.max()),
    )
    ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.grid(False)  # la rejilla del estilo se dibujaría sobre las celdas
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax, label=cbar_label)
    _aplicar_gids(gids, matriz=im)
    return fig


def plot_cluster_sector_heatmap(
    contingency: pd.DataFrame,
    figsize: Tuple[float, float] | None = None,
    cmap: str = "thesis_seq",
    title: str = "Sectores vs clusters",
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Heatmap de conteos sector × cluster.

    Se espera una tabla de contingencia que aún incluya las filas
    ``cluster_size`` y ``cluster_purity``; la función las descarta
    automáticamente.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``matriz``.
    """
    data = contingency.drop(
        index=["cluster_size", "cluster_purity"], errors="ignore"
    ).astype(int)
    fig, ax = _ejes(ax, _figsize(figsize, 0.7))
    sns.heatmap(data, annot=True, fmt="d", cmap=cmap, cbar=True, ax=ax)
    ax.grid(False)  # la rejilla del estilo se dibujaría sobre las celdas
    ax.set_title(title)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Sector GICS")
    _aplicar_gids(gids, matriz=ax.collections[0])
    return fig


def plot_cluster_sector_composition(
    contingency: pd.DataFrame,
    figsize: Tuple[float, float] | None = None,
    palette: str | None = None,
    title: str = "Composición sectorial por cluster",
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Barras apiladas al 100 % con la composición sectorial de cada cluster.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``barras`` (un id por sector).
    """
    data = contingency.drop(index=["cluster_size", "cluster_purity"], errors="ignore")
    shares = data.div(data.sum(axis=0), axis=1).T

    fig, ax = _ejes(ax, figsize)
    shares.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        **({"colormap": palette} if palette else {"color": pal.categorical(shares.shape[1])}),
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_xlim(0, 1)
    ax.set_xlabel("Proporción del cluster")
    ax.set_ylabel("Cluster")
    ax.set_title(title)
    ax.legend(
        bbox_to_anchor=(1.05, 1.0),
        loc="upper left",
        title="Sector",
    )
    _aplicar_gids(gids, barras=[p for c in ax.containers for p in c])
    return fig


def plot_cluster_sector_summary(
    per_cluster: pd.DataFrame,
    figsize: Tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Gráficas de pureza, entropía normalizada y HHI por cluster.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    fig, axes = _ejes_multi(axes, 3, 1, 3, figsize=_figsize(figsize, 0.4))

    per_cluster.plot(
        y="purity",
        kind="bar",
        ax=axes[0],
        color="C0",
        legend=False,
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Pureza sectorial")
    axes[0].set_ylabel("Pureza")

    per_cluster.plot(
        y="norm_entropy",
        kind="bar",
        ax=axes[1],
        color="C1",
        legend=False,
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Entropía normalizada")
    axes[1].set_ylabel("Entropía normalizada")

    per_cluster.plot(
        y="hhi",
        kind="bar",
        ax=axes[2],
        color="C2",
        legend=False,
    )
    axes[2].set_ylim(0, 1)
    axes[2].set_title("HHI sectorial")
    axes[2].set_ylabel("HHI")

    for ax in axes:
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


def plot_sector_reordered_matrix(
    matrix: pd.DataFrame,
    sector_labels: pd.Series | None = None,
    cluster_labels: pd.Series | None = None,
    cmap: str = "thesis_seq",
    figsize: tuple[float, float] | None = None,
    title: str = "Matriz ordenada por cluster",
    cbar_label: str = "Valor",
    separator_color: str = "white",
    sector_labels_visible: bool = False,
    cluster_labels_visible: bool = True,
    xlabel: str = "Clusters",
    order: list[str] | None = None,
    cbar_fontsize: float | None = None,
    cbar_fraction: float = 0.15,
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Muestra únicamente la matriz reordenada y su barra de color.

    Por defecto el orden es global por clúster, no «sector y dentro del
    sector»: así los bloques del heatmap son exactamente los clusters que
    evalúa el análisis sectorial.  No se dibujan separadores ni etiquetas
    para mantener únicamente la matriz y la barra de color.

    Con ``order`` se puede fijar un orden explícito de tickers (por ejemplo
    el *leaf order* del dendrograma), que tiene prioridad sobre el orden por
    cluster/sector.  Es lo que permite que la matriz de información mutua y
    la de correlación se dibujen con el mismo orden de activos.

    La escala de color se fija con los valores **medidos** en la matriz
    (``vmin``/``vmax`` reales, ignorando la diagonal ``NaN``), no con un
    rango teórico.  Esto permite comparar visualmente dos métricas
    distintas —correlación de Pearson e información mutua— con la misma
    paleta y el mismo criterio de intensidad, sin transformar los datos:
    cada barra sigue labeling sus unidades reales.  Un mismo color
    significa "intensidad equivalente dentro de cada métrica", no el mismo
    valor numérico, porque Pearson e MI tienen unidades distintas.

    Parameters
    ----------
    matrix : pd.DataFrame
        Matriz cuadrada con tickers en índice y columnas.  Los valores se
        dibujan sin transformar.
    sector_labels : pd.Series, opcional
        Sectores por ticker.  Se usan como desempate al ordenar dentro de
        cada cluster.
    cluster_labels : pd.Series, opcional
        Etiqueta de cluster por ticker; si falta, la función no dibuja
        ningún separador ni numeración.
    order : list[str], opcional
        Orden explícito de los tickers (por ejemplo, el *leaf order* del
        dendrograma de Ward).  Cuando se pasa, se respeta ese orden
        --filtrado a los tickers presentes en la matriz-- y se ignora el
        orden por cluster/sector.  Sirve para que dos matrices de métricas
        distintas se dibujen con exactamente el mismo orden de activos y
        sean comparables fila a fila.
    cmap : str
        Paleta; por defecto ``thesis_seq`` para compartir entre métricas.
    cbar_fontsize : float, opcional
        Tamaño de fuente de los ticks y la etiqueta de la barra de color;
        por defecto el del estilo.
    cbar_fraction : float
        Fracción del ancho que ocupa la barra de color (como en
        ``Figure.colorbar``); menor valor deja más lugar a la matriz.
    Returns
    -------
    Optional[plt.Figure]
        La figura, para poder guardarla; ``None`` si no hay activos comunes.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``matriz``.
    """
    common = matrix.index.intersection(matrix.columns)
    if order is None:
        # El orden explícito define qué tickers se dibujan: las etiquetas de
        # sector/cluster no deben descartar activos en ese modo.
        if sector_labels is not None:
            common = common.intersection(sector_labels.index)
        if cluster_labels is not None:
            common = common.intersection(cluster_labels.index)

    if len(common) == 0:
        print("No hay activos comunes para ordenar.")
        return None

    if order is not None:
        # Se eliminan duplicados conservando el orden de aparición.
        orden = [t for t in dict.fromkeys(order) if t in common]
        if len(orden) == 0:
            print("El orden indicado no contiene tickers de la matriz.")
            return None
    elif cluster_labels is not None:
        sub_clusters = cluster_labels.reindex(common)
        # Orden global por cluster; a igualdad, por sector para que los
        # bloques no salgan mezclados.
        if sector_labels is not None:
            sub_sectors = sector_labels.reindex(common)
            frame = pd.DataFrame({"cluster": sub_clusters, "sector": sub_sectors})
            orden = frame.sort_values(["cluster", "sector"]).index.tolist()
        else:
            orden = sub_clusters.sort_values().index.tolist()
    elif sector_labels is not None:
        sub_sectors = sector_labels.reindex(common)
        sectores_ordenados = sorted(sub_sectors.unique(), key=str)
        orden = [
            t
            for sector in sectores_ordenados
            for t in sub_sectors[sub_sectors == sector].index.tolist()
        ]
    else:
        orden = common.tolist()

    ordered_matrix = matrix.reindex(index=orden, columns=orden).astype(float)

    # La diagonal (un activo contra sí mismo) no es informativa: se deja en
    # blanco y no entra en la escala, cuyo máximo es el de los pares reales.
    datos = ordered_matrix.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(datos, np.nan)
    ordered_matrix = pd.DataFrame(datos, index=orden, columns=orden)
    if isinstance(cmap, str):
        cmap = plt.get_cmap(cmap)
    cmap = cmap.copy()
    cmap.set_bad("white")

    # Escala medida: se ignoran los NaN de la diagonal.
    valores = ordered_matrix.to_numpy(dtype=float)
    finitos = valores[np.isfinite(valores)]
    if finitos.size == 0:
        print("La matriz no contiene valores finitos.")
        return None
    vmin, vmax = float(finitos.min()), float(finitos.max())

    fig, ax = _ejes(ax, _figsize(figsize, 0.9))
    im = ax.imshow(
        ordered_matrix,
        cmap=cmap,
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )
    cbar = fig.colorbar(
        im, ax=ax, label=cbar_label, shrink=0.9, pad=0.01, fraction=cbar_fraction
    )
    if cbar_fontsize is not None:
        cbar.ax.tick_params(labelsize=cbar_fontsize)
        cbar.set_label(cbar_label, fontsize=cbar_fontsize)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    _aplicar_gids(gids, matriz=im)
    return fig


# =============================================================================
# Pair trading
# =============================================================================


def plot_spread(
    spread: pd.Series,
    ou_params=None,
    figsize: tuple[float, float] | None = None,
    title: str = "Spread del par",
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Spread con la media de equilibrio y bandas ``±k·sigma_eq`` del OU.

    Si ``ou_params`` es ``None`` se dibuja únicamente la serie y su media
    muestral.  Si se proporciona (salida de
    :func:`thesis.pair_trading.fit_ou_process`) se añaden las bandas de
    equilibrio ``±1σ``, ``±2σ`` y ``±3σ``.

    Parameters
    ----------
    spread : pd.Series
        Serie del spread estacionario ``Z_t``.
    ou_params : thesis.pair_trading.OUParameters, opcional
        Parámetros del OU ajustados al spread.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.
    title : str
        Título de la gráfica.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``spread``, ``media``, ``bandas`` (relleno y bordes de ±1/2/3σ).
    """
    if spread.empty:
        print("El spread está vacío: no hay nada que graficar.")
        return

    fig, ax = _ejes(ax, figsize)
    bandas = []

    (serie,) = ax.plot(
        spread.index,
        spread.values,
        color=pal.BLUE,
        linewidth=1.5,
        label="Spread (Z$_t$)",
    )

    if ou_params is None:
        mu = float(spread.mean())
        media = ax.axhline(mu, color="black", linewidth=1.5, label=f"Media muestral ({mu:.4f})")
        subtitle = ""
    else:
        mu = ou_params.mu
        sigma_eq = ou_params.sigma_eq
        media = ax.axhline(mu, color="black", linewidth=2, label=rf"Equilibrio ($\mu = {mu:.4f}$)")
        for width, color, alpha in (
            (sigma_eq, pal.GREEN, 0.20),
            (2 * sigma_eq, pal.YELLOW, 0.15),
            (3 * sigma_eq, pal.ROSE, 0.10),
        ):
            bandas.append(
                ax.fill_between(
                    spread.index, mu - width, mu + width, color=color, alpha=alpha
                )
            )
            bandas.append(
                ax.axhline(mu + width, color=color, linestyle="--", linewidth=1, alpha=0.7)
            )
            bandas.append(
                ax.axhline(mu - width, color=color, linestyle="--", linewidth=1, alpha=0.7)
            )
        subtitle = (
            r"bandas $\pm 1/2/3\,\sigma_{\mathrm{eq}}$ = "
            f"{sigma_eq:.4f} | vida media "
            f"{ou_params.half_life:.1f} sesiones"
        )

    ax.set_xlabel("Fecha")
    ax.set_ylabel("Spread")
    ax.set_title(f"{title}\n{subtitle}" if subtitle else title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    _aplicar_gids(gids, spread=serie, media=media, bandas=bandas)
    return fig


def plot_pair_prices(
    prices: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    figsize: tuple[float, float] | None = None,
    title: str = "Precios del par",
    log_scale: bool = False,
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Precios ajustados de los dos activos del par en un único eje.

    Parameters
    ----------
    prices : pd.DataFrame
        Frame con una columna por ticker.
    ticker_a, ticker_b : str
        Tickers a graficar (deben ser columnas de ``prices``).
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.
    title : str
        Título de la gráfica.
    log_scale : bool
        Si ``True`` usa escala logarítmica en el eje Y.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``precio_a``, ``precio_b``.
    """
    if prices.empty:
        print("No hay precios para graficar. Verifica los tickers o el rango.")
        return

    fig, ax = _ejes(ax, figsize)
    (linea_a,) = ax.plot(prices.index, prices[ticker_a], linewidth=1.6, label=ticker_a)
    (linea_b,) = ax.plot(prices.index, prices[ticker_b], linewidth=1.6, label=ticker_b)

    if log_scale:
        ax.set_yscale("log")
        ax.set_ylabel("Precio (USD, escala log)")
    else:
        ax.set_ylabel("Precio (USD)")

    ax.set_xlabel("Fecha")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    _aplicar_gids(gids, precio_a=linea_a, precio_b=linea_b)
    return fig


def plot_pair_overview(
    prices: pd.DataFrame,
    spread: pd.Series,
    ticker_a: str,
    ticker_b: str,
    ou_params=None,
    figsize: tuple[float, float] | None = None,
    log_scale: bool = True,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Vista conjunta del par: precios arriba, spread abajo.

    Ambos subplots comparten el eje temporal, de modo que se pueden
    relacionar las divergencias de precio con los movimientos del
    spread.

    Parameters
    ----------
    prices : pd.DataFrame
        Frame con una columna por ticker.
    spread : pd.Series
        Spread estacionario del par.
    ticker_a, ticker_b : str
        Tickers a graficar.
    ou_params : thesis.pair_trading.OUParameters, opcional
        Parámetros del OU; si se pasan, el subplot inferior incluye las
        bandas de equilibrio.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.
    log_scale : bool
        Si ``True`` (por defecto) usa escala logarítmica en el subplot
        de precios.

    Con ``axes`` (secuencia de 2 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if prices.empty or spread.empty:
        print("Faltan datos (precios o spread) para la vista conjunta.")
        return

    fig, axes = _ejes_multi(
        axes,
        2,
        2,
        1,
        figsize=_figsize(figsize, 0.67),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1]},
    )

    axes[0].plot(prices.index, prices[ticker_a], linewidth=1, label=ticker_a)
    axes[0].plot(prices.index, prices[ticker_b], linewidth=1, label=ticker_b)
    axes[0].set_ylabel("Precio (USD, log)" if log_scale else "Precio (USD)")
    # Leyendas sobre el eje, en una fila, para que no tapen las curvas.
    axes[0].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False
    )
    axes[0].grid(True, alpha=0.3)
    if log_scale:
        axes[0].set_yscale("log")

    axes[1].plot(
        spread.index,
        spread.values,
        color=pal.BLUE,
        linewidth=1,
        label=r"$z_t$",
    )
    if ou_params is not None:
        mu = ou_params.mu
        axes[1].axhline(
            mu, color="black", linewidth=1, alpha = 0.5, label=r"Equilibrio ($\mu$)"
        )
        for width, color, alpha in (
            (ou_params.sigma_eq, pal.GREEN, 0.20),
            (2 * ou_params.sigma_eq, pal.YELLOW, 0.15),
        ):
            axes[1].fill_between(
                spread.index,
                mu - width,
                mu + width,
                color=color,
                alpha=alpha,
                label=rf"$\pm{width / ou_params.sigma_eq:.0f}\sigma$",
            )
    else:
        axes[1].axhline(
            spread.mean(),
            color="black",
            linewidth=1,
            linestyle="--",
            label="Media muestral",
        )
    axes[1].set_ylabel(r"$z_t$")
    axes[1].set_xlabel("Fecha")
    axes[1].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False
    )
    axes[1].grid(True, alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


# =============================================================================
# Diagnóstico de backtests de pair trading
# =============================================================================


def _entry_exit_masks(results: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Máscaras de entrada y salida a partir de la serie de posiciones."""
    position = results["position"]
    entries = (position != 0) & (position.shift(1).fillna(0) == 0)
    exits = (position == 0) & (position.shift(1).fillna(0) != 0)
    return entries, exits


def plot_hedge_diagnostics(
    results: pd.DataFrame,
    in_sample_beta: float | None = None,
    beta_change_threshold: float = 0.01,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Diagnóstico gráfico del hedge ratio walk-forward.

    Tres paneles:

    1. **Hedge ratio**: beta recalculado cada día frente al beta efectivo
       (escalonado dentro de cada operación).  Si el beta efectivo fuese
       una única constante para toda la serie, indicaría que se está
       reutilizando el beta de la última entrada.
    2. **Intercepto**: evolución de ``alpha``.
    3. **Cambios del beta**: magnitud de las variaciones diarias frente al
       umbral de cambio significativo.

    Parameters
    ----------
    results : pd.DataFrame
        Salida de :func:`thesis.pair_trading.pair_trading_backtest`.
    in_sample_beta : float | None
        Beta estimado con toda la muestra; se dibuja como referencia.
    beta_change_threshold : float
        Umbral a partir del cual se considera significativo el cambio.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    fig, axes = _ejes_multi(axes, 3, 3, 1, figsize=_figsize(figsize, 0.9), sharex=True)

    axes[0].plot(
        results.index,
        results["beta"],
        color=pal.BLUE,
        linewidth=1.2,
        label="Beta walk-forward (estimación diaria)",
    )
    axes[0].step(
        results.index,
        results["effective_beta"],
        where="post",
        color=pal.ROSE,
        linewidth=1.5,
        label="Beta efectivo (usado por la cartera)",
    )
    if in_sample_beta is not None:
        axes[0].axhline(
            in_sample_beta,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=rf"$\beta$ in-sample = {in_sample_beta:.4f}",
        )
    axes[0].set_ylabel("Beta")
    axes[0].set_title(
        "Hedge ratio: estimación diaria vs beta efectivo"
    )
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        results.index, results["alpha"], color=pal.PURPLE, linewidth=1.2, label="Alpha"
    )
    axes[1].set_ylabel("Alpha")
    axes[1].set_title("Intercepto walk-forward")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    beta_change = results["beta"].diff().abs()
    axes[2].bar(
        results.index,
        beta_change.to_numpy(),
        width=1.0,
        color=pal.BLUE,
        alpha=0.7,
        label=r"$|\Delta\beta|$ diario",
    )
    axes[2].axhline(
        beta_change_threshold,
        color=pal.ROSE,
        linestyle="--",
        linewidth=1.2,
        label=f"umbral = {beta_change_threshold}",
    )
    axes[2].set_ylabel(r"$|\Delta\beta|$")
    axes[2].set_xlabel("Fecha")
    axes[2].set_title("Cambios del hedge ratio")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


def plot_signal_diagnostics(
    results: pd.DataFrame,
    entry_z: float = 2.0,
    exit_z: float = 0.0,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Diagnóstico gráfico de las señales y de la ejecución.

    Tres paneles:

    1. **Spread** con marcadores de entrada y salida.
    2. **Z-score** con los umbrales de entrada y salida y la posición
       superpuesta en un eje secundario.
    3. **Días de permanencia** de cada operación.

    Parameters
    ----------
    results : pd.DataFrame
        Salida del backtest.
    entry_z, exit_z : float
        Umbrales usados en el backtest.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    entries, exits = _entry_exit_masks(results)
    fig, axes = _ejes_multi(axes, 3, 3, 1, figsize=_figsize(figsize, 0.9), sharex=True)

    axes[0].plot(
        results.index, results["spread"], color=pal.BLUE, linewidth=1.2, label="Spread"
    )
    axes[0].plot(
        results.index[entries],
        results.loc[entries, "spread"],
        marker="^",
        linestyle="none",
        color=pal.GREEN,
        markersize=7,
        label="Entrada",
    )
    axes[0].plot(
        results.index[exits],
        results.loc[exits, "spread"],
        marker="v",
        linestyle="none",
        color=pal.ROSE,
        markersize=7,
        label="Salida",
    )
    axes[0].axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("Spread")
    axes[0].set_title("Spread con entradas y salidas")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        results.index, results["z_score"], color=pal.BLUE, linewidth=1.0, label="z-score"
    )
    axes[1].axhline(
        entry_z, color=pal.ROSE, linestyle="--", linewidth=1.2, label=f"±{entry_z}"
    )
    axes[1].axhline(-entry_z, color=pal.ROSE, linestyle="--", linewidth=1.2)
    axes[1].axhline(
        exit_z, color=pal.GREEN, linestyle=":", linewidth=1.2, label=f"salida {exit_z}"
    )
    axes[1].set_ylabel("z-score")
    axes[1].set_title("Z-score y umbrales de decisión")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    twin = axes[1].twinx()
    twin.step(
        results.index,
        results["position"],
        where="post",
        color=pal.CYAN,
        alpha=0.6,
        linewidth=1.0,
        label="Posición",
    )
    twin.set_ylabel("Posición")
    twin.set_yticks([-1, 0, 1])

    if "holding_days" in results.columns:
        axes[2].plot(
            results.index,
            results["holding_days"],
            color=pal.CYAN,
            linewidth=1.2,
            label="Días de permanencia",
        )
    axes[2].set_ylabel("Días")
    axes[2].set_xlabel("Fecha")
    axes[2].set_title("Duración de cada operación")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


def plot_return_diagnostics(
    results: pd.DataFrame,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Diagnóstico gráfico del retorno, el notional y los costes.

    Tres paneles:

    1. **Descomposición del retorno**: contribución de cada pata, retorno
       bruto, costes y retorno neto.
    2. **Notional y pesos**: notional bruto ``1 + |beta|`` y peso efectivo
       de cada activo.
    3. **Turnover y costes acumulados**.

    Parameters
    ----------
    results : pd.DataFrame
        Salida del backtest.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    fig, axes = _ejes_multi(axes, 3, 3, 1, figsize=_figsize(figsize, 0.9), sharex=True)

    axes[0].plot(
        results.index,
        results["contribution_a"],
        color=pal.BLUE,
        linewidth=0.9,
        alpha=0.8,
        label="Contribución A",
    )
    axes[0].plot(
        results.index,
        results["contribution_b"],
        color=pal.ROSE,
        linewidth=0.9,
        alpha=0.8,
        label="Contribución B",
    )
    axes[0].plot(
        results.index,
        results["gross_return"],
        color="black",
        linewidth=1.1,
        label="Retorno bruto",
    )
    axes[0].plot(
        results.index,
        results["costs"],
        color=pal.ROSE,
        linewidth=0.9,
        alpha=0.8,
        label="Costes",
    )
    axes[0].plot(
        results.index,
        results["strategy_ret"],
        color=pal.GREEN,
        linewidth=1.3,
        label="Retorno neto",
    )
    axes[0].axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("Retorno diario")
    axes[0].set_title("Descomposición del retorno diario")
    axes[0].legend(loc="best", ncol=3)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        results.index,
        results["gross_notional"],
        color="black",
        linewidth=1.2,
        label=r"Notional bruto ($1 + |\beta|$)",
    )
    axes[1].plot(
        results.index,
        results["weight_a"].abs(),
        color=pal.BLUE,
        linewidth=1.0,
        label="|Peso A|",
    )
    axes[1].plot(
        results.index,
        results["weight_b"].abs(),
        color=pal.ROSE,
        linewidth=1.0,
        label="|Peso B|",
    )
    axes[1].set_ylabel("Exposición")
    axes[1].set_title("Notional bruto y pesos efectivos")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    axes[2].bar(
        results.index,
        results["turnover"].to_numpy(),
        width=1.0,
        color=pal.BLUE,
        alpha=0.7,
        label="Turnover diario",
    )
    twin = axes[2].twinx()
    twin.plot(
        results.index,
        results["costs"].cumsum(),
        color=pal.ROSE,
        linewidth=1.4,
        label="Costes acumulados",
    )
    twin.set_ylabel("Costes acumulados")
    axes[2].set_ylabel("Turnover")
    axes[2].set_xlabel("Fecha")
    axes[2].set_title("Turnover y costes acumulados")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


def plot_equity_diagnostics(
    results: pd.DataFrame,
    figsize: tuple[float, float] | None = None,
    rolling_window: int = 252,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Diagnóstico gráfico del equity, drawdown y estabilidad temporal.

    Tres paneles:

    1. **Equity**: equity neta, equity bruta (sin costes) y benchmarks.
    2. **Drawdown** de la estrategia.
    3. **Rolling Sharpe y volatilidad** anualizada.

    Parameters
    ----------
    results : pd.DataFrame
        Salida del backtest.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.
    rolling_window : int
        Ventana de las métricas rolling, en sesiones.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    fig, axes = _ejes_multi(axes, 3, 3, 1, figsize=_figsize(figsize, 0.9), sharex=True)

    equity = results["equity"]
    gross_equity = np.exp(results["gross_return"].cumsum())
    axes[0].plot(
        equity.index, equity, color=pal.GREEN, linewidth=1.8, label="Estrategia (neto)"
    )
    axes[0].plot(
        gross_equity.index,
        gross_equity,
        color=pal.GREEN,
        linewidth=1.2,
        linestyle="--",
        label="Estrategia (sin costes)",
    )
    if "bh_equity_A" in results.columns:
        axes[0].plot(
            results.index,
            results["bh_equity_A"],
            color=pal.CYAN,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold A",
        )
        axes[0].plot(
            results.index,
            results["bh_equity_B"],
            color=pal.BLUE,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold B",
        )
    if "bh_equity_SPY" in results.columns:
        axes[0].plot(
            results.index,
            results["bh_equity_SPY"],
            color="black",
            linewidth=1.2,
            linestyle="-.",
            label=r"Buy \& Hold SPY",
        )
    axes[0].axhline(1.0, color="gray", linewidth=0.8, alpha=0.5)
    axes[0].set_ylabel("Capital")
    axes[0].set_title("Curva de capital")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale("log")

    axes[1].fill_between(
        results.index,
        results["drawdown"].to_numpy(),
        0,
        color=pal.ROSE,
        alpha=0.4,
        label="Drawdown",
    )
    axes[1].set_ylabel("Drawdown")
    axes[1].set_title("Drawdown de la estrategia")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    rolling_mean = results["strategy_ret"].rolling(rolling_window).mean()
    rolling_std = results["strategy_ret"].rolling(rolling_window).std()
    rolling_sharpe = rolling_mean / rolling_std * np.sqrt(252)
    rolling_vol = rolling_std * np.sqrt(252)
    axes[2].plot(
        results.index,
        rolling_sharpe,
        color=pal.PURPLE,
        linewidth=1.2,
        label=f"Sharpe rolling ({rolling_window}d)",
    )
    axes[2].axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    twin = axes[2].twinx()
    twin.plot(
        results.index,
        rolling_vol,
        color=pal.PURPLE,
        linewidth=1.0,
        alpha=0.7,
        label="Volatilidad anualizada",
    )
    twin.set_ylabel("Volatilidad anualizada")
    axes[2].set_ylabel("Sharpe rolling")
    axes[2].set_xlabel("Fecha")
    axes[2].set_title("Estabilidad temporal de la estrategia")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)
    _gids_paneles(gids, axes)
    return fig


def plot_equity(
    results: pd.DataFrame,
    figsize: tuple[float, float] | None = None,
    rolling_window: int = 252,
    ax: plt.Axes | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Diagnóstico gráfico del equity, drawdown y estabilidad temporal.

    Tres paneles:

    1. **Equity**: equity neta, equity bruta (sin costes) y benchmarks.
    2. **Drawdown** de la estrategia.
    3. **Rolling Sharpe y volatilidad** anualizada.

    Parameters
    ----------
    results : pd.DataFrame
        Salida del backtest.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.
    rolling_window : int
        Ventana de las métricas rolling, en sesiones.

    Con ``ax`` dibuja sobre un eje existente (no crea figura y devuelve
    ``ax.figure``).  ``gids`` asigna ids SVG a los artistas; claves:
    ``neto``, ``bruto``, ``bh_a``, ``bh_b``, ``bh_spy``.
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    fig, ax = _ejes(ax, figsize)
    bh_a = bh_b = bh_spy = None

    equity = results["equity"]
    gross_equity = np.exp(results["gross_return"].cumsum())
    (neto,) = ax.plot(
        equity.index, equity, color=pal.GREEN, linewidth=1.8, label="Estrategia (neto)"
    )
    (bruto,) = ax.plot(
        gross_equity.index,
        gross_equity,
        color=pal.GREEN,
        linewidth=1.2,
        linestyle="--",
        label="Estrategia (sin costes)",
    )
    if "bh_equity_A" in results.columns:
        (bh_a,) = ax.plot(
            results.index,
            results["bh_equity_A"],
            color=pal.CYAN,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold A",
        )
        (bh_b,) = ax.plot(
            results.index,
            results["bh_equity_B"],
            color=pal.BLUE,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold B",
        )
    if "bh_equity_SPY" in results.columns:
        (bh_spy,) = ax.plot(
            results.index,
            results["bh_equity_SPY"],
            color="black",
            linewidth=1.2,
            linestyle="-.",
            label=r"Buy \& Hold SPY",
        )
    ax.axhline(1.0, color="gray", linewidth=0.8, alpha=0.5)
    ax.set_ylabel("Capital")
    ax.set_title("Curva de capital")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")
    _aplicar_gids(gids, neto=neto, bruto=bruto, bh_a=bh_a, bh_b=bh_b, bh_spy=bh_spy)
    return fig


def plot_backtest_dashboard(
    results: pd.DataFrame,
    entry_z: float = 2.0,
    exit_z: float = 0.0,
    in_sample_beta: float | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Dashboard de seis paneles para auditar un backtest de pair trading.

    Los paneles son, de arriba abajo:

    1. Beta walk-forward frente al beta efectivo.
    2. Spread con entradas y salidas marcadas.
    3. Z-score con umbrales y posición superpuesta.
    4. Contribución de cada pata, retorno bruto y retorno neto.
    5. Equity de la estrategia frente a los benchmarks.
    6. Drawdown y turnover diario.

    Parameters
    ----------
    results : pd.DataFrame
        Salida de :func:`thesis.pair_trading.pair_trading_backtest`.
    entry_z, exit_z : float
        Umbrales usados en el backtest.
    in_sample_beta : float | None
        Beta in-sample usado como referencia visual.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.

    Con ``axes`` (secuencia de 6 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if results.empty:
        print("No hay resultados que graficar.")
        return

    entries, exits = _entry_exit_masks(results)
    fig, axes = _ejes_multi(axes, 6, 6, 1, figsize=_figsize(figsize, 1.35), sharex=True)

    axes[0].plot(
        results.index,
        results["beta"],
        color=pal.BLUE,
        linewidth=1.0,
        label="Beta walk-forward",
    )
    axes[0].step(
        results.index,
        results["effective_beta"],
        where="post",
        color=pal.ROSE,
        linewidth=1.5,
        label="Beta efectivo",
    )
    if in_sample_beta is not None:
        axes[0].axhline(
            in_sample_beta,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            label=rf"$\beta$ in-sample = {in_sample_beta:.4f}",
        )
    axes[0].set_ylabel("Beta")
    axes[0].set_title("1. Hedge ratio walk-forward vs beta efectivo")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(
        results.index, results["spread"], color=pal.BLUE, linewidth=1.0, label="Spread"
    )
    axes[1].plot(
        results.index[entries],
        results.loc[entries, "spread"],
        marker="^",
        linestyle="none",
        color=pal.GREEN,
        markersize=6,
        label="Entrada",
    )
    axes[1].plot(
        results.index[exits],
        results.loc[exits, "spread"],
        marker="v",
        linestyle="none",
        color=pal.ROSE,
        markersize=6,
        label="Salida",
    )
    axes[1].set_ylabel("Spread")
    axes[1].set_title("2. Spread y operaciones")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(
        results.index, results["z_score"], color=pal.BLUE, linewidth=0.9, label="z-score"
    )
    axes[2].axhline(entry_z, color=pal.ROSE, linestyle="--", linewidth=1.0)
    axes[2].axhline(-entry_z, color=pal.ROSE, linestyle="--", linewidth=1.0)
    axes[2].axhline(exit_z, color=pal.GREEN, linestyle=":", linewidth=1.0)
    twin = axes[2].twinx()
    twin.step(
        results.index,
        results["position"],
        where="post",
        color=pal.CYAN,
        alpha=0.6,
        linewidth=0.9,
    )
    twin.set_yticks([-1, 0, 1])
    axes[2].set_ylabel("z-score")
    axes[2].set_title("3. Señales y posición")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(
        results.index,
        results["contribution_a"],
        color=pal.BLUE,
        linewidth=0.8,
        alpha=0.8,
        label="Contribución A",
    )
    axes[3].plot(
        results.index,
        results["contribution_b"],
        color=pal.ROSE,
        linewidth=0.8,
        alpha=0.8,
        label="Contribución B",
    )
    axes[3].plot(
        results.index,
        results["strategy_ret"],
        color=pal.GREEN,
        linewidth=1.1,
        label="Retorno neto",
    )
    axes[3].axhline(0, color="gray", linewidth=0.8, alpha=0.5)
    axes[3].set_ylabel("Retorno diario")
    axes[3].set_title("4. Descomposición del retorno")
    axes[3].legend(loc="best", ncol=3)
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(
        results.index,
        results["equity"],
        color=pal.GREEN,
        linewidth=1.6,
        label="Estrategia",
    )
    if "bh_equity_A" in results.columns:
        axes[4].plot(
            results.index,
            results["bh_equity_A"],
            color=pal.CYAN,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold A",
        )
        axes[4].plot(
            results.index,
            results["bh_equity_B"],
            color=pal.BLUE,
            linewidth=1.0,
            linestyle=":",
            label=r"Buy \& Hold B",
        )
    if "bh_equity_SPY" in results.columns:
        axes[4].plot(
            results.index,
            results["bh_equity_SPY"],
            color="black",
            linewidth=1.2,
            linestyle="-.",
            label=r"Buy \& Hold SPY",
        )
    axes[4].axhline(1.0, color="gray", linewidth=0.8, alpha=0.5)
    axes[4].set_ylabel("Capital")
    axes[4].set_title("5. Equity y benchmarks")
    axes[4].legend(loc="best")
    axes[4].grid(True, alpha=0.3)

    axes[5].fill_between(
        results.index,
        results["drawdown"].to_numpy(),
        0,
        color=pal.ROSE,
        alpha=0.35,
        label="Drawdown",
    )
    twin = axes[5].twinx()
    twin.bar(
        results.index,
        results["turnover"].to_numpy(),
        width=1.0,
        color=pal.BLUE,
        alpha=0.5,
        label="Turnover",
    )
    twin.set_ylabel("Turnover")
    axes[5].set_ylabel("Drawdown")
    axes[5].set_xlabel("Fecha")
    axes[5].set_title("6. Drawdown y turnover")
    axes[5].legend(loc="best")
    axes[5].grid(True, alpha=0.3)

    _gids_paneles(gids, axes)
    return fig


def plot_pair_window_summary(
    summary,
    full_spread: pd.Series | None = None,
    beta_history: pd.Series | None = None,
    figsize: tuple[float, float] | None = None,
    axes: Sequence[plt.Axes] | None = None,
    gids: dict[str, str] | None = None,
) -> plt.Figure | None:
    """Compara el estado completo del par con su ventana más reciente.

    Tres paneles:

    1. **Spread**: spread completo en línea fina y spread de la ventana
       reciente en línea gruesa, con las bandas ``±1σ`` y ``±2σ``
       calculadas sobre la ventana reciente.
    2. **Hedge ratio**: beta walk-forward (si se aporta) frente al beta
       de la muestra completa y al de la ventana reciente.
    3. **Z-score de la ventana reciente**: spread normalizado con la media
       y desviación de la propia ventana reciente, con los umbrales de
       entrada y salida.

    Parameters
    ----------
    summary : thesis.pair_trading.PairWindowSummary
        Resumen de la ventana reciente.
    full_spread : pd.Series | None
        Spread de la muestra completa; si se omite se usa el spread
        reconstruido con el hedge ratio de la muestra completa.
    beta_history : pd.Series | None
        Serie con el hedge ratio walk-forward para contrastar.
    figsize : tuple
        Tamaño de la figura; por defecto ancho ``figure.figsize`` del estilo.

    Con ``axes`` (secuencia de 3 ejes) dibuja sobre ejes existentes.
    ``gids`` asigna ids SVG a los paneles; claves ``panel0``, ``panel1``, …
    """
    if summary is None or summary.spread.empty:
        print("No hay datos de la ventana reciente para graficar.")
        return

    spread = summary.spread

    fig, axes = _ejes_multi(axes, 3, 3, 1, figsize=_figsize(figsize, 0.9), sharex=False)

    if full_spread is not None and not full_spread.empty:
        axes[0].plot(
            full_spread.index,
            full_spread,
            color="gray",
            linewidth=0.8,
            alpha=0.7,
            label="Spread muestra completa",
        )
    axes[0].plot(
        spread.index,
        spread,
        color=pal.BLUE,
        linewidth=1.6,
        label=f"Spread última ventana ({summary.n_obs} obs.)",
    )

    mu = float(spread.mean())
    sigma = float(spread.std())
    for width, color, alpha in ((sigma, pal.GREEN, 0.18), (2 * sigma, pal.YELLOW, 0.14)):
        axes[0].fill_between(
            spread.index,
            mu - width,
            mu + width,
            color=color,
            alpha=alpha,
        )
    axes[0].axhline(mu, color="black", linewidth=1.2, label=rf"$\mu = {mu:.4f}$")
    axes[0].axhline(mu + 2 * sigma, color=pal.YELLOW, linestyle="--", linewidth=0.9)
    axes[0].axhline(mu - 2 * sigma, color=pal.YELLOW, linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("Spread")
    axes[0].set_title("Spread: muestra completa vs última ventana")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)

    if beta_history is not None and not beta_history.empty:
        axes[1].plot(
            beta_history.index,
            beta_history,
            color=pal.BLUE,
            linewidth=1.0,
            label="Beta walk-forward",
        )
    if summary.full_hedge is not None:
        axes[1].axhline(
            summary.full_hedge.beta,
            color="gray",
            linestyle="--",
            linewidth=1.2,
            label=rf"$\beta$ muestra completa = {summary.full_hedge.beta:.4f}",
        )
    axes[1].axhline(
        summary.hedge.beta,
        color=pal.ROSE,
        linewidth=1.6,
        label=rf"$\beta$ última ventana = {summary.hedge.beta:.4f}",
    )
    axes[1].set_ylabel("Beta")
    axes[1].set_title("Hedge ratio: completo vs ventana reciente")
    axes[1].legend(loc="best")
    axes[1].grid(True, alpha=0.3)

    z_recent = (spread - mu) / sigma if sigma > 0 else spread * np.nan
    axes[2].plot(
        spread.index, z_recent, color=pal.BLUE, linewidth=1.3, label="z-score (ventana)"
    )
    axes[2].axhline(2.0, color=pal.ROSE, linestyle="--", linewidth=1.1, label="±2")
    axes[2].axhline(-2.0, color=pal.ROSE, linestyle="--", linewidth=1.1)
    axes[2].axhline(0.0, color=pal.GREEN, linestyle=":", linewidth=1.1, label="salida")
    axes[2].set_ylabel("z-score")
    axes[2].set_xlabel("Fecha")
    axes[2].set_title("Z-score de la ventana reciente")
    axes[2].legend(loc="best")
    axes[2].grid(True, alpha=0.3)

    # Banda informative con la vida media de la reversión en ambas muestras.
    if summary.ou is not None or summary.full_ou is not None:
        etiqueta = []
        if summary.full_ou is not None:
            etiqueta.append(f"completa: {summary.full_ou.half_life:.1f} sesiones")
        if summary.ou is not None:
            etiqueta.append(f"reciente: {summary.ou.half_life:.1f} sesiones")
        axes[2].set_xlabel(f"Fecha   (vida media OU — {'; '.join(etiqueta)})")

    _gids_paneles(gids, axes)
    return fig
