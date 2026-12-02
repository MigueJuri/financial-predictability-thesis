"""Paleta de colores de la tesis.

Base: paleta *Bright* de Paul Tol (apta para daltonismo y para escala de
grises).  Los dos colores protagonistas son ``BLUE`` y ``ROSE``; el resto se
usa solo cuando una figura necesita más de dos series.

Roles:

========  ===========  ===============================================
Color     Hex          Rol
========  ===========  ===============================================
BLUE      ``#4477AA``  serie principal (activo A, estrategia, modelo)
ROSE      ``#EE6677``  contraste directo (activo B, benchmark, alternativa)
GREEN     ``#228833``  ganancia, positivo, banda ±1σ
YELLOW    ``#CCBB44``  aviso, zona intermedia, banda ±2σ
CYAN      ``#66CCEE``  tercera serie o resaltado suave
PURPLE    ``#AA3377``  cuarta serie, uso esporádico
GREY      ``#BBBBBB``  referencias, rejilla, series de fondo
========  ===========  ===============================================

El ciclo por defecto de ``styles/thesis.mplstyle`` usa los mismos siete colores
en este orden, de modo que ``C0``…``C6`` coinciden con ellos.
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap, to_rgb

BLUE = "#4477AA"
ROSE = "#EE6677"
GREEN = "#228833"
YELLOW = "#CCBB44"
CYAN = "#66CCEE"
PURPLE = "#AA3377"
GREY = "#BBBBBB"

#: Variantes oscuras para texto o líneas que deben destacar sobre bandas.
BLUE_DARK = "#2F5580"
ROSE_DARK = "#B8404F"
GREEN_DARK = "#1B6626"

#: Neutros para ejes, referencias y texto.
INK = "#222222"
GRID = "#666666"
#: Fondo (papel): separadores, celdas vacías y bordes entre barras.
PAPER = "#FFFFFF"

#: Ciclo por defecto (idéntico a ``axes.prop_cycle`` del estilo).
CYCLE: list[str] = [BLUE, ROSE, GREEN, YELLOW, CYAN, PURPLE, GREY]

#: Categorías adicionales (variantes oscuras) cuando hacen falta más de siete.
_EXTRA: list[str] = [BLUE_DARK, ROSE_DARK, GREEN_DARK, "#88772A", "#3A8FB0", "#6E1F4D"]


def _mix(color: str, other: str, t: float) -> tuple[float, float, float]:
    a, b = to_rgb(color), to_rgb(other)
    return tuple((1 - t) * x + t * y for x, y in zip(a, b))  # type: ignore[return-value]


def categorical(n: int) -> list[str]:
    """Devuelve ``n`` colores categóricos: ciclo base y luego variantes."""
    pool = CYCLE[:6] + _EXTRA + [GREY]
    out = [pool[i % len(pool)] for i in range(n)]
    return out


#: Divergente azul–blanco–rosa (centro blanco; para correlaciones y signos).
CMAP_DIV = LinearSegmentedColormap.from_list(
    "thesis_div", [BLUE_DARK, BLUE, "#FFFFFF", ROSE, ROSE_DARK]
)

#: Secuencial claro → azul oscuro (densidades, matrices de magnitud).
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "thesis_seq", ["#EAF1F8", "#A9C4E0", BLUE, BLUE_DARK, "#1B2F4A"]
)

#: Secuencial claro → rojo oscuro (matrices de correlación de Pearson).
CMAP_SEQ_ROSE = LinearSegmentedColormap.from_list(
    "thesis_seq_rose", ["#FCEBED", "#F6B3BB", ROSE, ROSE_DARK, "#5C1F28"]
)

#: Secuencial azul → rosa (variable temporal en scatters coloreados por fecha).
CMAP_TIME = LinearSegmentedColormap.from_list(
    "thesis_time", [BLUE_DARK, BLUE, ROSE, ROSE_DARK]
)


def register() -> None:
    """Registra los mapas de color para usarlos por nombre (``cmap="thesis_div"``)."""
    import matplotlib as mpl

    for cm in (CMAP_DIV, CMAP_SEQ, CMAP_SEQ_ROSE, CMAP_TIME):
        try:
            mpl.colormaps.register(cm)
        except ValueError:  # ya registrado
            pass


register()
