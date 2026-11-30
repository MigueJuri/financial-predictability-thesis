# %% [markdown]
# # Ventana de entrada de la regresión ridge y la LSTM
#
# Esquema de la entrada de ambos modelos (Cap. de volatilidad): cada barra de
# 30 minutos aporta un vector u_k con 20 componentes principales; la ventana
# reúne las 13 barras de cada uno de los 13 días previos (169 vectores), es
# decir, una matriz de 20 x 169.  Al cierre del día t predice y_t = ln sigma_{t+1}.
# Se guarda en ``figures/esquema_ventana_entrada/ventana_entrada.pdf``.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

_HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
_ROOT = next(p for p in (_HERE, *_HERE.parents) if (p / "styles").is_dir())

STYLE = _ROOT / "styles" / "thesis.mplstyle"
plt.style.use(STYLE)
W = plt.rcParams["figure.figsize"][0]  # \textwidth en pulgadas

FIG_DIR = _ROOT / "figures" / "esquema_ventana_entrada"
FIG_DIR.mkdir(parents=True, exist_ok=True)

N_PC, N_BARS, N_DAYS = 20, 13, 13
EDGE = "#2B303A"
DAY_A, DAY_B = "#C6D9EC", "#E3ECF6"  # días alternados
CUR = "#EE6677"                      # barra actual u_k
OUT = "#F6C8CF"


# %%
def brace(ax, x0, x1, y, text, *, up=False, h=0.07, va=None):
    """Llave horizontal de x0 a x1 a la altura y, con texto."""
    s = 1 if up else -1
    ax.plot([x0, x0, x1, x1], [y, y + s * h, y + s * h, y], color=EDGE, lw=0.7)
    xm = (x0 + x1) / 2
    ax.plot([xm, xm], [y + s * h, y + s * 2 * h], color=EDGE, lw=0.7)
    ax.text(xm, y + s * 2.6 * h, text, ha="center",
            va=va or ("bottom" if up else "top"))


def draw() -> plt.Figure:
    x_max, y_max = W, 2.55
    fig = plt.figure(figsize=(x_max, y_max), layout="none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, x_max)
    ax.set_ylim(0, y_max)
    ax.set_aspect("equal")
    ax.axis("off")

    # --- Matriz U_k: 20 filas x 169 columnas, agrupadas por día ---
    x0, y0 = 0.62, 0.55
    cw, ch = 0.0185, 0.062           # ancho de columna y alto de fila
    gap = 0.022                      # separación entre días
    day_w = N_BARS * cw
    h = N_PC * ch
    xs = []
    for d in range(N_DAYS):
        xd = x0 + d * (day_w + gap)
        color = DAY_A if d % 2 == 0 else DAY_B
        ax.add_patch(Rectangle((xd, y0), day_w, h, facecolor=color,
                               edgecolor=EDGE, lw=0.6, zorder=2))
        for b in range(1, N_BARS):
            ax.plot([xd + b * cw] * 2, [y0, y0 + h], color="white",
                    lw=0.35, zorder=3)
        xs.append(xd)
    x_end = xs[-1] + day_w
    for r in range(1, N_PC):
        for xd in xs:
            ax.plot([xd, xd + day_w], [y0 + r * ch] * 2, color="white",
                    lw=0.25, zorder=3)

    # Columna actual u_k (última barra del día t).
    xk = x_end - cw
    ax.add_patch(Rectangle((xk, y0), cw, h, facecolor=CUR, edgecolor=EDGE,
                           lw=0.6, zorder=4))
    # Primera columna u_{k-168}.
    ax.add_patch(Rectangle((x0, y0), cw, h, facecolor="none", edgecolor=EDGE,
                           lw=0.9, zorder=4))

    # Etiquetas de días.
    y_lab = y0 + h + 0.06
    for d, lab in [(0, r"$t-12$"), (N_DAYS - 2, r"$t-1$"),
                   (N_DAYS - 1, r"$t$")]:
        ax.text(xs[d] + day_w / 2, y_lab, lab, ha="center", va="bottom",
                fontsize=10)
    ax.text((xs[1] + xs[N_DAYS - 3] + day_w) / 2, y_lab, r"$\cdots$",
            ha="center", va="bottom", fontsize=10)
    ax.text(x0 - 0.14, y_lab, "día", ha="right", va="bottom", fontsize=10)

    # Llaves.
    brace(ax, x0, x_end, y0 - 0.05,
          r"ventana $U_k$: 13 días $\times$ 13 barras $=169$ vectores")
    brace(ax, xs[-1], x_end, y0 + h + 0.36,
          r"13 barras de 30\,min", up=True, h=0.05)
    # Llave vertical: 20 componentes.
    xb = x0 - 0.06
    ax.plot([xb, xb - 0.06, xb - 0.06, xb], [y0, y0, y0 + h, y0 + h],
            color=EDGE, lw=0.7)
    ax.plot([xb - 0.06, xb - 0.12], [y0 + h / 2] * 2, color=EDGE, lw=0.7)
    ax.text(xb - 0.16, y0 + h / 2, "20 componentes\nprincipales", ha="right",
            va="center", multialignment="center", fontsize=10, rotation=90)

    # Rótulos de columnas extremas.
    ax.text(x0 + cw / 2, y0 + h + 0.36, r"$\mathbf{u}_{k-168}$", ha="center",
            va="bottom", fontsize=10)
    ax.plot([x0 + cw / 2] * 2, [y0 + h + 0.01, y0 + h + 0.34], color=EDGE,
            lw=0.5, ls=":")

    # --- Zoom de u_k ---
    zx, zy, zw, zh = x_end + 0.32, y0 + 0.08, 0.17, h - 0.16
    ax.add_patch(Rectangle((zx, zy), zw, zh, facecolor=CUR, edgecolor=EDGE,
                           lw=0.7, zorder=2, alpha=0.55))
    for r in range(1, N_PC):
        ax.plot([zx, zx + zw], [zy + r * zh / N_PC] * 2, color="white",
                lw=0.35, zorder=3)
    for yy, lab in [(zy + zh - zh / (2 * N_PC), r"$u_k^{(1)}$"),
                    (zy + zh / 2, r"$\vdots$"),
                    (zy + zh / (2 * N_PC), r"$u_k^{(20)}$")]:
        ax.text(zx + zw + 0.05, yy, lab, ha="left", va="center", fontsize=9)
    ax.plot([x_end, zx], [y0 + h, zy + zh], color=EDGE, lw=0.5, ls="--")
    ax.plot([x_end, zx], [y0, zy], color=EDGE, lw=0.5, ls="--")
    ax.text(zx + zw / 2, zy + zh + 0.06, r"$\mathbf{u}_k\in\mathbb{R}^{20}$",
            ha="center", va="bottom", fontsize=10)

    # --- Salida ---
    ox = zx + zw + 0.78
    oy = y0 + h / 2
    ax.add_patch(FancyArrowPatch(
        (zx + zw + 0.42, oy), (ox, oy),
        arrowstyle="-|>,head_length=3.8,head_width=2.3",
        color=EDGE, lw=0.9, mutation_scale=1.0, zorder=2))
    ax.text(ox + 0.05, oy, r"$\hat y_t$", ha="left", va="center")
    ax.text((zx + zw + 0.42 + ox) / 2, oy + 0.08, "modelo", ha="center",
            va="bottom", fontsize=9)
    ax.text(ox + 0.05, oy - 0.25, r"(día $t+1$)", ha="left", va="center",
            fontsize=9)

    # Flecha temporal: orden de lectura de la LSTM.
    ya = 0.10
    ax.add_patch(FancyArrowPatch(
        (x0, ya), (x_end, ya),
        arrowstyle="-|>,head_length=3.8,head_width=2.3",
        color=EDGE, lw=0.7, mutation_scale=1.0, zorder=2))
    ax.text(x_end + 0.06, ya, "tiempo", ha="left", va="center", fontsize=10)
    return fig


fig = draw()
fig.savefig(FIG_DIR / "ventana_entrada.pdf")
plt.show()
