"""``ax=``/``axes=`` y ``gids=`` opcionales de los ``plot_*`` de :mod:`thesis.plotting`."""

from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from thesis.plotting import plot_equity, plot_pair_overview, plot_spread


@pytest.fixture(autouse=True)
def _cerrar_figuras():
    yield
    plt.close("all")


@pytest.fixture
def spread() -> pd.Series:
    idx = pd.bdate_range("2020-01-01", periods=60)
    return pd.Series(np.sin(np.linspace(0, 6, 60)), index=idx)


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg")
    return buf.getvalue()


def test_plot_spread_dibuja_en_el_eje_dado(spread) -> None:
    fig, (ax0, ax1) = plt.subplots(2, 1)
    out = plot_spread(spread, ax=ax1)
    assert out is fig
    assert len(ax1.lines) >= 2
    assert not ax0.lines
    assert len(plt.get_fignums()) == 1


def test_plot_spread_gids_aparecen_en_el_svg(spread) -> None:
    fig = plot_spread(spread, gids={"spread": "serie-spread", "media": "serie-media"})
    svg = _svg(fig)
    assert 'id="serie-spread"' in svg
    assert 'id="serie-media"' in svg


def test_gids_de_lista_se_numeran(spread) -> None:
    from types import SimpleNamespace

    ou = SimpleNamespace(mu=0.0, sigma_eq=0.5, half_life=10.0)
    fig = plot_spread(spread, ou_params=ou, gids={"bandas": "banda"})
    svg = _svg(fig)
    assert 'id="banda-0"' in svg and 'id="banda-8"' in svg


def test_sin_ax_ni_gids_mantiene_el_comportamiento(spread) -> None:
    fig = plot_spread(spread)
    assert fig is not None and len(fig.axes) == 1


def test_plot_equity_en_eje_dado() -> None:
    idx = pd.bdate_range("2020-01-01", periods=30)
    res = pd.DataFrame(
        {"equity": np.linspace(1, 1.2, 30), "gross_return": np.full(30, 0.006)}, index=idx
    )
    fig, ax = plt.subplots()
    out = plot_equity(res, ax=ax, gids={"neto": "eq-neto"})
    assert out is fig
    assert 'id="eq-neto"' in _svg(fig)


def test_multipanel_acepta_axes_y_gids_por_panel(spread) -> None:
    prices = pd.DataFrame(
        {"A": np.linspace(10, 12, 60), "B": np.linspace(20, 21, 60)}, index=spread.index
    )
    fig, axes = plt.subplots(2, 1)
    out = plot_pair_overview(prices, spread, "A", "B", axes=axes, gids={"panel1": "p-spread"})
    assert out is fig
    assert 'id="p-spread"' in _svg(fig)


def test_multipanel_rechaza_numero_de_ejes_incorrecto(spread) -> None:
    prices = pd.DataFrame({"A": 1.0, "B": 2.0}, index=spread.index)
    _, ax = plt.subplots()
    with pytest.raises(ValueError):
        plot_pair_overview(prices, spread, "A", "B", axes=[ax])
