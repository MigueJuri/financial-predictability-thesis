import matplotlib as mpl

from thesis import palette as pal


def test_cycle_matches_style():
    style = open("styles/thesis.mplstyle", encoding="utf-8").read()
    for c in pal.CYCLE:
        assert c.lstrip("#") in style


def test_cmaps_registered():
    for name in ("thesis_seq", "thesis_seq_rose", "thesis_div", "thesis_time"):
        assert name in mpl.colormaps


def test_categorical_length():
    assert len(pal.categorical(20)) == 20
