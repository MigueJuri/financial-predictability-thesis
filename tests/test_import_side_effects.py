"""Importar :mod:`thesis` no debe tener efectos colaterales globales."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

_ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "PYTHONPATH": str(_ROOT / "src"),
        "THESIS_REPO_DIR": str(tmp_path),
        "MPLBACKEND": "Agg",
    }
    env.pop("THESIS_PUBLISH_RESULTS", None)
    return subprocess.run(
        [sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, check=False
    )


def test_import_no_parchea_savefig_ni_semilla(tmp_path):
    code = (
        "import numpy as np\n"
        "s0 = np.random.get_state()[1].copy()\n"
        "from matplotlib.figure import Figure\n"
        "orig = Figure.savefig\n"
        "import thesis, thesis.plotting, thesis.results\n"
        "assert Figure.savefig is orig, 'savefig parcheado al importar'\n"
        "assert (np.random.get_state()[1] == s0).all(), 'semilla global cambiada'\n"
    )
    res = _run(code, tmp_path)
    assert res.returncode == 0, res.stderr


def test_atexit_no_publica_por_defecto(tmp_path):
    code = (
        "from thesis.results import publish\n"
        "publish('btc', {'metrics_df': __import__('pandas').DataFrame("
        "{'model': ['a'], 'value': [1.0]})}, auto_commit=False)\n"
    )
    res = _run(code, tmp_path)
    assert res.returncode == 0, res.stderr
    assert not (tmp_path / ".thesis").exists()


def test_instalar_year_axis_idempotente_y_reversible():
    from matplotlib.figure import Figure

    from thesis.plotting import desinstalar_year_axis, instalar_year_axis

    orig = Figure.savefig
    try:
        instalar_year_axis()
        parcheado = Figure.savefig
        instalar_year_axis()
        assert Figure.savefig is parcheado
        assert parcheado is not orig
    finally:
        desinstalar_year_axis()
    assert Figure.savefig is orig
