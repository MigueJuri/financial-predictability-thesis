#!/usr/bin/env python3
"""Consulta el ledger de resultados desde la terminal (sin tokens ni red).

Mismos subcomandos y salida que ``scripts/ledger.py buscar|ver`` del repo de
la defensa, para que los dos repos consulten igual.

Uso:
    python3 scripts/ledger_query.py buscar sharpe lstm            # solo 'published', máx. 20 filas
    python3 scripts/ledger_query.py buscar r2 --cap Volatilidad --todos -n 40
    python3 scripts/ledger_query.py ver d2c7d901b8c8a175

Los términos de ``buscar`` se buscan (sin mayúsculas, todos a la vez) en capítulo,
experimento, modelo, métrica, código y notas.  ``--thesis-repo`` elige otra raíz
con ``.thesis/`` (por defecto, ``THESIS_REPO_DIR`` o la raíz de este repo).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis.results import LedgerConfig

CAMPOS = ("chapter", "experiment", "model", "metric_name", "code_path", "notes", "baseline", "asset")


def ledger(thesis_repo: str | None = None) -> dict[str, dict]:
    """``result_id`` → registro, leído del sidecar JSON del ledger."""
    path = Path(LedgerConfig.from_thesis_repo(thesis_repo).sidecar_path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("records", [])
    return {r["result_id"]: r for r in data}


def buscar(a: argparse.Namespace) -> int:
    terms = [t.lower() for t in a.terminos]
    filas = []
    for r in ledger(a.thesis_repo).values():
        if not a.todos and r.get("status") != "published":
            continue
        if a.cap and a.cap.lower() not in str(r.get("chapter", "")).lower():
            continue
        heno = " ".join(str(r.get(k, "")) for k in CAMPOS).lower()
        if all(t in heno for t in terms):
            filas.append(r)
    if not filas:
        print("Sin resultados" + ("" if a.todos else " publicados (probá --todos)"))
        return 1
    print(
        f"{'result_id':16}  {'capítulo':12} {'experimento':18} {'modelo':22} "
        f"{'métrica':26} {'valor':>12} unidad  estado"
    )
    for r in filas[: a.n]:
        try:
            v = f"{float(r['metric_value']):.4g}"
        except (TypeError, ValueError):
            v = str(r["metric_value"])[:12]
        u = "" if r.get("unit") == "unknown" else r.get("unit", "")
        print(
            f"{r['result_id']:16}  {str(r['chapter'])[:12]:12} {str(r['experiment'])[:18]:18} "
            f"{str(r['model'])[:22]:22} {str(r['metric_name'])[:26]:26} {v:>12} {u[:6]:6}  "
            f"{r['status'][:4]}"
        )
    if len(filas) > a.n:
        print(f"… {len(filas) - a.n} más (afiná los términos o -n)")
    return 0


def ver(a: argparse.Namespace) -> int:
    r = ledger(a.thesis_repo).get(a.result_id)
    if not r:
        print(f"ERROR: {a.result_id} no está en el ledger")
        return 1
    for k, v in r.items():
        if v not in ("unknown", "", None):
            print(f"{k:18} {v}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--thesis-repo", default=None, help="Raíz con .thesis/results-ledger.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("buscar")
    b.add_argument("terminos", nargs="+")
    b.add_argument("--cap")
    b.add_argument("--todos", action="store_true")
    b.add_argument("-n", type=int, default=20)
    b.set_defaults(f=buscar)
    v = sub.add_parser("ver")
    v.add_argument("result_id")
    v.set_defaults(f=ver)
    a = ap.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    raise SystemExit(main())
