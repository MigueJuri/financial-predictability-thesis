#!/usr/bin/env python3
"""Completa metadatos de las filas heredadas del ledger sin tocar ids ni valores.

- Filas en formato largo (``metric_name == "value"``): la etiqueta guardada en
  ``model`` (``"alpha (q=0.10)"``) se separa en ``metric_name`` y ``model``;
  un contexto que es una unidad (``"(USD)"``) pasa a ``unit``.
- ``unit``: si es ``unknown`` se infiere con las reglas del adapter genérico
  (:func:`thesis.results_adapters._infer_unit`); si la última palabra de la
  métrica está en ``_METRIC_UNITS`` se usa esa unidad.
- ``status``: cada fila pasa por :func:`thesis.results.validate_record`, que
  promueve a ``published`` los ids de ``ledger/published.txt``.

Conserva ``result_id``, ``metric_value`` y el resto de la procedencia.  Es
idempotente.

Uso
---
::

    python scripts/fix_ledger_metadata.py [--thesis-repo RUTA] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis.results import _UNKNOWN, LedgerConfig, ResultRecord, validate_record
from thesis.results_adapters import (
    _METRIC_UNITS,
    _UNIT_LABELS,
    _infer_unit,
    _split_label,
)
from thesis.results_ledger import merge_records_into_ledger


def fix_record(rec: ResultRecord) -> ResultRecord:
    """Devuelve ``rec`` con ``metric_name``/``model``/``unit``/``status`` completados."""
    data = rec.to_dict()
    if data["metric_name"] == "value" and data["model"] not in (_UNKNOWN, "", None):
        metric, context = _split_label(str(data["model"]))
        data["metric_name"] = metric
        data["model"] = _UNKNOWN
        if context is not None:
            if context in _UNIT_LABELS:
                data["unit"] = _UNIT_LABELS[context]
            else:
                data["model"] = context
    last = str(data["metric_name"]).split()[-1] if data["metric_name"] else ""
    if last in _METRIC_UNITS:
        data["unit"] = _METRIC_UNITS[last]
    elif data.get("unit") in (_UNKNOWN, "", None):
        data["unit"] = _infer_unit(str(data["metric_name"]), data["metric_value"])
    validated, _ = validate_record(ResultRecord(**data))
    # ``validate_record`` fecharía hoy las filas sin fecha: se conserva la original.
    return ResultRecord(**{**validated.to_dict(), "execution_date": rec.execution_date})


def _load_records(path: Path) -> list[ResultRecord]:
    """Filas del sidecar JSON (guarda todos los campos, a diferencia del markdown)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("records", [])
    known = ResultRecord.__dataclass_fields__
    return [ResultRecord(**{k: v for k, v in item.items() if k in known}) for item in data]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Completa metadatos del ledger.")
    parser.add_argument("--thesis-repo", default=None, help="Raíz del repo con .thesis/")
    parser.add_argument("--dry-run", action="store_true", help="No escribir en disco")
    args = parser.parse_args(argv)

    cfg = LedgerConfig.from_thesis_repo(args.thesis_repo)
    if not Path(cfg.sidecar_path).exists():
        print(f"ERROR: no existe {cfg.sidecar_path}", file=sys.stderr)
        return 1

    records = _load_records(Path(cfg.sidecar_path))
    fixed = [fix_record(r) for r in records]
    cambios = Counter()
    for old, new in zip(records, fixed):
        for campo in ("metric_name", "model", "unit", "status"):
            if getattr(old, campo) != getattr(new, campo):
                cambios[campo] += 1

    summary = merge_records_into_ledger(fixed, cfg, dry_run=args.dry_run)
    print(
        json.dumps(
            {
                "records": len(records),
                "cambios": dict(cambios),
                "status": dict(Counter(r.status for r in fixed)),
                "unit_unknown": sum(r.unit == _UNKNOWN for r in fixed),
                "written": summary["written"],
                "ledger": summary["ledger_path"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
