#!/usr/bin/env python3
"""Detecta qué resultados ``candidate`` del ledger cita el texto de la tesis.

Ni la tesis ni la defensa citan ``result_id``: el vínculo se reconstruye
buscando el valor de cada resultado en el ``.tex`` de su capítulo.  Para cada
valor numérico se prueban sus redondeos a 1–4 decimales (y ×100, como
porcentaje) y se clasifica la coincidencia:

- **fuerte**: la cifra escrita tiene ≥ 3 dígitos significativos;
- **contexto**: tiene 2 dígitos y la misma línea contiene un token del modelo
  o de la métrica (p. ej. ``FRT`` o ``Sharpe``);
- las coincidencias de 1–2 dígitos sin contexto se descartan.

Por defecto solo escribe un informe para revisarlo.  Con ``--apply`` agrega
a ``ledger/published.txt`` los ids con coincidencia unívoca (la cifra no la
reclama otro resultado del mismo capítulo); con ``--ids ARCHIVO`` agrega en
cambio los ids listados en ese archivo (uno por línea).

Uso
---
::

    python scripts/ledger_mark_cited.py --tesis RUTA/Latex [--report informe.md]
    python scripts/ledger_mark_cited.py --tesis RUTA/Latex --apply
    python scripts/ledger_mark_cited.py --ids revisados.txt --apply

``--tesis`` puede omitirse si ``THESIS_LATEX_DIR`` está definida.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thesis.results import PUBLISHED_IDS_PATH, LedgerConfig, load_published_ids

#: Capítulo del ledger → archivos de ``chapters/`` donde se informan sus cifras.
CHAPTER_TEX: dict[str, tuple[str, ...]] = {
    "PER": ("Predictibility.tex",),
    "Momentum": ("Predictibility.tex",),
    "Momentum-Volatilidad": ("Predictibility.tex",),
    "Moving Average Distance": ("Predictibility.tex",),
    "Sharpe": ("Predictibility.tex",),
    "Pair Trading": ("PairTrading.tex",),
    "SPY": ("MarketProp.tex", "HME.tex"),
    "Bitcoin": ("BTC.tex",),
    "Trend Following": ("Strategies.tex",),
    "Volatilidad": ("Volatility.tex",),
}

_STOP = {"de", "del", "la", "el", "en", "y", "con", "por", "sin", "the", "and", "unknown"}


@dataclass(frozen=True)
class Hit:
    result_id: str
    chapter: str
    metric: str
    model: str
    value: str
    written: str
    kind: str  # "fuerte" | "contexto"
    file: str
    line: int
    context: str


def _to_float(value: object) -> float | None:
    text = str(value).strip().replace(",", "")
    pct = text.endswith("%")
    text = text.rstrip("%").strip()
    try:
        x = float(text)
    except ValueError:
        return None
    return x / 100 if pct else x


def _sig_digits(text: str) -> int:
    digits = re.sub(r"[^0-9]", "", text).lstrip("0")
    return len(digits)


def _renderings(x: float) -> set[str]:
    """Cifras con que la tesis podría escribir ``x`` (valor y porcentaje)."""
    out = set()
    for base in (x, 100 * x) if abs(x) <= 10 else (x,):
        for d in range(5):
            s = f"{abs(base):.{d}f}"
            if float(s) == 0.0:
                continue
            out.add(s)
    return out


def _tokens(*texts: str) -> set[str]:
    toks = set()
    for t in texts:
        for tok in re.split(r"[\s_–\-(),=/|:]+", str(t)):
            tok = tok.strip().lower()
            if len(tok) >= 3 and tok not in _STOP and not tok.replace(".", "").isdigit():
                toks.add(tok)
    return toks


def _tex_lines(root: Path, names: tuple[str, ...]) -> list[tuple[str, int, str]]:
    lines = []
    for name in names:
        path = root / "chapters" / name
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            if line.lstrip().startswith("%"):
                continue
            lines.append((f"chapters/{name}", i, line))
    return lines


def find_hits(records: list[dict], tesis: Path) -> list[Hit]:
    """Coincidencias fuertes o con contexto de cada record ``candidate``."""
    cache: dict[tuple[str, ...], list[tuple[str, int, str]]] = {}
    hits: list[Hit] = []
    for r in records:
        if r.get("status") != "candidate":
            continue
        x = _to_float(r.get("metric_value"))
        if x is None or x == 0:
            continue
        names = CHAPTER_TEX.get(r.get("chapter", ""))
        if not names:
            continue
        lines = cache.setdefault(names, _tex_lines(tesis, names))
        toks = _tokens(r.get("model", ""), r.get("metric_name", ""))
        for written in sorted(_renderings(x), key=len, reverse=True):
            sig = _sig_digits(written)
            if sig < 2:
                continue
            pat = re.compile(rf"(?<![\d.]){re.escape(written)}(?![\d])")
            for file, n, line in lines:
                if not pat.search(line):
                    continue
                low = line.lower()
                if sig >= 3:
                    kind = "fuerte"
                elif any(t in low for t in toks):
                    kind = "contexto"
                else:
                    continue
                m = pat.search(line)
                ctx = line[max(0, m.start() - 60) : m.end() + 40].strip()
                hits.append(
                    Hit(r["result_id"], r["chapter"], r["metric_name"], str(r.get("model", "")),
                        str(r["metric_value"]), written, kind, file, n, ctx)
                )
    return hits


def unambiguous(hits: list[Hit]) -> dict[str, list[Hit]]:
    """Ids cuyas cifras (archivo, línea, cifra) no reclama ningún otro id."""
    owners: dict[tuple[str, int, str], set[str]] = defaultdict(set)
    for h in hits:
        owners[(h.file, h.line, h.written)].add(h.result_id)
    by_id: dict[str, list[Hit]] = defaultdict(list)
    for h in hits:
        if len(owners[(h.file, h.line, h.written)]) == 1:
            by_id[h.result_id].append(h)
    return by_id


def write_report(hits: list[Hit], path: Path) -> None:
    unique = unambiguous(hits)
    by_id: dict[str, list[Hit]] = defaultdict(list)
    for h in hits:
        by_id[h.result_id].append(h)
    lines = [
        "# Resultados del ledger citados en la tesis",
        "",
        f"{len(by_id)} ids con coincidencias; {len(unique)} unívocos (los que agrega `--apply`).",
        "",
        "| unívoco | result_id | capítulo | métrica | modelo | valor | cifra | tipo | dónde | contexto |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for rid, hs in sorted(by_id.items(), key=lambda kv: (kv[1][0].chapter, kv[1][0].metric)):
        for h in hs:
            ctx = h.context.replace("|", "\\|")
            lines.append(
                f"| {'sí' if rid in unique else 'no'} | `{rid}` | {h.chapter} | {h.metric} | "
                f"{h.model} | {h.value} | {h.written} | {h.kind} | {h.file}:{h.line} | {ctx} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_ids(ids: dict[str, str], path: Path = PUBLISHED_IDS_PATH) -> int:
    """Agrega ``{id: comentario}`` a la lista versionada; devuelve cuántos son nuevos."""
    current = load_published_ids(path)
    nuevos = {k: v for k, v in ids.items() if k not in current}
    if not nuevos:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "" if path.exists() else (
        "# result_id que cita la tesis; validate_record los publica.\n"
        "# Mantener con scripts/ledger_mark_cited.py.\n"
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(header)
        for rid, comment in sorted(nuevos.items(), key=lambda kv: kv[1]):
            f.write(f"{rid}  # {comment}\n")
    return len(nuevos)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Marca como publicados los resultados citados.")
    parser.add_argument("--tesis", default=os.environ.get("THESIS_LATEX_DIR"),
                        help="Raíz del LaTeX de la tesis (con chapters/)")
    parser.add_argument("--thesis-repo", default=None, help="Raíz del repo con .thesis/")
    parser.add_argument("--report", default=str(_ROOT / "outputs" / "ledger_citados.md"))
    parser.add_argument("--apply", action="store_true",
                        help="Agregar los ids unívocos (o los de --ids) a ledger/published.txt")
    parser.add_argument("--ids", default=None, help="Archivo con ids revisados a mano")
    args = parser.parse_args(argv)

    cfg = LedgerConfig.from_thesis_repo(args.thesis_repo)
    records = json.loads(Path(cfg.sidecar_path).read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = records.get("records", [])
    by_rid = {r["result_id"]: r for r in records}

    if args.ids:
        ids = {}
        for line in Path(args.ids).read_text(encoding="utf-8").splitlines():
            rid = line.split("#", 1)[0].strip()
            if rid and rid in by_rid:
                r = by_rid[rid]
                ids[rid] = f"{r['chapter']} · {r['metric_name']} · {r.get('model', '')}"
        n = append_ids(ids) if args.apply else 0
        print(json.dumps({"ids": len(ids), "agregados": n}, ensure_ascii=False))
        return 0

    if not args.tesis:
        print("ERROR: falta --tesis o THESIS_LATEX_DIR", file=sys.stderr)
        return 1
    hits = find_hits(records, Path(args.tesis))
    report = Path(args.report)
    write_report(hits, report)
    unique = unambiguous(hits)
    summary = {
        "ids_con_coincidencias": len({h.result_id for h in hits}),
        "ids_univocos": len(unique),
        "informe": str(report),
    }
    if args.apply:
        ids = {
            rid: f"{hs[0].chapter} · {hs[0].metric} · {hs[0].model} · {hs[0].file}:{hs[0].line}"
            for rid, hs in unique.items()
        }
        summary["agregados"] = append_ids(ids)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
