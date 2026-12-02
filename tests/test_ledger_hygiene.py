"""Metadatos del adapter genérico y lista versionada de resultados publicados."""

from __future__ import annotations

import pandas as pd
import pytest

from thesis import results
from thesis.results import (
    ResultRecord,
    derive_result_id,
    load_published_ids,
    validate_record,
)
from thesis.results_adapters import ADAPTERS, _infer_unit, _split_label


@pytest.mark.parametrize(
    ("label", "esperado"),
    [
        ("alpha (q=0.10)", ("alpha", "q=0.10")),
        ("resid_ma (Pico P1 (2014-04-04))", ("resid_ma", "Pico P1 (2014-04-04)")),
        ("weighted_purity", ("weighted_purity", None)),
        ("(solo contexto)", ("(solo contexto)", None)),
    ],
)
def test_split_label(label, esperado) -> None:
    assert _split_label(label) == esperado


@pytest.mark.parametrize(
    ("nombre", "valor", "unidad"),
    [
        ("sharpe", 0.5, "adimensional"),
        ("total_return", 2.7, "fracción"),
        ("Media anualizada", "9.94%", "%"),
        ("pearson_m_tau1008", 0.2, "adimensional"),
        ("MI KSG", 0.8, "nats"),
        ("ou_half_life", 40.0, "sesiones"),
        ("close", 452.2, "USD"),
        ("ou_mu", 0.01, "unknown"),
    ],
)
def test_infer_unit(nombre, valor, unidad) -> None:
    assert _infer_unit(nombre, valor) == unidad


def test_formato_largo_separa_metrica_y_conserva_el_id() -> None:
    df = pd.DataFrame(
        {"model": ["alpha (q=0.10)", "piso Q10 (USD)"], "value": [-17.2, 148999.0]}
    )
    recs = ADAPTERS["btc/btc"]("btc/btc", {"metrics_df": df, "sample_size": 979})
    alpha, piso = recs
    assert (alpha.metric_name, alpha.model) == ("alpha", "q=0.10")
    assert (piso.metric_name, piso.model, piso.unit) == ("piso Q10", "unknown", "USD")
    assert alpha.sample_size == 979
    # Mismo id que antes de separar la etiqueta (metric_name="value").
    assert alpha.result_id == derive_result_id(
        chapter=alpha.chapter,
        experiment="btc",
        metric_name="value",
        model="alpha (q=0.10)",
        fingerprint={"row": 0, "metric": "value"},
    )


def test_formato_ancho_toma_n_de_la_fila() -> None:
    df = pd.DataFrame({"model": ["Estrategia"], "sharpe": [0.5], "n": [1200]})
    recs = ADAPTERS["pair_trading/practical"]("pair_trading/practical", {"metrics_df": df})
    sharpe = next(r for r in recs if r.metric_name == "sharpe")
    assert sharpe.sample_size == 1200
    assert sharpe.unit == "adimensional"


def test_validate_promueve_los_ids_listados(tmp_path, monkeypatch) -> None:
    rec = ResultRecord(
        result_id="abcdef0123456789",
        chapter="Bitcoin",
        experiment="btc",
        metric_name="beta",
        metric_value=5.8,
    )
    lista = tmp_path / "published.txt"
    monkeypatch.setattr(results, "PUBLISHED_IDS_PATH", lista)
    assert validate_record(rec)[0].status == "candidate"

    lista.write_text("# comentario\nabcdef0123456789  # Bitcoin · beta\n", encoding="utf-8")
    assert load_published_ids(lista) == frozenset({"abcdef0123456789"})
    assert validate_record(rec)[0].status == "published"


def test_validate_no_promueve_si_faltan_campos(tmp_path, monkeypatch) -> None:
    lista = tmp_path / "published.txt"
    lista.write_text("abcdef0123456789\n", encoding="utf-8")
    monkeypatch.setattr(results, "PUBLISHED_IDS_PATH", lista)
    rec = ResultRecord(result_id="abcdef0123456789", chapter="unknown", metric_name="beta",
                       metric_value=1.0)
    assert validate_record(rec)[0].status == "candidate"
