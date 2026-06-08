"""Tests de carga/validación del corpus JSONL."""

from __future__ import annotations

import pytest

from src.corpus import CorpusError, Doc, load_jsonl


def test_load_jsonl_ok(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(
        '{"id": "1", "text": "hola mundo", "title": "Saludo"}\n'
        "\n"  # línea en blanco: se ignora
        '{"id": "2", "text": "otro doc"}\n',
        encoding="utf-8",
    )
    docs = load_jsonl(p)
    assert [d.doc_id for d in docs] == ["1", "2"]
    assert docs[0].title == "Saludo"


def test_load_jsonl_rechaza_duplicados(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id": "1", "text": "a"}\n{"id": "1", "text": "b"}\n', encoding="utf-8")
    with pytest.raises(CorpusError, match="duplicado"):
        load_jsonl(p)


def test_load_jsonl_rechaza_sin_text(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"id": "1"}\n', encoding="utf-8")
    with pytest.raises(CorpusError):
        load_jsonl(p)


def test_load_jsonl_archivo_inexistente(tmp_path):
    with pytest.raises(CorpusError, match="No existe"):
        load_jsonl(tmp_path / "nope.jsonl")


def test_doc_sin_id_falla():
    with pytest.raises(CorpusError):
        Doc(doc_id="", text="algo")
