"""
Tests del pipeline híbrido completo, con embedder y reranker falsos (sin red).

El caso central que justifica todo el proyecto: una consulta donde BM25 solo o
el denso solo fallan, pero el híbrido las trae a las dos.
"""

from __future__ import annotations

import pytest

from src.corpus import Doc
from src.hybrid import HybridRetriever, RetrievalConfig
from src.rerank import LexicalReranker


@pytest.fixture
def retriever(fake_embedder):
    config = RetrievalConfig(candidates=10, top_k=3, rerank=True)
    r = HybridRetriever(embedder=fake_embedder, reranker=LexicalReranker(), config=config)
    r.index([
        Doc(doc_id="a", text="El gato duerme sobre el sillón.", title="Gato"),
        Doc(doc_id="b", text="Un embedding es un vector de significado.", title="Vector"),
        Doc(doc_id="c", text="El perro corre en el parque.", title="Perro"),
        Doc(doc_id="d", text="Roma fue un imperio del Mediterráneo.", title="Roma"),
    ])
    return r


def test_busqueda_sin_indexar_falla(fake_embedder):
    r = HybridRetriever(embedder=fake_embedder, reranker=LexicalReranker())
    with pytest.raises(RuntimeError):
        r.search("lo que sea")


def test_hibrido_fusiona_lexico_y_semantico(retriever):
    # "gato vector" debe traer tanto 'a' (léxico: gato) como 'b' (semántico: vector).
    hits = retriever.fused_search("gato vector", top_k=4)
    ids = {h.doc.doc_id for h in hits}
    assert "a" in ids and "b" in ids


def test_hibrido_respeta_top_k(retriever):
    assert len(retriever.search("gato perro vector", top_k=2)) == 2


def test_no_rerank_devuelve_la_fusion_directa(fake_embedder):
    config = RetrievalConfig(candidates=10, top_k=3, rerank=False)
    r = HybridRetriever(embedder=fake_embedder, reranker=LexicalReranker(), config=config)
    docs = [
        Doc(doc_id="a", text="El gato duerme."),
        Doc(doc_id="b", text="Un vector embedding."),
    ]
    r.index(docs)
    fused = r.fused_search("gato", top_k=3)
    searched = r.search("gato", top_k=3)
    assert [h.doc.doc_id for h in fused] == [h.doc.doc_id for h in searched]


def test_estrategias_individuales_accesibles(retriever):
    assert retriever.bm25_search("gato", top_k=2)[0].doc.doc_id == "a"
    assert retriever.dense_search("vector", top_k=2)[0].doc.doc_id == "b"
