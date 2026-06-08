"""Tests del retriever denso con un embedder falso: sin Ollama ni red."""

from __future__ import annotations

from src.dense import DenseRetriever


def test_dense_recupera_por_significado(docs, fake_embedder):
    dense = DenseRetriever(embedder=fake_embedder)
    dense.index(docs)
    # "vector embedding" cae cerca del doc 'c' por las keywords del FakeEmbedder.
    hits = dense.search("vector embedding", top_k=4)
    assert hits[0].doc.doc_id == "c"


def test_dense_score_es_coseno_acotado(docs, fake_embedder):
    dense = DenseRetriever(embedder=fake_embedder)
    dense.index(docs)
    hits = dense.search("gato", top_k=4)
    assert all(-1.0001 <= h.score <= 1.0001 for h in hits)


def test_dense_sin_indexar_devuelve_vacio(fake_embedder):
    dense = DenseRetriever(embedder=fake_embedder)
    assert dense.search("lo que sea", top_k=4) == []


def test_dense_respeta_top_k(docs, fake_embedder):
    dense = DenseRetriever(embedder=fake_embedder)
    dense.index(docs)
    assert len(dense.search("gato perro vector", top_k=2)) == 2
