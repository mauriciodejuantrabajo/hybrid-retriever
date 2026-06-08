"""Tests de BM25: ranking léxico determinista, sin red."""

from __future__ import annotations

from src.bm25 import BM25Retriever


def test_bm25_ranks_documento_con_termino_arriba(docs):
    bm25 = BM25Retriever()
    bm25.index(docs)
    hits = bm25.search("gato sillón", top_k=4)
    assert hits[0].doc.doc_id == "a"  # el del gato gana
    assert hits[0].score > 0


def test_bm25_ignora_terminos_fuera_del_corpus(docs):
    bm25 = BM25Retriever()
    bm25.index(docs)
    # "elefante" no está en ningún doc: no debe romper ni puntuar nada.
    assert bm25.search("elefante", top_k=4) == []


def test_bm25_idf_no_es_negativo_para_termino_comun():
    # Un término en todos los documentos no debe dar score negativo (IDF >= 0).
    from src.corpus import Doc

    bm25 = BM25Retriever()
    bm25.index([Doc(doc_id=str(i), text="comun palabra rara" + str(i)) for i in range(5)])
    scores = bm25.score("comun")
    assert all(s >= 0 for s in scores)


def test_bm25_query_vacia_da_scores_cero(docs):
    bm25 = BM25Retriever()
    bm25.index(docs)
    assert bm25.score("") == [0.0] * len(docs)


def test_bm25_documento_corto_con_termino_supera_a_largo_sin_el(docs):
    bm25 = BM25Retriever()
    bm25.index(docs)
    hits = bm25.search("perro parque", top_k=4)
    assert hits[0].doc.doc_id == "b"
