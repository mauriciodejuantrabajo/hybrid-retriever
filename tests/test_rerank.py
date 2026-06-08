"""Tests del reranking: el fallback léxico y la selección de reranker."""

from __future__ import annotations

from src.corpus import Doc
from src.rerank import LexicalReranker, get_reranker
from src.types import Hit


def _hit(doc_id: str, text: str) -> Hit:
    return Hit(doc=Doc(doc_id=doc_id, text=text), score=0.0)


def test_lexical_reranker_sube_el_mas_relevante():
    hits = [
        _hit("off", "Roma fue un imperio antiguo del Mediterráneo."),
        _hit("on", "El reranking con cross-encoder mejora la relevancia del retrieval."),
    ]
    reranked = LexicalReranker().rerank("reranking cross-encoder relevancia", hits, top_k=2)
    assert reranked[0].doc.doc_id == "on"


def test_lexical_reranker_respeta_top_k():
    hits = [_hit(str(i), f"texto numero {i}") for i in range(5)]
    assert len(LexicalReranker().rerank("texto", hits, top_k=2)) == 2


def test_lexical_reranker_con_lista_vacia():
    assert LexicalReranker().rerank("algo", [], top_k=5) == []


def test_get_reranker_sin_cross_encoder_cae_a_lexical():
    # Pedimos explícitamente no usar cross-encoder: debe devolver el fallback.
    assert isinstance(get_reranker(prefer_cross_encoder=False), LexicalReranker)


def test_lexical_reranker_sin_solapamiento_conserva_orden_de_fusion():
    # Consulta sin términos en común con los docs: el reranker no debe colapsar a
    # cero ni reordenar al azar, sino respetar el orden (y magnitud) de la fusión.
    hits = [
        Hit(doc=Doc(doc_id="a", text="alfa beta gamma"), score=0.9),
        Hit(doc=Doc(doc_id="b", text="delta epsilon"), score=0.5),
    ]
    reranked = LexicalReranker().rerank("xyz qwerty", hits, top_k=2)
    assert [h.doc.doc_id for h in reranked] == ["a", "b"]  # orden preservado
    assert reranked[0].score > 0  # no colapsó a cero
