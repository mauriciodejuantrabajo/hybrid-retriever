"""Tests de la fusión RRF: combina rankings por posición, no por score."""

from __future__ import annotations

from src.corpus import Doc
from src.fusion import reciprocal_rank_fusion
from src.types import Hit


def _hit(doc_id: str, score: float) -> Hit:
    return Hit(doc=Doc(doc_id=doc_id, text=f"texto {doc_id}"), score=score)


def test_rrf_premia_al_que_sale_arriba_en_ambas_listas():
    # 'x' es 1º en una lista y 2º en la otra; 'y' y 'z' aparecen en una sola.
    lista_a = [_hit("x", 9.0), _hit("y", 8.0)]
    lista_b = [_hit("z", 0.9), _hit("x", 0.8)]
    fused = reciprocal_rank_fusion([lista_a, lista_b], k=60)
    assert fused[0].doc.doc_id == "x"


def test_rrf_ignora_la_escala_de_los_scores():
    # Aunque 'big' tenga un score enorme, lo que cuenta es su posición (2ª).
    lista_a = [_hit("top", 0.01), _hit("big", 9999.0)]
    fused = reciprocal_rank_fusion([lista_a], k=60)
    assert fused[0].doc.doc_id == "top"


def test_rrf_score_es_suma_de_reciprocos():
    fused = reciprocal_rank_fusion([[_hit("a", 1.0)], [_hit("a", 1.0)]], k=60)
    # 'a' es 1º en ambas listas: 1/61 + 1/61.
    assert abs(fused[0].score - (2 / 61)) < 1e-9


def test_rrf_respeta_los_pesos():
    lista_a = [_hit("a", 1.0)]
    lista_b = [_hit("b", 1.0)]
    fused = reciprocal_rank_fusion([lista_a, lista_b], k=60, weights=[5.0, 1.0])
    assert fused[0].doc.doc_id == "a"  # la lista A pesa más


def test_rrf_valida_largo_de_weights():
    import pytest

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([[_hit("a", 1.0)]], weights=[1.0, 2.0])
