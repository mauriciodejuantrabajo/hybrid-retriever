"""
Fusión de rankings con RRF (Reciprocal Rank Fusion).

Problema: BM25 y el retriever denso devuelven scores en escalas distintas e
incomparables (BM25 va de 0 a ∞; el coseno, de -1 a 1). No se pueden sumar
directamente. RRF resuelve esto elegantemente: ignora los scores y se queda solo
con la *posición* (rank) de cada documento en cada lista. Un documento que sale
arriba en varias listas sube; uno que sale en una sola, menos.

    RRF(d) = Σ_listas  1 / (k + rank_lista(d))      (rank 1-based)

`k` (por convención 60) amortigua el peso de las primeras posiciones para que un
solo retriever no domine. Es el método de fusión por defecto en buscadores
híbridos modernos por ser robusto y sin hiperparámetros que calibrar.
"""

from __future__ import annotations

from .types import Hit


def reciprocal_rank_fusion(
    rankings: list[list[Hit]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[Hit]:
    """Fusiona varias listas de Hits en un único ranking por RRF.

    `rankings` es una lista de listas ya ordenadas (mejor primero). `weights`
    permite dar más peso a un retriever que a otro (mismo largo que `rankings`);
    por defecto todos pesan 1. El score de salida es el puntaje RRF acumulado.
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights debe tener el mismo largo que rankings.")

    scores: dict[str, float] = {}
    docs: dict[str, Hit] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, hit in enumerate(ranking, start=1):
            doc_id = hit.doc.doc_id
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (k + rank)
            docs.setdefault(doc_id, hit)  # guardamos el Doc; el score viejo se descarta

    fused = [Hit(doc=docs[doc_id].doc, score=score) for doc_id, score in scores.items()]
    fused.sort(key=lambda h: h.score, reverse=True)
    return fused
