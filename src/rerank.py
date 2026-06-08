"""
Reranking: el segundo paso que arregla lo que la recuperación rápida no ve.

BM25 y el denso son retrievers *bi-encoder*: codifican consulta y documento por
separado, lo que es barato pero pierde el matiz de cómo se relacionan. Un
**cross-encoder** lee el par (consulta, documento) JUNTOS y predice directamente
qué tan relevante es ese documento para esa consulta. Es mucho más preciso pero
caro, así que el patrón estándar es:

    recuperar rápido muchos candidatos (BM25 + denso + RRF)  →
    reordenar con el cross-encoder solo ese puñado.

Acá ese cross-encoder es opcional: si `sentence-transformers` está instalado, se
usa un modelo real (`cross-encoder/ms-marco-MiniLM-L-6-v2`). Si no, caemos a un
reranker léxico determinista (solapamiento de términos) para que la librería
funcione y se testee sin descargar modelos ni tocar la red. La interfaz es la
misma, así que el resto del sistema no cambia.
"""

from __future__ import annotations

import os
from typing import Protocol

from .text import tokenize
from .types import Hit


class Reranker(Protocol):
    """Reordena candidatos según su relevancia para la consulta."""

    def rerank(self, query: str, hits: list[Hit], top_k: int) -> list[Hit]:
        ...


class LexicalReranker:
    """Reranker de respaldo: puntúa por solapamiento de términos consulta↔doc.

    No es un cross-encoder real, pero es determinista, sin dependencias y captura
    la intuición central del reranking (mirar consulta y documento juntos). Sirve
    de fallback y hace los tests reproducibles. Usa el coeficiente de Jaccard
    sobre los tokens, con un pequeño empujón por densidad de coincidencias.
    """

    def rerank(self, query: str, hits: list[Hit], top_k: int = 10) -> list[Hit]:
        q_terms = set(tokenize(query))
        rescored: list[tuple[int, Hit]] = []
        for position, hit in enumerate(hits):
            d_terms = set(tokenize(hit.doc.text))
            if q_terms and d_terms:
                inter = len(q_terms & d_terms)
                union = len(q_terms | d_terms)
                jaccard = inter / union
                coverage = inter / len(q_terms)  # cuántos términos de la query aparecen
                overlap = jaccard + 0.5 * coverage
            else:
                overlap = 0.0
            # Combinamos el solapamiento léxico con el score de fusión que ya traía
            # el hit: si no hay solapamiento (overlap=0), no colapsamos a cero sino
            # que conservamos el orden y la magnitud de la fusión RRF previa.
            score = overlap + hit.score
            rescored.append((position, Hit(doc=hit.doc, score=score)))
        # Orden por score; ante empate se respeta el orden de entrada (ya rankeado).
        rescored.sort(key=lambda item: (-item[1].score, item[0]))
        return [hit for _, hit in rescored[:top_k]]


class CrossEncoderReranker:
    """Reranker con un cross-encoder real de `sentence-transformers`.

    Carga perezosa del modelo (la primera llamada descarga/instancia). Pensado
    para cuando querés calidad de verdad y podés permitirte la dependencia.
    """

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv(
            "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder  # import perezoso

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, hits: list[Hit], top_k: int = 10) -> list[Hit]:
        if not hits:
            return []
        model = self._ensure_model()
        pairs = [(query, hit.doc.text) for hit in hits]
        scores = model.predict(pairs)
        rescored = [Hit(doc=hit.doc, score=float(s)) for hit, s in zip(hits, scores)]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k]


def get_reranker(prefer_cross_encoder: bool = True) -> Reranker:
    """Devuelve un cross-encoder si `sentence-transformers` está disponible.

    Si la librería no está instalada (o se pide explícitamente no usarla), cae al
    `LexicalReranker`. Así el proyecto arranca sin modelos pesados pero mejora
    solo con instalar el extra `pip install sentence-transformers`.
    """
    if prefer_cross_encoder:
        try:
            import sentence_transformers  # noqa: F401

            return CrossEncoderReranker()
        except ImportError:
            pass
    return LexicalReranker()
