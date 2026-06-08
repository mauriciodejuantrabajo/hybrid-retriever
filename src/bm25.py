"""
Retriever léxico BM25 (Okapi), implementado desde cero y sin dependencias.

BM25 es el estándar de oro de la recuperación por palabras clave: puntúa un
documento por cuántos términos de la consulta contiene, ponderando por
frecuencia del término (TF) y rareza del término en el corpus (IDF), y
normalizando por la longitud del documento. Brilla cuando la respuesta usa las
*mismas palabras* que la pregunta (nombres propios, códigos, siglas) — justo
donde la búsqueda semántica suele patinar.

Fórmula (Okapi BM25), por término t de la consulta:

    score += IDF(t) * (f(t,d) * (k1 + 1)) / (f(t,d) + k1 * (1 - b + b * |d| / avgdl))

con IDF(t) = ln(1 + (N - n(t) + 0.5) / (n(t) + 0.5)), que nunca es negativo.
"""

from __future__ import annotations

import math
from collections import Counter

from .corpus import Doc
from .text import tokenize
from .types import Hit


class BM25Retriever:
    """Índice invertido BM25 sobre un corpus de `Doc`.

    Parámetros clásicos: `k1` controla la saturación de la frecuencia del término
    (1.2–2.0 es habitual) y `b` cuánto se penaliza la longitud del documento
    (0 = nada, 1 = total; 0.75 es el valor por defecto de referencia).
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[Doc] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()       # en cuántos docs aparece cada término
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0

    def __len__(self) -> int:
        return len(self.docs)

    def index(self, docs: list[Doc]) -> None:
        """Construye el índice invertido a partir del corpus."""
        self.docs = list(docs)
        self._doc_tokens = [tokenize(d.text) for d in self.docs]
        self._doc_freqs = [Counter(toks) for toks in self._doc_tokens]
        self._doc_len = [len(toks) for toks in self._doc_tokens]
        self._avgdl = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0

        self._df = Counter()
        for freqs in self._doc_freqs:
            self._df.update(freqs.keys())

        n = len(self.docs)
        self._idf = {
            term: math.log(1 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._df.items()
        }

    def score(self, query: str) -> list[float]:
        """Devuelve el score BM25 de cada documento (en el orden del corpus)."""
        q_terms = tokenize(query)
        scores = [0.0] * len(self.docs)
        if not q_terms or self._avgdl == 0.0:
            return scores

        for term in q_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue  # término que no está en ningún documento
            for i, freqs in enumerate(self._doc_freqs):
                f = freqs.get(term, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avgdl)
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return scores

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        """Devuelve los `top_k` documentos con mayor score BM25 (> 0)."""
        scores = self.score(query)
        ranked = sorted(
            (Hit(doc=self.docs[i], score=s) for i, s in enumerate(scores) if s > 0),
            key=lambda h: h.score,
            reverse=True,
        )
        return ranked[:top_k]
