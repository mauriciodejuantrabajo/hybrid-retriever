"""
Retriever semántico (denso): embeddings + similitud coseno.

A diferencia de BM25, no busca palabras iguales sino *significado parecido*:
"auto" recupera un documento que habla de "vehículo" aunque no compartan ninguna
palabra. Esa es su fortaleza (sinónimos, paráfrasis) y también su debilidad
(puede traer algo "temáticamente cercano" pero que no responde la pregunta) —
por eso lo combinamos con BM25.

La matriz de embeddings se normaliza una vez al indexar, así la similitud coseno
es un simple producto matriz·vector. Con NumPy alcanza para miles de documentos.
"""

from __future__ import annotations

import numpy as np

from .corpus import Doc
from .llm import Embedder, get_embedder
from .types import Hit


class DenseRetriever:
    """Recuperación por similitud coseno sobre embeddings de los documentos."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or get_embedder()
        self.docs: list[Doc] = []
        self._matrix: np.ndarray | None = None  # (n_docs, dim), filas normalizadas

    def __len__(self) -> int:
        return len(self.docs)

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # evita dividir por cero en vectores nulos
        return matrix / norms

    def index(self, docs: list[Doc]) -> None:
        """Embedea e indexa el corpus."""
        self.docs = list(docs)
        if not self.docs:
            self._matrix = None
            return
        embeddings = self.embedder.embed([d.text for d in self.docs])
        self._matrix = self._normalize(np.asarray(embeddings, dtype=np.float32))

    def search(self, query: str, top_k: int = 10) -> list[Hit]:
        """Devuelve los `top_k` documentos más similares a la consulta."""
        if self._matrix is None or not self.docs:
            return []
        q = self.embedder.embed([query])[0]
        q_vec = self._normalize(np.asarray([q], dtype=np.float32))[0]
        scores = self._matrix @ q_vec  # coseno (todo normalizado)
        k = min(top_k, len(self.docs))
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [Hit(doc=self.docs[i], score=float(scores[i])) for i in top_idx]
