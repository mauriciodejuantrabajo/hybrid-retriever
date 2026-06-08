"""
HybridRetriever: BM25 + denso → fusión RRF → reranking.

Junta las piezas en el pipeline de recuperación que usan los buscadores serios:

    consulta
       ├── BM25 (léxico)   → top candidatos por palabras clave
       └── Denso (coseno)  → top candidatos por significado
                  │
            RRF (fusión)   → un solo ranking robusto a escalas distintas
                  │
            Reranker       → cross-encoder reordena el puñado final
                  │
              resultados

Por qué gana: BM25 y el denso fallan en casos *distintos* (BM25 no entiende
sinónimos; el denso trae cosas temáticamente cercanas pero off-topic). Unirlos
cubre los huecos del otro, y el reranker corrige el orden mirando consulta y
documento juntos. Esa es, en una frase, la razón de *por qué falla* el RAG con
un solo retriever y cómo se arregla.

Cada etapa es accesible por separado (`bm25`, `dense`, métodos `*_search`) para
poder comparar las tres estrategias lado a lado en el CLI y la app.
"""

from __future__ import annotations

from dataclasses import dataclass

from .bm25 import BM25Retriever
from .corpus import Doc
from .dense import DenseRetriever
from .fusion import reciprocal_rank_fusion
from .llm import Embedder
from .rerank import Reranker, get_reranker
from .types import Hit


@dataclass
class RetrievalConfig:
    """Parámetros del pipeline híbrido."""

    candidates: int = 20   # cuántos candidatos pide cada retriever antes de fusionar
    rrf_k: int = 60        # constante de RRF
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    rerank: bool = True    # aplicar el reranker al final
    top_k: int = 5         # resultados finales a devolver


class HybridRetriever:
    """Orquesta BM25, denso, fusión RRF y reranking sobre un corpus."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.config = config or RetrievalConfig()
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(embedder=embedder)
        self.reranker = reranker if reranker is not None else get_reranker()
        self._indexed = False

    def index(self, docs: list[Doc]) -> None:
        """Indexa el corpus en ambos retrievers."""
        self.bm25.index(docs)
        self.dense.index(docs)
        self._indexed = True

    def _check_indexed(self) -> None:
        if not self._indexed:
            raise RuntimeError("El retriever no tiene corpus indexado. Llamá a index() primero.")

    # --- Estrategias individuales (para comparar) ---

    def bm25_search(self, query: str, top_k: int | None = None) -> list[Hit]:
        self._check_indexed()
        return self.bm25.search(query, top_k=top_k or self.config.top_k)

    def dense_search(self, query: str, top_k: int | None = None) -> list[Hit]:
        self._check_indexed()
        return self.dense.search(query, top_k=top_k or self.config.top_k)

    def fused_search(self, query: str, top_k: int | None = None) -> list[Hit]:
        """BM25 + denso fusionados por RRF, SIN reranking."""
        self._check_indexed()
        cfg = self.config
        bm25_hits = self.bm25.search(query, top_k=cfg.candidates)
        dense_hits = self.dense.search(query, top_k=cfg.candidates)
        fused = reciprocal_rank_fusion(
            [bm25_hits, dense_hits],
            k=cfg.rrf_k,
            weights=[cfg.bm25_weight, cfg.dense_weight],
        )
        return fused[: top_k or cfg.top_k]

    # --- Pipeline híbrido completo ---

    def search(self, query: str, top_k: int | None = None) -> list[Hit]:
        """Pipeline completo: BM25 + denso → RRF → reranking."""
        self._check_indexed()
        cfg = self.config
        k = top_k or cfg.top_k

        # 1) recuperar candidatos por las dos vías y fusionar
        candidates = self.fused_search(query, top_k=cfg.candidates)
        if not cfg.rerank or not candidates:
            return candidates[:k]

        # 2) reordenar el puñado fusionado con el cross-encoder
        return self.reranker.rerank(query, candidates, top_k=k)
