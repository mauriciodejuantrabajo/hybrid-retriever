"""Tipos compartidos por los retrievers."""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import Doc


@dataclass(frozen=True)
class Hit:
    """Un resultado de recuperación: el documento y su puntaje.

    `score` se interpreta según el retriever que lo produjo (BM25, coseno, RRF o
    score del reranker). Por convención, mayor = más relevante en todos ellos.
    """

    doc: Doc
    score: float
