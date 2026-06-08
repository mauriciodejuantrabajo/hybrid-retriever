"""
Tokenización ligera y compartida para la parte léxica (BM25).

A propósito es simple y sin dependencias: minúsculas, separa por caracteres no
alfanuméricos y descarta una lista corta de stopwords ES/EN. Para un retriever
léxico esto alcanza y mantiene los tests 100% deterministas. La parte semántica
(embeddings) NO pasa por acá: trabaja sobre el texto crudo.
"""

from __future__ import annotations

import re

# Stopwords mínimas ES/EN: bajan el ruido de BM25 sin necesitar NLTK.
_STOPWORDS = {
    # Español
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "y",
    "o", "a", "en", "que", "con", "por", "para", "es", "son", "se", "su", "sus",
    "al", "lo", "como", "más", "pero", "este", "esta", "estos", "estas",
    # Inglés
    "the", "a", "an", "of", "and", "or", "to", "in", "is", "are", "for", "on",
    "with", "as", "by", "that", "this", "these", "those", "be", "it",
}

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Parte el texto en tokens en minúscula, sin puntuación ni stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    if keep_stopwords:
        return tokens
    return [t for t in tokens if t not in _STOPWORDS]
