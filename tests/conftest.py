"""Fixtures y dobles de prueba compartidos: sin red ni Ollama real."""

from __future__ import annotations

import pytest

from src.corpus import Doc


class FakeEmbedder:
    """Embedder determinista: vector por keywords, para testear el denso sin red.

    Cada texto se mapea a un vector según menciona o no ciertas palabras clave.
    Así controlamos exactamente qué documentos quedan "cerca" de qué consulta.
    """

    KEYWORDS = ("gato", "perro", "vector", "embedding")

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for t in texts:
            low = t.lower()
            vec = [1.0 if kw in low else 0.0 for kw in self.KEYWORDS]
            if not any(vec):
                vec = [0.01, 0.01, 0.01, 0.01]  # evita el vector nulo
            vectors.append(vec)
        return vectors


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def docs() -> list[Doc]:
    return [
        Doc(doc_id="a", text="El gato duerme todo el día sobre el sillón.", title="Gato"),
        Doc(doc_id="b", text="El perro corre feliz en el parque grande.", title="Perro"),
        Doc(doc_id="c", text="Un embedding es un vector que representa significado.", title="Vector"),
        Doc(doc_id="d", text="La historia de Roma abarca siglos de imperio.", title="Roma"),
    ]
