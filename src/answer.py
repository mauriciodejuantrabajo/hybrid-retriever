"""
Generación RAG: convierte los documentos recuperados en una respuesta con citas.

Acá se cierra el círculo del RAG: el HybridRetriever trae los mejores documentos
y este módulo se los pasa al modelo de chat para que redacte una respuesta
**apoyada solo en ellos y citando con [N]**. Esa es la defensa anti-alucinación:
el modelo no responde de memoria, responde de las fuentes recuperadas, y si no
alcanzan, lo dice.

El chat usa el mismo backend Ollama que los embeddings, para mantener un solo
servicio. El modelo se inyecta, así los tests corren sin red.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from .types import Hit

_CITATION_RE = re.compile(r"\[(\d+)\]")


class ChatClient(Protocol):
    """Cualquier cliente capaz de generar texto a partir de mensajes."""

    def chat(self, messages: list[dict[str, Any]], temperature: float = ...) -> str:
        ...


SYSTEM_PROMPT = (
    "Sos un asistente que responde preguntas usando un conjunto de documentos recuperados. "
    "Respondé ÚNICAMENTE con la información de los fragmentos numerados que se te dan. "
    "Citá cada afirmación con su número entre corchetes, por ejemplo [1] o [2]. "
    "Si los fragmentos no contienen la respuesta, decí claramente que los documentos "
    "no la cubren; no inventes. Respondé en el mismo idioma de la pregunta y sé conciso."
)


@dataclass(frozen=True)
class Source:
    """Una fuente citada en la respuesta (un documento recuperado)."""

    number: int
    doc_id: str
    title: str
    score: float
    excerpt: str


@dataclass(frozen=True)
class Answer:
    """Respuesta generada: texto con citas + las fuentes citables."""

    text: str
    sources: list[Source]


def _build_context(hits: list[Hit]) -> tuple[str, list[Source]]:
    lines: list[str] = []
    sources: list[Source] = []
    for number, hit in enumerate(hits, start=1):
        doc = hit.doc
        head = f" {doc.title}" if doc.title else ""
        lines.append(f"[{number}]{head}: {doc.text}")
        excerpt = doc.text if len(doc.text) <= 240 else doc.text[:237] + "..."
        sources.append(
            Source(
                number=number,
                doc_id=doc.doc_id,
                title=doc.title,
                score=round(hit.score, 4),
                excerpt=excerpt,
            )
        )
    return "\n\n".join(lines), sources


def generate_answer(client: ChatClient, question: str, hits: list[Hit]) -> Answer:
    """Genera una respuesta citada a partir de los documentos recuperados.

    Si no hay documentos recuperados, devuelve un aviso sin llamar al modelo.
    """
    if not hits:
        return Answer(
            text="No encontré documentos relevantes para esa consulta.",
            sources=[],
        )

    context, sources = _build_context(hits)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Documentos recuperados:\n\n{context}\n\n"
                f"Pregunta: {question}\n\n"
                "Respondé citando los documentos con [N]."
            ),
        },
    ]
    text = client.chat(messages)

    # Mostramos solo las fuentes que el modelo realmente citó con [N] (menos ruido).
    # Si no citó ninguna, devolvemos todas las recuperadas como referencia.
    cited = {int(n) for n in _CITATION_RE.findall(text)}
    if cited:
        sources = [s for s in sources if s.number in cited]
    return Answer(text=text, sources=sources)
