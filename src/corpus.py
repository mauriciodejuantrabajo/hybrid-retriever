"""
Corpus de documentos a recuperar: una unidad simple `Doc` y utilidades de carga.

El retriever no sabe de dónde salen los textos: trabaja sobre una lista de `Doc`.
Esto desacopla la recuperación de la fuente (PDF, .md, base de datos, etc.). Para
el demo cargamos un corpus de ejemplo en JSONL, pero `load_jsonl` sirve para
cualquier colección que tengas en ese formato.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


class CorpusError(RuntimeError):
    """Error al cargar o validar un corpus."""


@dataclass(frozen=True)
class Doc:
    """Un documento recuperable.

    `doc_id` identifica de forma única el documento dentro del corpus; lo usan
    los retrievers para fusionar resultados sin depender del orden de la lista.
    """

    doc_id: str
    text: str
    title: str = ""

    def __post_init__(self) -> None:
        if not self.doc_id:
            raise CorpusError("Cada Doc necesita un doc_id no vacío.")


def load_jsonl(path: str | Path) -> list[Doc]:
    """Carga un corpus desde un archivo JSONL (un objeto JSON por línea).

    Cada línea debe tener al menos `id` y `text`; `title` es opcional. Se
    ignoran las líneas en blanco para tolerar archivos con saltos finales.
    """
    path = Path(path)
    if not path.exists():
        raise CorpusError(f"No existe el archivo de corpus: {path}")

    docs: list[Doc] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CorpusError(f"JSON inválido en la línea {line_no}: {exc}") from exc
        doc_id = str(obj.get("id", "")).strip()
        text = str(obj.get("text", "")).strip()
        if not doc_id or not text:
            raise CorpusError(f"La línea {line_no} necesita 'id' y 'text' no vacíos.")
        if doc_id in seen:
            raise CorpusError(f"doc_id duplicado en la línea {line_no}: {doc_id!r}.")
        seen.add(doc_id)
        docs.append(Doc(doc_id=doc_id, text=text, title=str(obj.get("title", "")).strip()))

    if not docs:
        raise CorpusError(f"El corpus {path} no tiene documentos.")
    return docs
