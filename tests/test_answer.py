"""Tests de la generación RAG con un cliente de chat falso (sin red)."""

from __future__ import annotations

from src.answer import generate_answer
from src.corpus import Doc
from src.types import Hit


class FakeChat:
    """Cliente de chat de mentira: devuelve texto fijo y guarda el prompt."""

    def __init__(self) -> None:
        self.last_messages = None

    def chat(self, messages, temperature: float = 0.2) -> str:
        self.last_messages = messages
        return "Según los documentos, el retriever importa más que el modelo [1]."


def _hits() -> list[Hit]:
    return [
        Hit(doc=Doc(doc_id="d05", text="Mejorar la recuperación importa más.", title="RAG"), score=0.9),
        Hit(doc=Doc(doc_id="d14", text="recall@k mide el retrieval.", title="Eval"), score=0.5),
    ]


def test_genera_respuesta_con_fuentes_numeradas():
    # El FakeChat cita [1]: la fuente devuelta es la del primer documento.
    answer = generate_answer(FakeChat(), "¿qué importa en un RAG?", _hits())
    assert "retriever" in answer.text
    assert answer.sources[0].number == 1
    assert answer.sources[0].doc_id == "d05"
    assert answer.sources[0].title == "RAG"


def test_pasa_contexto_numerado_al_modelo():
    client = FakeChat()
    generate_answer(client, "¿qué importa?", _hits())
    user_msg = client.last_messages[-1]["content"]
    assert "[1]" in user_msg and "[2]" in user_msg
    assert "Mejorar la recuperación" in user_msg


def test_sin_hits_no_llama_al_modelo():
    client = FakeChat()
    answer = generate_answer(client, "lo que sea", [])
    assert answer.sources == []
    assert client.last_messages is None  # no se invocó el chat


def test_solo_devuelve_las_fuentes_citadas():
    # El FakeChat cita solo [1]: la fuente [2] no debe aparecer en el resultado.
    answer = generate_answer(FakeChat(), "¿qué importa?", _hits())
    assert [s.number for s in answer.sources] == [1]


def test_sin_citas_devuelve_todas_las_fuentes():
    class NoCite(FakeChat):
        def chat(self, messages, temperature: float = 0.2) -> str:
            return "Una respuesta sin ninguna cita."

    answer = generate_answer(NoCite(), "¿qué importa?", _hits())
    assert [s.number for s in answer.sources] == [1, 2]  # fallback: todas
