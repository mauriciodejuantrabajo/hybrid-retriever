"""
App Streamlit: comparador visual BM25 vs vectorial vs híbrido + reranking.

Para arrancar:
    streamlit run app.py

Cargá un corpus JSONL (o usá el de ejemplo), escribí una consulta y mirá las
tres columnas: dónde gana cada estrategia y por qué el híbrido suele ganar.
Requiere Ollama corriendo para la rama vectorial (`ollama serve`).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.answer import generate_answer
from src.corpus import CorpusError, load_jsonl
from src.hybrid import HybridRetriever, RetrievalConfig
from src.llm import LLMError, OllamaEmbedder
from src.rerank import get_reranker
from src.types import Hit

load_dotenv()

st.set_page_config(page_title="Hybrid Retriever", page_icon="🔎", layout="wide")

# Acentos índigo/violeta sobre fondo oscuro azulado (el resto del tema vive en
# .streamlit/config.toml). Esto pule el hero, la respuesta y los resultados.
st.markdown(
    """
    <style>
      .stApp { background:
        radial-gradient(900px 520px at 10% -10%, rgba(129,140,248,.16), transparent 60%),
        radial-gradient(760px 520px at 100% 0%, rgba(167,139,250,.12), transparent 55%),
        #0d0f1a; }
      .hr-hero {
        border: 1px solid rgba(129,140,248,.28);
        background: linear-gradient(135deg, rgba(28,32,58,.96), rgba(16,18,34,.96));
        border-radius: 18px; padding: 28px 32px; margin-bottom: 22px;
        box-shadow: 0 18px 50px rgba(99,102,241,.10); }
      .hr-hero h1 { margin: 0; font-size: 2.3rem; letter-spacing: -.5px;
        background: linear-gradient(90deg, #c7d2fe, #818cf8 55%, #a78bfa);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
      .hr-hero p { margin: .5rem 0 0; color: #b9c0e8; font-size: 1.02rem; }
      .hr-chips { margin-top: 16px; display: flex; gap: 10px; flex-wrap: wrap; }
      .hr-chip { border: 1px solid rgba(129,140,248,.35); border-radius: 999px;
        padding: 5px 14px; font-size: .82rem; color: #c7d2fe;
        background: rgba(129,140,248,.10); }
      .hr-arrow { color: rgba(129,140,248,.55); align-self: center; }
      .hr-answer {
        border: 1px solid rgba(129,140,248,.30); border-radius: 16px;
        background: linear-gradient(135deg, rgba(30,34,64,.92), rgba(18,20,38,.92));
        padding: 22px 26px; margin: 8px 0 6px; }
      .hr-answer .hr-badge { display:inline-block; font-size:.72rem; font-weight:600;
        letter-spacing:.4px; text-transform:uppercase; color:#c7d2fe;
        border:1px solid rgba(129,140,248,.40); border-radius:999px;
        padding:3px 12px; margin-bottom:12px; background:rgba(129,140,248,.10); }
      .hr-answer .hr-text { color:#e6e8f5; font-size:1.05rem; line-height:1.6; }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: rgba(129,140,248,.18) !important; }
      .stTextInput input { border-color: rgba(129,140,248,.30) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hr-hero">
      <h1>🔎 Hybrid Retriever</h1>
      <p>Recuperación híbrida para RAG — mirá <b>por qué falla</b> un retriever solo
         y cómo el híbrido lo arregla.</p>
      <div class="hr-chips">
        <span class="hr-chip">BM25 · léxico</span>
        <span class="hr-arrow">+</span>
        <span class="hr-chip">Vectorial · semántico</span>
        <span class="hr-arrow">→</span>
        <span class="hr-chip">RRF · fusión</span>
        <span class="hr-arrow">→</span>
        <span class="hr-chip">Cross-encoder · reranking</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

PROJECT_DIR = Path(__file__).parent
# Ruta relativa al proyecto, no absoluta: queda limpia en pantalla y no filtra la
# ruta personal de la máquina. Se resuelve contra PROJECT_DIR al cargar.
DEFAULT_CORPUS = "examples/corpus.jsonl"


@st.cache_resource(show_spinner="Indexando corpus…")
def build_retriever(corpus_path: str, rerank: bool, top_k: int):
    """Indexa el corpus una sola vez por combinación de parámetros (cacheado).

    Devuelve el retriever, el nombre del reranker y un cliente Ollama compartido
    (sirve de embedder para la rama vectorial y de modelo de chat para el RAG).
    """
    path = Path(corpus_path)
    if not path.is_absolute():
        path = PROJECT_DIR / path  # relativa → la resolvemos contra el proyecto
    docs = load_jsonl(path)
    client = OllamaEmbedder()  # un solo cliente: embeddings + chat
    config = RetrievalConfig(top_k=top_k, rerank=rerank)
    reranker = get_reranker(prefer_cross_encoder=rerank)
    retriever = HybridRetriever(embedder=client, reranker=reranker, config=config)
    retriever.index(docs)
    return retriever, type(reranker).__name__, client


def render_hits(hits: list[Hit]) -> None:
    if not hits:
        st.info("Sin resultados.")
        return
    for rank, hit in enumerate(hits, start=1):
        with st.container(border=True):
            head = hit.doc.title or hit.doc.doc_id
            st.markdown(f"**{rank}. {head}**  ·  `{hit.doc.doc_id}`  ·  score `{hit.score:.4f}`")
            st.caption(hit.doc.text)


with st.sidebar:
    st.header("Configuración")
    corpus_path = st.text_input(
        "Corpus JSONL", value=DEFAULT_CORPUS,
        help="Ruta relativa al proyecto o absoluta a un archivo JSONL.",
    )
    top_k = st.slider("Resultados por estrategia (top-k)", 1, 10, 5)
    rerank = st.toggle("Aplicar reranking en el híbrido", value=True)
    answer_on = st.toggle("Generar respuesta con el modelo", value=True)
    st.markdown(
        "La rama **vectorial** y la **respuesta generada** necesitan `ollama serve` "
        "(`nomic-embed-text` para embeddings y un modelo de chat como `llama3.2`). "
        "El **reranking** usa un cross-encoder si `sentence-transformers` está "
        "instalado; si no, un fallback léxico."
    )

query = st.text_input("Consulta", placeholder="¿por qué falla un sistema RAG?")

if query:
    try:
        retriever, reranker_name, client = build_retriever(corpus_path, rerank, top_k)
    except CorpusError as exc:
        st.error(f"Error de corpus: {exc}")
        st.stop()

    try:
        hybrid_hits = retriever.search(query, top_k)

        # Respuesta generada por el modelo, apoyada SOLO en los hits del híbrido.
        if answer_on:
            with st.spinner("Generando respuesta con el modelo…"):
                answer = generate_answer(client, query, hybrid_hits)
            cites = " ".join(
                f"<sup>[{s.number}] {s.title or s.doc_id}</sup>" for s in answer.sources
            )
            st.markdown(
                f"""
                <div class="hr-answer">
                  <span class="hr-badge">Respuesta del modelo · RAG híbrido</span>
                  <div class="hr-text">{answer.text}</div>
                  <div style="margin-top:12px; color:#9aa3d4; font-size:.85rem;">{cites}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(f"Reranker activo: **{reranker_name}**  ·  comparación de retrieval")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.subheader("BM25 (léxico)")
            render_hits(retriever.bm25_search(query, top_k))
        with col2:
            st.subheader("Vectorial (semántico)")
            render_hits(retriever.dense_search(query, top_k))
        with col3:
            st.subheader("Híbrido (RRF + rerank)")
            render_hits(hybrid_hits)
    except LLMError as exc:
        st.error(f"Error de Ollama: {exc}. ¿Está corriendo `ollama serve`?")
else:
    st.markdown(
        """
        <div style="border:1px dashed rgba(129,140,248,.35); border-radius:14px;
             padding:22px 26px; background:rgba(129,140,248,.06); color:#b9c0e8;">
          <b style="color:#c7d2fe;">Escribí una consulta arriba</b> para obtener una
          respuesta del modelo y comparar las tres estrategias de retrieval lado a
          lado. Probá una donde las palabras exactas y el significado no coinciden —
          ahí se ve la diferencia.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("###### Consultas de ejemplo")
    cols = st.columns(3)
    ejemplos = [
        ("por qué falla un RAG", "BM25 se pierde el doc correcto; el denso lo recupera."),
        ("coche eléctrico", "“coche” aparece en otro doc; mirá cómo reordena el rerank."),
        ("reranking cross-encoder", "término exacto: BM25 acierta de una."),
    ]
    for col, (q, why) in zip(cols, ejemplos):
        with col:
            with st.container(border=True):
                st.markdown(f"**`{q}`**")
                st.caption(why)
