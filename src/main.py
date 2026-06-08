"""
CLI de hybrid-retriever: compara BM25 vs vectorial vs híbrido lado a lado.

Uso:
    python -m src.main --corpus examples/corpus.jsonl "¿por qué falla un RAG?"
    python -m src.main --corpus examples/corpus.jsonl       # modo interactivo
    python -m src.main --corpus examples/corpus.jsonl "..." --no-rerank

El objetivo es VER por qué el híbrido gana: para la misma consulta se imprimen
las tres listas de resultados, así se nota dónde BM25 o el denso fallan solos.
"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .answer import generate_answer
from .corpus import CorpusError, load_jsonl
from .hybrid import HybridRetriever, RetrievalConfig
from .llm import LLMError, OllamaEmbedder
from .rerank import get_reranker
from .types import Hit

# En Windows la salida estándar puede venir en cp1252 y romper al imprimir.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

console = Console()


def _results_table(title: str, hits: list[Hit]) -> Table:
    table = Table(title=title, title_style="bold cyan", show_lines=False, expand=True)
    table.add_column("#", style="dim", width=3, justify="right")
    table.add_column("id", style="magenta", width=5)
    table.add_column("score", justify="right", width=8)
    table.add_column("documento")
    if not hits:
        table.add_row("—", "—", "—", "[dim]sin resultados[/dim]")
        return table
    for rank, hit in enumerate(hits, start=1):
        text = hit.doc.text
        excerpt = text if len(text) <= 90 else text[:87] + "..."
        label = hit.doc.title or excerpt
        table.add_row(str(rank), hit.doc.doc_id, f"{hit.score:.4f}", label)
    return table


def _print_answer(client, query: str, hits: list[Hit]) -> None:
    answer = generate_answer(client, query, hits)
    console.print(Panel(answer.text, title="Respuesta del modelo (RAG híbrido)", border_style="bright_blue"))
    if answer.sources:
        cites = "  ".join(f"[bright_blue][{s.number}][/bright_blue] {s.title or s.doc_id}" for s in answer.sources)
        console.print(f"[dim]Fuentes: {cites}[/dim]\n")


def _compare(
    retriever: HybridRetriever, query: str, top_k: int, client=None
) -> None:
    hybrid_hits = retriever.search(query, top_k)
    if client is not None:
        _print_answer(client, query, hybrid_hits)
    console.print(_results_table("BM25 (léxico)", retriever.bm25_search(query, top_k)))
    console.print(_results_table("Vectorial (semántico)", retriever.dense_search(query, top_k)))
    console.print(_results_table("Híbrido (RRF + rerank)", hybrid_hits))


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Recuperación híbrida BM25 + vectorial + reranking (comparativa)."
    )
    parser.add_argument("--corpus", required=True, help="Ruta al corpus JSONL.")
    parser.add_argument("query", nargs="?", help="Consulta; si se omite, modo interactivo.")
    parser.add_argument("--top-k", type=int, default=5, help="Resultados a mostrar por estrategia.")
    parser.add_argument("--no-rerank", action="store_true", help="Desactiva el reranking final.")
    parser.add_argument("--no-answer", action="store_true", help="No genera respuesta con el modelo (solo retrieval).")
    args = parser.parse_args(argv)

    try:
        docs = load_jsonl(args.corpus)
    except CorpusError as exc:
        console.print(f"[red]Error de corpus:[/red] {exc}")
        return 1

    client = OllamaEmbedder()  # un solo cliente: embeddings + chat
    chat_client = None if args.no_answer else client
    config = RetrievalConfig(top_k=args.top_k, rerank=not args.no_rerank)
    reranker = get_reranker(prefer_cross_encoder=not args.no_rerank)
    retriever = HybridRetriever(embedder=client, reranker=reranker, config=config)

    try:
        with console.status(f"Indexando {len(docs)} documentos…"):
            retriever.index(docs)
    except LLMError as exc:
        console.print(f"[red]Error de Ollama:[/red] {exc}")
        return 1
    console.print(
        f"[green]✓[/green] {len(docs)} documentos indexados de "
        f"[bold]{args.corpus}[/bold]. Reranker: [bold]{type(reranker).__name__}[/bold]\n"
    )

    if args.query:
        try:
            _compare(retriever, args.query, args.top_k, client=chat_client)
        except LLMError as exc:
            console.print(f"[red]Error de Ollama:[/red] {exc}")
            return 1
        return 0

    console.print("[dim]Escribí una consulta. 'salir' para terminar.[/dim]\n")
    while True:
        try:
            query = console.input("[bold cyan]? [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nChau.")
            return 0
        if not query:
            continue
        if query.lower() in {"salir", "exit", "quit"}:
            console.print("Chau.")
            return 0
        try:
            _compare(retriever, query, args.top_k, client=chat_client)
        except LLMError as exc:
            console.print(f"[red]Error de Ollama:[/red] {exc}")
        console.print()


if __name__ == "__main__":
    sys.exit(main())
