> **Idioma / Language:** **English** · [Español](README.es.md)

# 🔎 hybrid-retriever

**Hybrid retrieval for RAG: BM25 (lexical) + vector search (semantic) + cross-encoder reranking**, plus a **generated answer with citations** over what was retrieved. Built from scratch, with a comparator that lets you *see why* a single retriever fails and why the hybrid fixes it.

---

## The problem

Most RAG systems use **a single retriever**, and when they hallucinate, the language model usually isn't to blame: it's that **the retriever pulled the wrong chunks**. And each strategy fails in a different way:

- **BM25 (keyword search)** is precise with names, acronyms and exact terms… but it **doesn't understand synonyms**. If you ask for "electric car" and the document says "battery-powered vehicle", it won't find it.
- **Vector search (semantic)** understands meaning and synonyms… but sometimes pulls things that are **topically close yet off-topic**, and it misses literal terms (a product code, a surname).

Each one covers the other's blind spot. The question isn't *which* to use, but *how to combine them well*.

## The solution

A retrieval pipeline like the ones serious search engines use:

```
        query
           ├── BM25 (lexical)  → candidates by keywords
           └── Dense (cosine)  → candidates by meaning
                      │
                RRF (fusion)   → a single ranking, robust to different scales
                      │
                Reranking      → a cross-encoder reorders the final handful
                      │
              Generation       → the model answers citing only what was retrieved
                      │
            answer + sources
```

1. **BM25** and **dense** each retrieve their best candidates.
2. **Reciprocal Rank Fusion (RRF)** combines them using only each document's *position* (not the raw scores, which live on incomparable scales). A document that ranks high in both lists rises.
3. A **cross-encoder** reads query and document **together** and reorders that final handful far more precisely than the fast retrievers.
4. The **chat model** writes the answer relying **only on the retrieved documents and citing with `[N]`** — the anti-hallucination defense: if the sources aren't enough, it says so instead of making things up.

Every retrieval piece is hand-implemented (Okapi BM25, RRF, cosine similarity) so you understand the *why*, not just the *how*.

## Why it matters (the case that proves it)

With the example corpus, the query **"why does a RAG fail"**:

- **BM25** ranks *"Retrieval evaluation"* on top (it contains the words "fail"/"retrieval") and **misses** *"Symptoms of a failing RAG"*, which talks about "hallucinates" and "irrelevant" without using the same words.
- The **dense retriever** does capture that document by meaning.
- The **hybrid** brings both, and reranking puts the most relevant one on top.

That's, in one sentence, *why RAG fails* with a single retriever — and how it's fixed.

## Demo

### Terminal comparator

```bash
python -m src.main --corpus examples/corpus.jsonl "why does a RAG fail"
```

Prints the **generated answer with citations** and below it **three side-by-side tables** (BM25 / vector / hybrid) for the same query, so you see where each one wins. With no query argument, it enters interactive mode. `--no-answer` shows retrieval only; `--no-rerank` disables reranking.

### Visual app (Streamlit)

```bash
streamlit run app.py
```

Three comparison columns, a `top-k` slider and a reranking toggle.

> The **vector** branch needs Ollama running (`ollama serve`). **BM25** and fusion work with no network.

## Architecture

| Module | Role |
|--------|-----|
| [src/corpus.py](src/corpus.py) | `Doc` and JSONL corpus loading (the source is swappable). |
| [src/bm25.py](src/bm25.py) | **Okapi BM25** from scratch: inverted index, IDF, length normalization. |
| [src/dense.py](src/dense.py) | **Semantic** retriever: embeddings + cosine similarity with NumPy. |
| [src/fusion.py](src/fusion.py) | **Reciprocal Rank Fusion**: combines rankings by position, not by score. |
| [src/rerank.py](src/rerank.py) | **Reranking**: real cross-encoder (optional) with a deterministic *lexical fallback*. |
| [src/hybrid.py](src/hybrid.py) | `HybridRetriever`: orchestrates the four stages and exposes each separately. |
| [src/answer.py](src/answer.py) | **RAG generation**: answer with `[N]` citations grounded only in what was retrieved. |
| [src/llm.py](src/llm.py) | The single point that touches the network: embeddings and chat via Ollama. |
| [app.py](app.py) · [src/main.py](src/main.py) | Streamlit app and comparison CLI. |

### On reranking without heavy dependencies

The reranker has a decoupled interface with **two implementations**:

- **`CrossEncoderReranker`** — a real cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) if you have `sentence-transformers` installed.
- **`LexicalReranker`** — a deterministic fallback based on term overlap, so the project **runs and is tested without downloading models or touching the network**.

`get_reranker()` picks automatically. To enable the real cross-encoder:

```bash
pip install sentence-transformers
```

## Installation

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

For the vector branch, with [Ollama](https://ollama.com) installed:

```bash
ollama pull nomic-embed-text
ollama serve
```

## Tests

```bash
pytest -q
```

32 tests, **all with mocks: no network, no Ollama, deterministic**. They cover BM25 (ranking, non-negative IDF, terms outside the corpus), the dense retriever (cosine, top-k), RRF (fusion by position, weights), reranking (lexical fallback, no collapse to zero without overlap), RAG generation (numbered citations, doesn't call the model with no documents) and the full hybrid pipeline (combined lexical+semantic case).

## Stack

Python · NumPy · Okapi BM25 (own) · RRF (own) · Ollama embeddings + chat · cross-encoder (sentence-transformers, optional) · Streamlit · Rich · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
