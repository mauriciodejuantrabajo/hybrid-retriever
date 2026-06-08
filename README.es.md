> **Idioma / Language:** [English](README.md) · **Español**

# 🔎 hybrid-retriever

**Recuperación híbrida para RAG: BM25 (léxico) + búsqueda vectorial (semántica) + reranking con cross-encoder**, y una **respuesta generada con citas** sobre lo recuperado. Implementado desde cero, con un comparador que te deja *ver por qué falla* un retriever solo y por qué el híbrido lo arregla.

---

## El problema

La mayoría de los sistemas RAG usan **un solo retriever** y cuando alucinan, la culpa no suele ser del modelo de lenguaje: es que **el retriever trajo los fragmentos equivocados**. Y cada estrategia falla de una forma distinta:

- **BM25 (búsqueda por palabras clave)** es preciso con nombres, siglas y términos exactos… pero **no entiende sinónimos**. Si preguntás por "coche eléctrico" y el documento dice "vehículo a batería", no lo encuentra.
- **Búsqueda vectorial (semántica)** entiende el significado y los sinónimos… pero a veces trae cosas **temáticamente cercanas pero off-topic**, y se le escapan los términos literales (un código de producto, un apellido).

Cada uno tapa el hueco del otro. La pregunta no es *cuál* usar, sino *cómo combinarlos bien*.

## La solución

Un pipeline de recuperación de los que usan los buscadores serios:

```
        consulta
           ├── BM25 (léxico)   → candidatos por palabras clave
           └── Denso (coseno)  → candidatos por significado
                      │
                RRF (fusión)   → un único ranking, robusto a escalas distintas
                      │
                Reranking      → un cross-encoder reordena el puñado final
                      │
              Generación       → el modelo responde citando solo lo recuperado
                      │
            respuesta + fuentes
```

1. **BM25** y **denso** recuperan, cada uno, sus mejores candidatos.
2. **Reciprocal Rank Fusion (RRF)** los combina usando solo la *posición* de cada documento (no los scores crudos, que están en escalas incomparables). Un documento que aparece arriba en ambas listas sube.
3. Un **cross-encoder** lee consulta y documento **juntos** y reordena ese puñado final con mucha más precisión que los retrievers rápidos.
4. El **modelo de chat** redacta la respuesta apoyándose **solo en los documentos recuperados y citando con `[N]`** — la defensa anti-alucinación: si las fuentes no alcanzan, lo dice en vez de inventar.

Cada pieza de recuperación está implementada a mano (BM25 Okapi, RRF, similitud coseno) para que se entienda el *por qué*, no solo el *cómo*.

## Por qué importa (el caso que lo demuestra)

Con el corpus de ejemplo, la consulta **"por qué falla un RAG"**:

- **BM25** trae arriba *"Evaluación de retrieval"* (tiene la palabra "falla"/"retrieval") y **se pierde** *"Síntomas de un RAG que falla"*, que habla de "alucina" e "irrelevantes" sin usar las mismas palabras.
- El **retriever denso** sí captura ese documento por significado.
- El **híbrido** los trae a los dos y el reranking pone arriba el más relevante.

Eso es, en una frase, *por qué falla el RAG* con un solo retriever — y cómo se arregla.

## Demo

### Comparador en terminal

```bash
python -m src.main --corpus examples/corpus.jsonl "por qué falla un RAG"
```

Imprime la **respuesta generada con citas** y debajo **tres tablas lado a lado** (BM25 / vectorial / híbrido) para la misma consulta, así ves dónde gana cada una. Sin argumento de consulta, entra en modo interactivo. Con `--no-answer` muestra solo el retrieval; con `--no-rerank` desactiva el reranking.

### App visual (Streamlit)

```bash
streamlit run app.py
```

Tres columnas comparativas, slider de `top-k` y toggle de reranking.

> La rama **vectorial** necesita Ollama corriendo (`ollama serve`). El **BM25** y la fusión funcionan sin red.

## Arquitectura

| Módulo | Rol |
|--------|-----|
| [src/corpus.py](src/corpus.py) | `Doc` y carga de corpus JSONL (la fuente es intercambiable). |
| [src/bm25.py](src/bm25.py) | **BM25 Okapi** desde cero: índice invertido, IDF, normalización por longitud. |
| [src/dense.py](src/dense.py) | Retriever **semántico**: embeddings + similitud coseno con NumPy. |
| [src/fusion.py](src/fusion.py) | **Reciprocal Rank Fusion**: combina rankings por posición, no por score. |
| [src/rerank.py](src/rerank.py) | **Reranking**: cross-encoder real (opcional) con *fallback léxico* determinista. |
| [src/hybrid.py](src/hybrid.py) | `HybridRetriever`: orquesta las cuatro etapas y expone cada una por separado. |
| [src/answer.py](src/answer.py) | **Generación RAG**: respuesta con citas `[N]` apoyada solo en lo recuperado. |
| [src/llm.py](src/llm.py) | Único punto que toca la red: embeddings y chat vía Ollama. |
| [app.py](app.py) · [src/main.py](src/main.py) | App Streamlit y CLI comparativos. |

### Sobre el reranking sin dependencias pesadas

El reranker tiene una interfaz desacoplada con **dos implementaciones**:

- **`CrossEncoderReranker`** — un cross-encoder real (`cross-encoder/ms-marco-MiniLM-L-6-v2`) si tenés instalado `sentence-transformers`.
- **`LexicalReranker`** — un fallback determinista por solapamiento de términos, para que el proyecto **arranque y se testee sin descargar modelos ni tocar la red**.

`get_reranker()` elige automáticamente. Para activar el cross-encoder real:

```bash
pip install sentence-transformers
```

## Instalación

```bash
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
cp .env.example .env
```

Para la rama vectorial, con [Ollama](https://ollama.com) instalado:

```bash
ollama pull nomic-embed-text
ollama serve
```

## Tests

```bash
pytest -q
```

32 tests, **todos con mocks: sin red, sin Ollama, deterministas**. Cubren BM25 (ranking, IDF no negativo, términos fuera del corpus), el denso (coseno, top-k), RRF (fusión por posición, pesos), el reranking (fallback léxico, que no colapse a cero sin solapamiento), la generación RAG (citas numeradas, no llama al modelo sin documentos) y el pipeline híbrido completo (caso léxico+semántico combinado).

## Stack

Python · NumPy · BM25 Okapi (propio) · RRF (propio) · embeddings + chat Ollama · cross-encoder (sentence-transformers, opcional) · Streamlit · Rich · pytest

---

📄 [MIT License](LICENSE) · Mauricio De Juan
