# Thai Securities Research Q&A

An intelligent Q&A prototype that lets clients and internal staff instantly find answers across Thai securities research documents — market analysis reports, investment recommendations, and regulatory updates — using Retrieval-Augmented Generation (RAG).

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Architecture &amp; Approach](#architecture--approach)
3. [Environment Setup](#environment-setup)
4. [How to Run](#how-to-run)
5. [Example Questions](#example-questions)
6. [Assumptions](#assumptions)
7. [Known Limitations](#known-limitations)
8. [Future Improvements](#future-improvements)

---

## Project Structure

```
project_interview/
├── app/
│   ├── app.py            # Streamlit web UI
│   ├── rag_pipeline.py   # RAG orchestration (retrieval + LLM)
│   ├── retriever.py      # HybridRetriever (ChromaDB + BM25)
│   ├── data_loader.py    # Document loader with Markdown table parsing
│   └── build_index.py    # Offline CLI script to build the vector index
├── data/
│   ├── company_profiles/ # Banking and energy sector profiles
│   ├── market_reports/   # Daily SET market reports
│   ├── regulations/      # SET trading rules
│   └── stock_recommendations/ # Individual stock research reports
├── vector_store/         # Persisted ChromaDB index + docstore (auto-generated)
├── requirements.txt
└── README.md
```

---

## Architecture & Approach

### Overview

```
User Query
    │
    ▼
HybridRetriever
 ├── Vector Search  (ChromaDB + cosine similarity)
 └── Lexical Search (BM25Okapi)
    │
    ▼ top-k ranked chunks
RAGPipeline
 └── LLM (GPT-4o-mini via OpenRouter)
    │
    ▼
Answer
```

### Key Design Decisions

**1. Hybrid Retrieval (Vector + BM25)**

Pure vector search struggles with exact terms like ticker symbols (`BBL`, `KBANK`) or specific figures (`P/E 7.3`). Pure BM25 misses semantic similarity. Hybrid search combines both:

```
final_score = 0.6 × vector_score + 0.4 × bm25_score
```

Scores from each method are independently min-max normalized before combining.

**2. ChromaDB as the Vector Store**

Persistent, file-based, zero-infrastructure-cost. Suitable for a prototype with a small document set. Uses HNSW cosine similarity.

**3. Sentence Transformers for Embeddings**

`all-MiniLM-L6-v2` runs fully locally — no API calls for embedding, which keeps indexing fast and offline-capable.

**4. OpenRouter as the LLM Gateway**

Uses the standard OpenAI SDK pointed at `https://openrouter.ai/api/v1`. This allows easy model swapping (GPT-4o-mini by default) without changing code.

**5. Offline Index Building**

Indexing is separated from the UI (`build_index.py`). The Streamlit app only loads the pre-built index at startup. This keeps the UI fast and prevents re-indexing on every restart.

**6. Markdown Table Normalization**

Financial documents contain pipe-delimited Markdown tables. These are parsed and converted to human-readable row format before chunking, so the LLM receives data like:

```
Table: Columns: Metric, 2024A, 2025E, 2026E
| P/E (x) | 7.3 | 6.7 | 6.1 |
```

instead of raw unparsed pipe characters.

**7. Chunk Size**

Set to `2000` characters with `200` overlap to ensure financial summary tables (which span ~1500 characters) fit within a single chunk and are not split mid-row.

---

## Environment Setup

### Prerequisites

- Python 3.10+
- An [OpenRouter](https://openrouter.ai) API key

### 1. Clone the repository

```bash
git clone https://github.com/abdar/project_interview.git
cd project_interview
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

**Get an OpenRouter API key:**

1. Go to [https://openrouter.ai](https://openrouter.ai) and sign up for a free account
2. Navigate to **Keys** → **Create Key**
3. Copy the generated key (starts with `sk-or-...`)

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=sk-or-...   # paste your key here

# Optional overrides
OPENROUTER_MODEL=openai/gpt-4o-mini
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAG_TOP_K=8
RAG_ALPHA=0.6
```

---

## How to Run

### Step 1 — Build the index

Run this once after cloning, or re-run whenever files in the `data/` folder are added or changed:

```bash
python app/build_index.py --data-dir data --chunk-size 2000 --overlap 200
```

Options:

| Flag                  | Default              | Description                                        |
| --------------------- | -------------------- | -------------------------------------------------- |
| `--data-dir`        | `data`             | Path to folder containing `.md` / `.txt` files |
| `--index-dir`       | `vector_store`     | Path to persist the ChromaDB index                 |
| `--chunk-size`      | `2000`             | Characters per chunk                               |
| `--overlap`         | `200`              | Overlap between consecutive chunks                 |
| `--embedding-model` | `all-MiniLM-L6-v2` | SentenceTransformer model                          |

### Step 2 — Launch the web app

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

The app auto-loads the pre-built index on startup. No sidebar configuration needed.

![1773675753532](image/README/1773675753532.png)

---

## Example Questions

| Category        | Question                                                               |
| --------------- | ---------------------------------------------------------------------- |
| Stock Research  | What is the P/E ratio of Bangkok Bank?                                 |
| Stock Research  | What is the target price and recommendation for DELTA?                 |
| Stock Research  | What are the key risks for KBANK?                                      |
| Market Data     | What did the SET Index close at on March 10, 2026?                     |
| Market Data     | Which sectors gained the most on March 11, 2026?                       |
| Market Data     | What was the foreign net buy/sell value on March 10?                   |
| Company Profile | How many branches does Bangkok Bank have in Thailand?                  |
| Company Profile | What subsidiaries does PTT operate?                                    |
| Regulations     | What are the SET trading hours?                                        |
| Regulations     | What is the daily price limit (circuit breaker) on the SET main board? |

## Example Use Cases

![1773676609311](image/README/1773676609311.png)

---

## Assumptions

- **Documents are trusted and authoritative.** The LLM is instructed to answer only from the provided context and not hallucinate.
- **Single-turn Q&A only.** The system answers one question at a time without maintaining multi-turn conversation history. This matches the prototype scope.
- **English-language queries.** The embedding model (`all-MiniLM-L6-v2`) is optimized for English. Thai-language queries may produce lower retrieval quality.
- **Static document set.** The index is built offline and the data folder is not expected to change at runtime.
- **Small document corpus.** The current design (file-based ChromaDB, in-memory BM25) is appropriate for tens to low hundreds of documents.

---

## Known Limitations

- **No multi-turn conversation.** Each question is answered independently; the system does not retain context from previous questions.
- **Chunk boundary splits.** Very long tables (exceeding `chunk_size`) may still be split. The current chunk size of 2000 characters handles all existing documents, but future larger documents could be affected.
- **English-only embedding model.** Thai text in documents or queries reduces retrieval accuracy. A multilingual model (e.g., `paraphrase-multilingual-MiniLM-L12-v2`) would improve this.
- **No re-ranking.** Retrieved chunks are combined by a simple linear score. A cross-encoder re-ranker would improve precision for complex queries.
- **No query expansion or spelling correction.** Typos or abbreviations not present in documents reduce recall.
- **LLM dependency.** Answer quality depends on the OpenRouter API being available and the selected model's capability.

---

## Future Improvements

- **Multilingual support** — swap the embedding model for a multilingual variant to handle Thai-language queries natively.
- **Cross-encoder re-ranking** — add a second-stage re-ranker (e.g., `ms-marco-MiniLM-L-6-v2`) to improve chunk selection precision before passing context to the LLM.
- **Multi-turn conversation** — maintain a sliding-window conversation history so users can ask follow-up questions like "What about KBANK?" after asking about BBL.
- **Streaming responses** — stream LLM tokens to the UI for faster perceived response time.
- **Document upload UI** — allow users to upload new `.md` / `.pdf` files through the app and trigger incremental index updates without running CLI commands.
- **PDF support** — extend `data_loader.py` to parse PDF files (e.g., via `pdfplumber`) in addition to Markdown.
- **Evaluation pipeline** — build a small golden QA set to measure retrieval recall@k and answer accuracy as the system evolves.
- **Scalability** — replace file-based ChromaDB with a managed vector database (e.g., Pinecone, Weaviate) and deploy the app as a containerized service for production use.
