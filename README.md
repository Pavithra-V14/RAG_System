# Enterprise Multimodal RAG System

A production-style retrieval-augmented generation system for PDFs containing
text, tables, and images. Built on `unstructured.io`, Pinecone, Gemini,
LangGraph, and Streamlit.

## Key design decisions

**1. Text is stored and embedded as-is. Only tables/images are summarized.**
Plain text chunks never go through an LLM — they're embedded and stored
verbatim, which avoids cost, latency, and paraphrasing drift. Chunks that
contain a table or image get a Gemini-generated searchable description, which
is concatenated with the chunk's own text to form the text that's embedded.
The original table HTML and image bytes are never replaced — only used to
produce an additional, separate description for search.

**2. Pinecone metadata-limit problem solved with an external DocStore.**
Pinecone vectors have a hard 40KB metadata limit, and large metadata also
hurts filtering performance. `docstore.py` is a SQLite-backed store that
holds the full original content (raw text, raw table HTML, image files on
disk) keyed by `chunk_id`. Pinecone only ever receives a small, filterable
metadata payload (`chunk_id`, `doc_id`, `source_file`, `chunk_type`,
`page_numbers`, `content_types`, `char_count`, `created_at`). At query time,
the `chunk_id` returned by vector search is used to hydrate the full original
content from the DocStore. Swap `DocStore` for Postgres/S3/DynamoDB in a real
deployment without touching anything else.

**3. LangGraph workflows for both ingestion and querying.**
- `ingestion/graph.py`: `partition → chunk → process_chunks (separate +
  summarize + persist) → embed/upsert → finalize`. Each node is independently
  logged and a failure in one chunk doesn't abort the whole document.
- `retrieval/graph.py`: `input_guardrail → cache_lookup → retrieve → generate
  → output_guardrail → cache_store`. Blocked/cached requests short-circuit
  early.

**4. Guardrails (`retrieval/guardrails.py`)**, the kind used in enterprise
production RAG:
- Input: length bounds, prompt-injection/jailbreak pattern screening,
  blocked-topic filter, PII detection + redaction, per-session rate limiting.
- Output: refuse-on-empty-context (no answering when nothing relevant was
  retrieved), lexical-overlap groundedness scoring with a low-confidence
  warning, PII redaction before the answer is shown to the user.
- All guardrail decisions are structured-logged for audit (`utils/logging_config.py`).

**5. Optional semantic cache.** `retrieval/cache.py` wraps a Redis/Valkey
semantic cache and degrades to a no-op automatically if disabled or
unreachable, so the system runs without that infra in dev/test.

## Project layout

```
rag_system/
├── app.py                     # Streamlit frontend
├── config.py                  # All settings/env vars
├── docstore.py                # SQLite store for full original content
├── embeddings.py               # Shared embedding model singleton
├── ingestion/
│   ├── partition.py            # unstructured.io PDF partition + chunk_by_title
│   ├── summarize.py            # content separation + Gemini summary (tables/images only)
│   ├── embed_store.py          # Pinecone index mgmt + minimal-metadata upsert
│   └── graph.py                 # LangGraph ingestion workflow
├── retrieval/
│   ├── guardrails.py           # input/output guardrails
│   ├── retriever.py             # MMR + rerank + DocStore hydration
│   ├── cache.py                  # optional semantic cache
│   └── graph.py                  # LangGraph query workflow
├── utils/
│   ├── logging_config.py        # structured JSON logging
│   └── pii.py                    # PII detection/redaction
├── data/                        # sqlite DB + saved images (gitignored)
├── logs/                        # JSON audit logs (gitignored)
├── requirements.txt
└── .env.example
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # fill in GOOGLE_API_KEY and PINECONE_API_KEY at minimum
```

> `unstructured[pdf]` requires system packages (`poppler-utils`, `tesseract-ocr`)
> for `hi_res` PDF parsing. On Debian/Ubuntu:
> `sudo apt-get install poppler-utils tesseract-ocr libmagic1`

## Running

```bash
streamlit run app.py
```

Upload a PDF in the sidebar to run the ingestion pipeline, then ask
questions in the chat. Each answer shows expandable sources with the
original retrieved text, original table HTML, and original images — not
the Gemini summaries (those are only used internally for search).

## Programmatic usage

```python
from ingestion.graph import run_ingestion_pipeline
from retrieval.graph import ask_question

run_ingestion_pipeline("path/to/file.pdf", source_file="file.pdf")
result = ask_question("What does the table on page 3 show?")
print(result["answer"])
print(result["sources"])
```

## Notes / production hardening checklist

- Replace `DocStore`'s SQLite backend with Postgres/S3 for multi-instance
  deployments (SQLite is single-writer).
- Replace the regex-based prompt-injection/PII checks with a moderation
  model (e.g. Llama Guard) for higher assurance at higher latency/cost.
- `RateLimiter` is in-memory and per-process — back it with Redis for a
  multi-instance deployment.
- Wire `utils/logging_config.py` output into your observability stack
  (e.g. ship `logs/rag_system.log` to ELK/Datadog).
- Add authentication/session management in front of `app.py` before
  exposing it outside a trusted network.
