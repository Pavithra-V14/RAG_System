"""
Central configuration for the production RAG system.
All tunables live here so behaviour can be changed without touching logic.
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _get(key: str, default: str = "") -> str:
    return os.getenv(key, default)


@dataclass
class Settings:
    # --- LLM / Embeddings ---
    google_api_key: str = field(default_factory=lambda: _get("GOOGLE_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _get("GEMINI_MODEL", "gemini-2.5-flash"))
    embedding_model_name: str = field(
        default_factory=lambda: _get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )

    # --- Pinecone ---
    pinecone_api_key: str = field(default_factory=lambda: _get("PINECONE_API_KEY"))
    pinecone_index: str = field(default_factory=lambda: _get("PINECONE_INDEX", "first-demo"))
    pinecone_cloud: str = field(default_factory=lambda: _get("PINECONE_CLOUD", "aws"))
    pinecone_region: str = field(default_factory=lambda: _get("PINECONE_REGION", "us-east-1"))
    pinecone_namespace: str = field(default_factory=lambda: _get("PINECONE_NAMESPACE", "default"))
    rerank_model: str = field(default_factory=lambda: _get("PINECONE_RERANK_MODEL", "bge-reranker-v2-m3"))

    # --- Document store (holds full original content; Pinecone only gets references) ---
    docstore_path: str = field(default_factory=lambda: _get("DOCSTORE_PATH", "./data/docstore.sqlite3"))
    image_store_dir: str = field(default_factory=lambda: _get("IMAGE_STORE_DIR", "./data/images"))

    # --- Chunking ---
    max_characters: int = int(_get("CHUNK_MAX_CHARACTERS", "3000"))
    new_after_n_chars: int = int(_get("CHUNK_NEW_AFTER_N_CHARS", "2400"))
    combine_text_under_n_chars: int = int(_get("CHUNK_COMBINE_UNDER_N_CHARS", "500"))

    # --- Retrieval ---
    top_k: int = int(_get("TOP_K", "5"))
    fetch_k: int = int(_get("FETCH_K", "20"))
    rerank_top_n: int = int(_get("RERANK_TOP_N", "5"))

    # --- Guardrails ---
    max_query_chars: int = int(_get("MAX_QUERY_CHARS", "2000"))
    min_query_chars: int = int(_get("MIN_QUERY_CHARS", "3"))
    max_requests_per_minute: int = int(_get("MAX_REQUESTS_PER_MINUTE", "20"))
    grounding_overlap_threshold: float = float(_get("GROUNDING_OVERLAP_THRESHOLD", "0.12"))
    enable_pii_redaction: bool = _get("ENABLE_PII_REDACTION", "true").lower() == "true"
    blocked_topics: tuple = field(
        default_factory=lambda: tuple(
            t.strip() for t in _get("BLOCKED_TOPICS", "").split(",") if t.strip()
        )
    )

    # --- Semantic cache (optional, degrades gracefully if Redis/Valkey unavailable) ---
    cache_url: str = field(default_factory=lambda: _get("CACHE_URL", ""))
    cache_threshold: float = float(_get("CACHE_THRESHOLD", "0.12"))
    enable_cache: bool = _get("ENABLE_CACHE", "false").lower() == "true"

    # --- Misc ---
    log_dir: str = field(default_factory=lambda: _get("LOG_DIR", "./logs"))
    environment: str = field(default_factory=lambda: _get("ENVIRONMENT", "development"))


settings = Settings()

# Pinecone index names must be lowercase alphanumeric/hyphens, <=45 chars,
# and are NOT a hostname. A common mistake is pasting the index *host*
# (e.g. "my-index-abc123.svc.region.pinecone.io") into PINECONE_INDEX
# instead of just the index name (e.g. "my-index"). Fail fast with a clear
# message rather than letting a cryptic 400 from the Pinecone API surface.
import re as _re

if settings.pinecone_index and (
    "." in settings.pinecone_index
    or len(settings.pinecone_index) > 45
    or not _re.fullmatch(r"[a-z0-9-]+", settings.pinecone_index)
):
    raise ValueError(
        f"PINECONE_INDEX='{settings.pinecone_index}' is not a valid Pinecone index name. "
        "It must be lowercase letters/digits/hyphens only, <=45 characters, and must NOT "
        "be the index host URL. Use just the index name shown in the Pinecone console "
        "(e.g. 'first-demo'), not 'first-demo-xxxxx.svc.<region>.pinecone.io'."
    )

# Pinecone hard metadata limit per vector is 40KB total. We keep metadata
# well under that and push anything large (raw text, table HTML, images)
# into the external document store, referenced only by an id.
PINECONE_METADATA_SAFE_LIMIT_BYTES = 35_000
