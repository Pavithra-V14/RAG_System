"""
Pinecone storage layer.

Only small, filterable metadata goes into Pinecone:
    chunk_id, doc_id, source_file, chunk_type, page_numbers, content_types,
    char_count, created_at

The actual original content (raw text / table HTML / image file paths) and
the enhanced content used for embedding are persisted in DocStore and
referenced purely by `chunk_id`. This keeps every vector's metadata tiny
(well under Pinecone's 40KB hard limit) regardless of how large the source
document content is.
"""
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document

from config import settings, PINECONE_METADATA_SAFE_LIMIT_BYTES
from embeddings import get_embeddings
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


def ensure_index_exists():
    pc = Pinecone(api_key=settings.pinecone_api_key)
    existing = [idx["name"] for idx in pc.list_indexes()]
    if settings.pinecone_index not in existing:
        log_event(logger, "creating_pinecone_index", index=settings.pinecone_index)
        try:
            pc.create_index(
                name=settings.pinecone_index,
                dimension=384,  # all-MiniLM-L6-v2 output dim
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )
        except Exception as e:
            # Another concurrent process/thread may have created it first
            # (e.g. a Streamlit double-rerun). Only re-raise if the index
            # still doesn't exist afterwards.
            if "ALREADY_EXISTS" in str(e).upper() or "409" in str(e):
                log_event(logger, "index_already_exists_continuing", index=settings.pinecone_index)
            else:
                log_event(logger, "index_creation_failed", index=settings.pinecone_index, error=str(e))
                raise

    # Wait for the index to be ready regardless of who created it.
    for _ in range(60):
        try:
            if pc.describe_index(settings.pinecone_index).status["ready"]:
                break
        except Exception:
            pass
        time.sleep(1)
    return pc


def get_vector_store() -> PineconeVectorStore:
    ensure_index_exists()
    return PineconeVectorStore(
        index_name=settings.pinecone_index,
        embedding=get_embeddings(),
        namespace=settings.pinecone_namespace,
    )


def build_safe_metadata(
    chunk_id: str,
    doc_id: str,
    source_file: str,
    chunk_type: str,
    content_types: list[str],
    page_numbers: list[int],
    enhanced_char_count: int,
) -> dict:
    """Small, filterable metadata only — never the full content."""
    metadata = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "source_file": source_file,
        "chunk_type": chunk_type,
        "content_types": [str(t) for t in content_types],
        "page_numbers": [str(p) for p in page_numbers],
        "char_count": enhanced_char_count,
        "created_at": time.time(),
    }
    size = len(str(metadata).encode("utf-8"))
    if size > PINECONE_METADATA_SAFE_LIMIT_BYTES:
        log_event(logger, "metadata_too_large_truncating", chunk_id=chunk_id, size=size)
        metadata["page_numbers"] = metadata["page_numbers"][:20]
    return metadata


def upsert_documents(documents: list[Document]) -> None:
    if not documents:
        return
    store = get_vector_store()
    store.add_documents(documents)
    log_event(logger, "pinecone_upsert_complete", num_documents=len(documents))


def delete_by_doc_id(doc_id: str) -> None:
    pc = Pinecone(api_key=settings.pinecone_api_key)
    index = pc.Index(settings.pinecone_index)
    index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=settings.pinecone_namespace)
    log_event(logger, "pinecone_delete_complete", doc_id=doc_id)
