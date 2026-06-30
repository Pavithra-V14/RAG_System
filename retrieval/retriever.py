"""Retrieval helpers: MMR retrieval -> Pinecone reranking -> hydrate full
original content from DocStore using chunk_id references in metadata."""
from langchain_pinecone import PineconeRerank
from langchain_classic.retrievers import ContextualCompressionRetriever

from config import settings
from docstore import docstore
from ingestion.embed_store import get_vector_store
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


def get_retriever(k: int = settings.top_k, fetch_k: int = settings.fetch_k):
    store = get_vector_store()
    base_retriever = store.as_retriever(
        search_type="mmr", search_kwargs={"k": k, "fetch_k": fetch_k}
    )
    try:
        reranker = PineconeRerank(model=settings.rerank_model, top_n=k)
        return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base_retriever)
    except Exception as e:
        log_event(logger, "reranker_unavailable_using_base_retriever", error=str(e))
        return base_retriever


def retrieve_with_originals(query: str, k: int = settings.top_k, fetch_k: int = settings.fetch_k) -> list[dict]:
    """Returns a list of dicts: {enhanced_content, original, metadata}
    where `original` is the full content hydrated from DocStore (raw text as
    typed by the author, raw table HTML, image file paths) — never the
    Gemini-summarized version, which is only used for semantic search."""
    retriever = get_retriever(k=k, fetch_k=fetch_k)
    docs = retriever.invoke(query)

    results = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id")
        original = docstore.get_chunk(chunk_id) if chunk_id else None
        results.append(
            {
                "enhanced_content": doc.page_content,
                "original": original,
                "metadata": doc.metadata,
            }
        )
    log_event(logger, "retrieval_complete", query=query[:200], num_results=len(results))
    return results
