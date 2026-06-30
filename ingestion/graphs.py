"""
LangGraph ingestion workflow.

    START -> partition -> chunk -> process_chunks -> persist_and_embed -> finalize -> END
    (a node setting `error` short-circuits later nodes; finalize always runs)

Each node mutates a typed `IngestState` dict that is threaded through the
graph, giving us a clear, debuggable, restart-able pipeline instead of one
monolithic function.
"""
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_core.documents import Document

from config import settings
from docstore import docstore
from ingestion.partition import partition_document, create_chunks_by_title
from ingestion.summarize import separate_content_types, build_enhanced_content
from ingestion.embed_store import upsert_documents, build_safe_metadata
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


class IngestState(TypedDict, total=False):
    file_path: str
    source_file: str
    doc_id: str
    elements: list
    chunks: list
    documents: list[Document]
    num_chunks: int
    error: Optional[str]
    status: str


def node_partition(state: IngestState) -> IngestState:
    try:
        elements = partition_document(state["file_path"])
        return {**state, "elements": elements}
    except Exception as e:
        log_event(logger, "node_partition_failed", error=str(e))
        return {**state, "error": f"Partitioning failed: {e}"}


def node_chunk(state: IngestState) -> IngestState:
    if state.get("error"):
        return state
    try:
        chunks = create_chunks_by_title(state["elements"])
        return {**state, "chunks": chunks}
    except Exception as e:
        log_event(logger, "node_chunk_failed", error=str(e))
        return {**state, "error": f"Chunking failed: {e}"}


def node_process_chunks(state: IngestState) -> IngestState:
    """Separate content types, summarize tables/images only, persist originals
    to the docstore, and build the lightweight langchain Documents that will
    be embedded and upserted into Pinecone."""
    if state.get("error"):
        return state

    doc_id = state["doc_id"]
    source_file = state["source_file"]
    documents: list[Document] = []

    for i, chunk in enumerate(state["chunks"]):
        try:
            content_data = separate_content_types(chunk)
            enhanced_content, chunk_type = build_enhanced_content(content_data)

            if not enhanced_content.strip():
                continue  # skip empty chunks (e.g. page headers/footers)

            image_paths = [
                docstore.save_image(doc_id, i, j, img_b64)
                for j, img_b64 in enumerate(content_data["images"])
            ]

            chunk_id = docstore.save_chunk(
                doc_id=doc_id,
                source_file=source_file,
                chunk_type=chunk_type,
                raw_text=content_data["text"],
                tables=content_data["tables"],
                image_paths=image_paths,
                enhanced_content=enhanced_content,
                page_numbers=content_data["page_numbers"],
            )

            metadata = build_safe_metadata(
                chunk_id=chunk_id,
                doc_id=doc_id,
                source_file=source_file,
                chunk_type=chunk_type,
                content_types=content_data["types"],
                page_numbers=content_data["page_numbers"],
                enhanced_char_count=len(enhanced_content),
            )

            documents.append(Document(page_content=enhanced_content, metadata=metadata))

        except Exception as e:
            log_event(logger, "chunk_processing_failed", chunk_index=i, error=str(e))
            continue  # one bad chunk should not abort the whole ingestion

    return {**state, "documents": documents, "num_chunks": len(documents)}


def node_persist_and_embed(state: IngestState) -> IngestState:
    if state.get("error"):
        return state
    try:
        upsert_documents(state["documents"])
        return state
    except Exception as e:
        log_event(logger, "node_embed_failed", error=str(e))
        return {**state, "error": f"Embedding/upsert failed: {e}"}


def node_finalize(state: IngestState) -> IngestState:
    status = "failed" if state.get("error") else "completed"
    docstore.finalize_document(state["doc_id"], state.get("num_chunks", 0), status=status)
    log_event(logger, "ingestion_finalized", doc_id=state["doc_id"], status=status, error=state.get("error"))
    return {**state, "status": status}


def build_ingestion_graph():
    graph = StateGraph(IngestState)
    graph.add_node("partition", node_partition)
    graph.add_node("chunk", node_chunk)
    graph.add_node("process_chunks", node_process_chunks)
    graph.add_node("persist_and_embed", node_persist_and_embed)
    graph.add_node("finalize", node_finalize)

    graph.set_entry_point("partition")
    graph.add_edge("partition", "chunk")
    graph.add_edge("chunk", "process_chunks")
    graph.add_edge("process_chunks", "persist_and_embed")
    graph.add_edge("persist_and_embed", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


_INGESTION_GRAPH = build_ingestion_graph()


def run_ingestion_pipeline(file_path: str, source_file: str | None = None) -> IngestState:
    source_file = source_file or file_path
    doc_id = docstore.create_document(source_file)
    log_event(logger, "ingestion_started", doc_id=doc_id, source_file=source_file)

    initial_state: IngestState = {
        "file_path": file_path,
        "source_file": source_file,
        "doc_id": doc_id,
    }
    final_state = _INGESTION_GRAPH.invoke(initial_state)
    return final_state
