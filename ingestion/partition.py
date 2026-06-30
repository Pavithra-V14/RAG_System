"""Partitioning & chunking using unstructured.io — unchanged in approach from
the original notebook, wrapped with logging and error handling."""
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from config import settings
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


def partition_document(file_path: str):
    log_event(logger, "partition_start", file_path=file_path)
    elements = partition_pdf(
        filename=file_path,
        strategy="hi_res",
        infer_table_structure=True,
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
    )
    log_event(logger, "partition_complete", file_path=file_path, num_elements=len(elements))
    return elements


def create_chunks_by_title(elements):
    chunks = chunk_by_title(
        elements,
        max_characters=settings.max_characters,
        new_after_n_chars=settings.new_after_n_chars,
        combine_text_under_n_chars=settings.combine_text_under_n_chars,
    )
    log_event(logger, "chunking_complete", num_chunks=len(chunks))
    return chunks
