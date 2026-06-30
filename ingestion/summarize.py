"""
Content separation + selective summarization.

Design (per requirement):
  - Plain text chunks: stored AND embedded exactly as extracted — no LLM call,
    no cost, no risk of hallucinated rewording of factual text.
  - Table / image content: NOT embeddable as raw HTML/base64, so it is
    summarized by Gemini into a searchable text description. That summary is
    concatenated with the chunk's original text to form `enhanced_content`,
    which is what actually gets embedded.
  - The full original content (raw text, raw table HTML, raw image bytes) is
    always preserved untouched in the DocStore — never lossily replaced.
"""
import re
import time
from typing import List
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from config import settings
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)

_llm = None

_MAX_RETRIES = 2
_RETRY_DELAY_RE = re.compile(r"retryDelay':\s*'(\d+(?:\.\d+)?)s")


def _get_llm() -> ChatGoogleGenerativeAI:
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0, google_api_key=settings.google_api_key)
    return _llm


def _invoke_with_retry(llm, messages):
    """Retries on 429 RESOURCE_EXHAUSTED, honoring Google's suggested
    retryDelay when present. Free-tier Gemini quotas are small (e.g. 20
    requests/day for gemini-2.5-flash), so on persistent exhaustion we give
    up quickly rather than blocking ingestion for minutes per chunk."""
    last_error = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            return llm.invoke(messages)
        except Exception as e:
            last_error = e
            msg = str(e)
            if "RESOURCE_EXHAUSTED" in msg or "429" in msg:
                match = _RETRY_DELAY_RE.search(msg)
                wait = float(match.group(1)) if match else 5.0
                wait = min(wait, 30.0)  # cap so one chunk can't stall ingestion for too long
                if attempt < _MAX_RETRIES:
                    log_event(logger, "gemini_rate_limited_retrying", attempt=attempt + 1, wait_seconds=wait)
                    time.sleep(wait)
                    continue
            raise last_error
    raise last_error


def separate_content_types(chunk) -> dict:
    content_data = {
        "text": chunk.text,
        "tables": [],
        "images": [],
        "types": ["text"],
        "page_numbers": [],
    }

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "page_number") and chunk.metadata.page_number:
        content_data["page_numbers"].append(chunk.metadata.page_number)

    if hasattr(chunk, "metadata") and hasattr(chunk.metadata, "orig_elements"):
        for element in chunk.metadata.orig_elements:
            element_type = type(element).__name__

            page_no = getattr(getattr(element, "metadata", None), "page_number", None)
            if page_no:
                content_data["page_numbers"].append(page_no)

            if element_type == "Table":
                content_data["types"].append("table")
                table_html = getattr(element.metadata, "text_as_html", element.text)
                content_data["tables"].append(table_html)
            elif element_type == "Image":
                if hasattr(element, "metadata") and hasattr(element.metadata, "image_base64"):
                    content_data["types"].append("image")
                    content_data["images"].append(element.metadata.image_base64)

    content_data["types"] = sorted(set(content_data["types"]))
    content_data["page_numbers"] = sorted(set(content_data["page_numbers"]))
    return content_data


def summarize_tables_and_images(text: str, tables: List[str], images: List[str]) -> str:
    """Gemini summary covering ONLY the non-text artifacts (tables/images),
    written so it is searchable alongside the verbatim text. Falls back to a
    cheap heuristic summary if the LLM call fails — ingestion must never hard
    fail just because summarization had an issue."""
    try:
        llm = _get_llm()

        prompt_text = f"""You are creating searchable retrieval text for a multimodal RAG system.
This text chunk already has its own verbatim content stored separately, so do NOT
repeat or paraphrase the surrounding text. Focus ONLY on describing the table(s)
and/or image(s) below in a way that helps semantic search find this chunk.

"""
        if tables:
            prompt_text += "\nTABLE CONTENT (HTML):\n"
            for i, table in enumerate(tables):
                prompt_text += f"\nTable {i + 1}:\n{table}\n"

        prompt_text += """
TASK: Produce a concise but information-dense description covering:
1. What the table/image shows (topic, entities)
2. Key numerical values / data points
3. Notable trends or relationships
4. Questions a user might ask that this table/image would answer

Return plain text only, no markdown headers.
"""

        message_content = [{"type": "text", "text": prompt_text}]
        for image_base64 in images:
            message_content.append(
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}}
            )

        response = _invoke_with_retry(llm, [HumanMessage(content=message_content)])
        return response.content

    except Exception as e:
        log_event(logger, "gemini_summary_failed", error=str(e))
        fallback = ""
        if tables:
            fallback += f"Contains {len(tables)} table(s) with tabular data.\n"
        if images:
            fallback += f"Contains {len(images)} image(s)/figure(s).\n"
        return fallback.strip()


def build_enhanced_content(content_data: dict) -> tuple[str, str]:
    """Returns (enhanced_content_for_embedding, chunk_type)."""
    text = content_data["text"].strip()
    has_table = bool(content_data["tables"])
    has_image = bool(content_data["images"])

    if not has_table and not has_image:
        # Pure text chunk: embed the original text verbatim, no LLM call.
        return text, "text"

    summary = summarize_tables_and_images(text, content_data["tables"], content_data["images"])
    chunk_type = "mixed" if (has_table and has_image) else ("table" if has_table else "image")

    enhanced = text
    if summary:
        enhanced = f"{text}\n\n[Table/Image summary]\n{summary}" if text else summary
    return enhanced, chunk_type
