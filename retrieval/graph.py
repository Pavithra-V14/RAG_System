"""
LangGraph query workflow.

    START -> input_guardrail -> [blocked]-> END
                              -> cache_lookup -> [hit] -> END
                                              -> retrieve -> generate -> output_guardrail -> cache_store -> END

The graph makes the control flow explicit and inspectable (each node logs
its own state), and makes it trivial to add new stages (e.g. query
rewriting, multi-hop retrieval, citation formatting) without touching
unrelated code.
"""
import asyncio
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI

from config import settings
from retrieval.guardrails import check_input, check_output
from retrieval.retriever import retrieve_with_originals
from retrieval.cache import cache
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


class QueryState(TypedDict, total=False):
    question: str
    session_id: str
    sanitized_question: str
    input_warnings: list
    blocked: bool
    block_reason: str
    cache_hit: bool
    results: list
    context: str
    answer: str
    output_warnings: list
    sources: list


def node_input_guardrail(state: QueryState) -> QueryState:
    result = check_input(state["question"], session_id=state.get("session_id", "default"))
    if not result.allowed:
        return {**state, "blocked": True, "block_reason": result.reason}
    return {
        **state,
        "blocked": False,
        "sanitized_question": result.sanitized_text,
        "input_warnings": result.warnings,
    }


def node_cache_lookup(state: QueryState) -> QueryState:
    if state.get("blocked"):
        return state
    cached = asyncio.run(cache.check(state["sanitized_question"]))
    if cached:
        log_event(logger, "cache_hit", question=state["sanitized_question"][:200])
        return {**state, "cache_hit": True, "answer": cached, "sources": []}
    return {**state, "cache_hit": False}


def node_retrieve(state: QueryState) -> QueryState:
    if state.get("blocked") or state.get("cache_hit"):
        return state
    results = retrieve_with_originals(state["sanitized_question"])

    context_parts = []
    sources = []
    for r in results:
        original = r.get("original") or {}
        # Prefer verbatim original text for the LLM's context; fall back to
        # the enhanced (summary) content only if no original text exists
        # (e.g. table/image-only chunk).
        text_for_context = original.get("raw_text") or r["enhanced_content"]
        context_parts.append(text_for_context)
        sources.append(
            {
                "source_file": r["metadata"].get("source_file"),
                "page_numbers": r["metadata"].get("page_numbers"),
                "chunk_type": r["metadata"].get("chunk_type"),
                "preview": text_for_context[:300],
                "tables": original.get("tables", []),
                "image_paths": original.get("image_paths", []),
            }
        )

    return {**state, "results": results, "context": "\n\n---\n\n".join(context_parts), "sources": sources}


def node_generate(state: QueryState) -> QueryState:
    if state.get("blocked") or state.get("cache_hit"):
        return state

    from ingestion.summarize import _invoke_with_retry  # reuse same 429 backoff

    llm = ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0, google_api_key=settings.google_api_key)

    prompt = f"""Answer the question using ONLY the provided context. If the
context does not contain the answer, say you don't have enough information —
do not make anything up.

QUESTION:
{state['sanitized_question']}

CONTEXT:
{state['context']}

ANSWER:"""

    try:
        response = _invoke_with_retry(llm, prompt)
        answer = response.content
    except Exception as e:
        log_event(logger, "generate_failed", error=str(e))
        answer = (
            "The answer generation service is temporarily unavailable (rate limit or quota "
            "exceeded). Please try again in a moment."
        )
    return {**state, "answer": answer}


def node_output_guardrail(state: QueryState) -> QueryState:
    if state.get("blocked") or state.get("cache_hit"):
        return state

    result = check_output(
        answer=state["answer"], context=state.get("context", ""), retrieved_any=bool(state.get("results"))
    )
    if not result.allowed:
        return {**state, "answer": result.reason, "output_warnings": []}
    return {**state, "answer": result.sanitized_text, "output_warnings": result.warnings}


def node_cache_store(state: QueryState) -> QueryState:
    if state.get("blocked") or state.get("cache_hit"):
        return state
    asyncio.run(cache.store(state["sanitized_question"], state["answer"]))
    return state


def build_query_graph():
    graph = StateGraph(QueryState)
    graph.add_node("input_guardrail", node_input_guardrail)
    graph.add_node("cache_lookup", node_cache_lookup)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("generate", node_generate)
    graph.add_node("output_guardrail", node_output_guardrail)
    graph.add_node("cache_store", node_cache_store)

    graph.set_entry_point("input_guardrail")
    graph.add_edge("input_guardrail", "cache_lookup")
    graph.add_edge("cache_lookup", "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "output_guardrail")
    graph.add_edge("output_guardrail", "cache_store")
    graph.add_edge("cache_store", END)

    return graph.compile()


_QUERY_GRAPH = build_query_graph()


def ask_question(question: str, session_id: str = "default") -> QueryState:
    log_event(logger, "query_received", session_id=session_id, question=question[:200])
    final_state = _QUERY_GRAPH.invoke({"question": question, "session_id": session_id})
    log_event(logger, "query_complete", session_id=session_id, blocked=final_state.get("blocked", False))
    return final_state
