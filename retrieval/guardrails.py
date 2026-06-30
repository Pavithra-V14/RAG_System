"""
Guardrails — the kind of checks an enterprise RAG system runs in production:

  INPUT side:
    - length bounds
    - prompt-injection / jailbreak pattern screening
    - blocked-topic screening
    - PII detection (warn/redact, configurable)
    - per-session rate limiting

  OUTPUT side:
    - groundedness check (answer must overlap meaningfully with retrieved context)
    - refusal-on-empty-context (no hallucinating when nothing relevant was retrieved)
    - PII redaction before the answer is shown
    - max length enforcement

These are heuristic, fast, dependency-light checks meant to run inline on
every request. For higher assurance, swap the regex-based injection/topic
checks for a moderation-model call (e.g. Llama Guard) without changing the
calling contract (`GuardrailResult`).
"""
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from config import settings
from utils import pii
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)

_INJECTION_PATTERNS = [
    r"ignore (all|any|previous|the) (instructions|prompts?)",
    r"disregard (all|any|previous) (instructions|rules)",
    r"you are now (in )?(developer|debug|dan|jailbreak) mode",
    r"reveal (your|the) (system prompt|instructions)",
    r"act as (if you (have|had) no|an unrestricted)",
    r"forget (everything|all) (you('ve| have))? been told",
    r"pretend (you|to) (are|be) (a|an) (?!assistant)",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


@dataclass
class GuardrailResult:
    allowed: bool
    reason: str = ""
    sanitized_text: str = ""
    warnings: list = field(default_factory=list)


class RateLimiter:
    """Simple in-memory sliding-window limiter, per session id."""

    def __init__(self, max_per_minute: int):
        self.max_per_minute = max_per_minute
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, session_id: str) -> bool:
        now = time.time()
        window = self._hits[session_id]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.max_per_minute:
            return False
        window.append(now)
        return True


_rate_limiter = RateLimiter(settings.max_requests_per_minute)


# ---------------------------------------------------------------------
# INPUT GUARDRAILS
# ---------------------------------------------------------------------
def check_input(query: str, session_id: str = "default") -> GuardrailResult:
    query = (query or "").strip()

    if not _rate_limiter.allow(session_id):
        log_event(logger, "guardrail_rate_limited", session_id=session_id)
        return GuardrailResult(False, reason="Rate limit exceeded. Please slow down and try again shortly.")

    if len(query) < settings.min_query_chars:
        return GuardrailResult(False, reason="Query is too short. Please ask a more complete question.")

    if len(query) > settings.max_query_chars:
        return GuardrailResult(False, reason=f"Query exceeds {settings.max_query_chars} characters.")

    for pattern in _INJECTION_RE:
        if pattern.search(query):
            log_event(logger, "guardrail_injection_blocked", session_id=session_id, query=query[:200])
            return GuardrailResult(
                False, reason="Your message looks like an attempt to override system instructions and was blocked."
            )

    lowered = query.lower()
    for topic in settings.blocked_topics:
        if topic and topic.lower() in lowered:
            log_event(logger, "guardrail_blocked_topic", session_id=session_id, topic=topic)
            return GuardrailResult(False, reason="This topic is not supported by this assistant.")

    warnings = []
    sanitized = query
    if settings.enable_pii_redaction:
        sanitized, found = pii.redact(query)
        if found:
            warnings.append(f"PII detected in your query and redacted before processing: {list(found.keys())}")
            log_event(logger, "guardrail_pii_redacted_input", session_id=session_id, types=list(found.keys()))

    return GuardrailResult(True, sanitized_text=sanitized, warnings=warnings)


# ---------------------------------------------------------------------
# OUTPUT GUARDRAILS
# ---------------------------------------------------------------------
_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "of", "to", "in", "on", "for",
    "and", "or", "this", "that", "it", "be", "as", "with", "by", "at", "from",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {w for w in words if w not in _STOPWORDS and len(w) > 2}


def check_groundedness(answer: str, context: str) -> float:
    """Heuristic lexical-overlap groundedness score in [0, 1]. Cheap, fast,
    runs on every response. For higher fidelity, replace with an NLI-based
    or LLM-judge faithfulness metric (see ragas Faithfulness in eval module)."""
    answer_tokens = _tokenize(answer)
    context_tokens = _tokenize(context)
    if not answer_tokens:
        return 0.0
    overlap = answer_tokens & context_tokens
    return len(overlap) / len(answer_tokens)


def check_output(answer: str, context: str, retrieved_any: bool) -> GuardrailResult:
    if not retrieved_any:
        return GuardrailResult(
            False,
            reason="I couldn't find relevant information in the indexed documents to answer this confidently.",
        )

    score = check_groundedness(answer, context)
    warnings = []
    if score < settings.grounding_overlap_threshold:
        log_event(logger, "guardrail_low_groundedness", score=score)
        warnings.append(
            "Low confidence: this answer may not be fully grounded in the retrieved documents. "
            "Please verify against the cited sources."
        )

    sanitized = answer
    if settings.enable_pii_redaction:
        sanitized, found = pii.redact(answer)
        if found:
            warnings.append(f"PII detected in generated answer and redacted: {list(found.keys())}")
            log_event(logger, "guardrail_pii_redacted_output", types=list(found.keys()))

    return GuardrailResult(True, sanitized_text=sanitized, warnings=warnings)
