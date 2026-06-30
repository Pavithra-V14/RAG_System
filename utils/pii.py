"""Lightweight PII detection & redaction. Not a substitute for a dedicated
DLP service in a real enterprise deployment (e.g. AWS Comprehend, Presidio,
Google DLP) — swap `redact()` for a call to one of those if needed."""
import re

_PATTERNS = {
    "EMAIL": re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"),
    "PHONE": re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3,4}\)?[-.\s]?){2,3}\d{3,4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "SSN_US": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "AADHAAR_IN": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


def detect(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for label, pattern in _PATTERNS.items():
        matches = pattern.findall(text)
        if matches:
            found[label] = matches
    return found


def redact(text: str) -> tuple[str, dict[str, list[str]]]:
    found = detect(text)
    redacted = text
    for label, pattern in _PATTERNS.items():
        redacted = pattern.sub(f"[REDACTED_{label}]", redacted)
    return redacted, found
