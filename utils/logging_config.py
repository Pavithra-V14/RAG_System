"""Structured logging for audit trails — required in any enterprise RAG system
so every query, retrieval, guardrail decision and LLM call is traceable."""
import json
import logging
import os
import sys
import time
from config import settings

os.makedirs(settings.log_dir, exist_ok=True)


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            payload.update(record.extra_fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%Y-%m-%d %H:%M:%S')} | {record.levelname} | {record.name} | {record.getMessage()}"
        extra = getattr(record, "extra_fields", None)
        if extra:
            details = " ".join(f"{k}={v!r}" for k, v in extra.items() if k != "message")
            if details:
                base += f" | {details}"
        return base


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(os.path.join(settings.log_dir, "rag_system.log"), encoding="utf-8")
    file_handler.setFormatter(JSONFormatter())

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(ConsoleFormatter())

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, message: str, **fields):
    logger.info(message, extra={"extra_fields": fields})
