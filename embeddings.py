"""Singleton embedding model — loaded once, shared across ingestion & retrieval."""
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from config import settings


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
