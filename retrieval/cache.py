"""Optional semantic cache. If ENABLE_CACHE is false or the backend is
unreachable, every call becomes a no-op so the system keeps working without
Redis/Valkey present — required for it to run in lightweight/dev/test envs."""
from config import settings
from utils.logging_config import get_logger, log_event

logger = get_logger(__name__)


class NullCache:
    async def check(self, question: str):
        return None

    async def store(self, question: str, answer: str):
        return None


class SemanticCacheClient:
    def __init__(self):
        self._cache = None
        self._initialized = False

    async def _ensure_init(self):
        if self._initialized:
            return
        self._initialized = True
        if not settings.enable_cache or not settings.cache_url:
            self._cache = None
            return
        try:
            import valkey.asyncio as valkey
            from sentence_transformers import SentenceTransformer
            from betterdb_semantic_cache import SemanticCache, SemanticCacheOptions

            model = SentenceTransformer(settings.embedding_model_name.split("/")[-1])

            async def embed_fn(texts):
                return model.encode(texts, normalize_embeddings=True).tolist()

            client = valkey.from_url(settings.cache_url)
            self._cache = SemanticCache(
                SemanticCacheOptions(
                    client=client, embed_fn=embed_fn, default_threshold=settings.cache_threshold
                )
            )
            await self._cache.initialize()
            log_event(logger, "semantic_cache_initialized")
        except Exception as e:
            log_event(logger, "semantic_cache_init_failed_fallback_to_noop", error=str(e))
            self._cache = None

    async def check(self, question: str):
        await self._ensure_init()
        if self._cache is None:
            return None
        try:
            result = await self._cache.check(question)
            return result.response if getattr(result, "hit", False) else None
        except Exception as e:
            log_event(logger, "semantic_cache_check_failed", error=str(e))
            return None

    async def store(self, question: str, answer: str):
        await self._ensure_init()
        if self._cache is None:
            return
        try:
            await self._cache.store(question, answer)
        except Exception as e:
            log_event(logger, "semantic_cache_store_failed", error=str(e))


cache = SemanticCacheClient()
