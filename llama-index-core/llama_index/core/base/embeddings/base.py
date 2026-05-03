"""Base embeddings file."""

import asyncio
import logging
import uuid
from abc import abstractmethod
from enum import Enum
from hashlib import sha256
from typing import Any, Callable, Coroutine, List, Optional, Sequence, Tuple, cast
from typing_extensions import Self

import numpy as np
from llama_index.core.bridge.pydantic import (
    Field,
    ConfigDict,
    model_validator,
)
from llama_index.core.callbacks.base import CallbackManager
from llama_index.core.callbacks.schema import CBEventType, EventPayload
from llama_index.core.constants import (
    DEFAULT_EMBED_BATCH_SIZE,
)
from llama_index.core.instrumentation import DispatcherSpanMixin
from llama_index.core.schema import BaseNode, MetadataMode, TransformComponent
from llama_index.core.utils import get_tqdm_iterable
from llama_index.core.async_utils import run_jobs

# TODO: change to numpy array
Embedding = List[float]


from llama_index.core.instrumentation.events.embedding import (
    EmbeddingEndEvent,
    EmbeddingStartEvent,
)
import llama_index.core.instrumentation as instrument

dispatcher = instrument.get_dispatcher(__name__)
logger = logging.getLogger(__name__)


class SimilarityMode(str, Enum):
    """Modes for similarity/distance."""

    DEFAULT = "cosine"
    DOT_PRODUCT = "dot_product"
    EUCLIDEAN = "euclidean"


def mean_agg(embeddings: List[Embedding]) -> Embedding:
    """Mean aggregation for embeddings."""
    if not embeddings:
        raise ValueError("No embeddings to aggregate")

    return np.array(embeddings).mean(axis=0).tolist()


def similarity(
    embedding1: Embedding,
    embedding2: Embedding,
    mode: SimilarityMode = SimilarityMode.DEFAULT,
) -> float:
    """Get embedding similarity."""
    if mode == SimilarityMode.EUCLIDEAN:
        # Using -euclidean distance as similarity to achieve same ranking order
        return -float(np.linalg.norm(np.array(embedding1) - np.array(embedding2)))
    elif mode == SimilarityMode.DOT_PRODUCT:
        return np.dot(embedding1, embedding2)
    else:
        product = np.dot(embedding1, embedding2)
        norm = np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
        return product / norm


def _get_embedding_cache_key(
    text: str, 
    model_name: str, 
    embedding_type: str = "text"
) -> str:
    """
    Generate a stable cache key for embeddings.
    
    The key includes:
    - Embedding type: "text" (for document embeddings) or "query" (for query embeddings)
    - Model name
    - SHA256 hash of the text content
    
    This ensures:
    1. Same text with same model and same type gets same key
    2. Different models don't share cache
    3. Different embedding types (text vs query) don't share cache
    4. Key is short and stable (using hash instead of full text)
    """
    text_hash = sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{embedding_type}:{model_name}:{text_hash}"


def _extract_embedding_from_cache_value(cached_value) -> Optional[Embedding]:
    """
    Extract embedding from cache value, supporting both old and new formats.
    
    Old format: {uuid: embedding}
    New format: embedding (list)
    
    Returns None if the value is invalid.
    """
    if cached_value is None:
        return None
    
    if isinstance(cached_value, dict) and len(cached_value) > 0:
        first_key = next(iter(cached_value.keys()))
        return cached_value[first_key]
    
    if isinstance(cached_value, list):
        return cached_value
    
    return None


class EmbeddingCacheStats:
    """Simple statistics tracker for embedding cache."""

    def __init__(self) -> None:
        self._hits: int = 0
        self._misses: int = 0
        self._fallbacks: int = 0

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def fallbacks(self) -> int:
        return self._fallbacks

    @property
    def total_queries(self) -> int:
        return self._hits + self._misses

    @property
    def hit_rate(self) -> float:
        total = self.total_queries
        if total == 0:
            return 0.0
        return self._hits / total

    def record_hit(self, count: int = 1) -> None:
        self._hits += count
        logger.debug(f"Embedding cache hit(s): {count}")

    def record_miss(self, count: int = 1) -> None:
        self._misses += count
        logger.debug(f"Embedding cache miss(es): {count}")

    def record_fallback(self, count: int = 1, reason: str = "") -> None:
        self._fallbacks += count
        logger.warning(f"Embedding cache fallback(s): {count}. Reason: {reason}")

    def reset(self) -> None:
        self._hits = 0
        self._misses = 0
        self._fallbacks = 0

    def __repr__(self) -> str:
        return (
            f"EmbeddingCacheStats(hits={self._hits}, misses={self._misses}, "
            f"fallbacks={self._fallbacks}, hit_rate={self.hit_rate:.2%})"
        )


class BaseEmbedding(TransformComponent, DispatcherSpanMixin):
    """Base class for embeddings."""

    model_config = ConfigDict(
        protected_namespaces=("pydantic_model_",), arbitrary_types_allowed=True
    )
    model_name: str = Field(
        default="unknown", description="The name of the embedding model."
    )
    embed_batch_size: int = Field(
        default=DEFAULT_EMBED_BATCH_SIZE,
        description="The batch size for embedding calls.",
        gt=0,
        le=2048,
    )
    callback_manager: CallbackManager = Field(
        default_factory=lambda: CallbackManager([]), exclude=True
    )
    num_workers: Optional[int] = Field(
        default=None,
        description="The number of workers to use for async embedding calls.",
    )
    # Use Any to avoid import loops
    embeddings_cache: Optional[Any] = Field(
        default=None,
        description="Cache for the embeddings: if None, the embeddings are not cached",
    )
    # Expected type: BaseRateLimiter (from llama_index.core.rate_limiter)
    rate_limiter: Optional[Any] = Field(
        default=None,
        description="Rate limiter instance to throttle API calls.",
        exclude=True,
    )

    @model_validator(mode="after")
    def check_base_embeddings_class(self) -> Self:
        from llama_index.core.storage.kvstore.types import BaseKVStore

        if self.callback_manager is None:
            self.callback_manager = CallbackManager([])
        if self.embeddings_cache is not None and not isinstance(
            self.embeddings_cache, BaseKVStore
        ):
            raise TypeError("embeddings_cache must be of type BaseKVStore")
        if not hasattr(self, "_cache_stats"):
            self._cache_stats = EmbeddingCacheStats()
        return self

    @property
    def cache_stats(self) -> EmbeddingCacheStats:
        """Get the cache statistics for this embedding model."""
        if not hasattr(self, "_cache_stats"):
            self._cache_stats = EmbeddingCacheStats()
        return self._cache_stats

    @abstractmethod
    def _get_query_embedding(self, query: str) -> Embedding:
        """
        Embed the input query synchronously.

        Subclasses should implement this method. Reference get_query_embedding's
        docstring for more information.
        """

    @abstractmethod
    async def _aget_query_embedding(self, query: str) -> Embedding:
        """
        Embed the input query asynchronously.

        Subclasses should implement this method. Reference get_query_embedding's
        docstring for more information.
        """

    @dispatcher.span
    def get_query_embedding(self, query: str) -> Embedding:
        """
        Embed the input query.

        When embedding a query, depending on the model, a special instruction
        can be prepended to the raw query string. For example, "Represent the
        question for retrieving supporting documents: ". If you're curious,
        other examples of predefined instructions can be found in
        embeddings/huggingface_utils.py.
        """
        model_dict = self.to_dict()
        model_dict.pop("api_key", None)
        dispatcher.event(
            EmbeddingStartEvent(
                model_dict=model_dict,
            )
        )
        with self.callback_manager.event(
            CBEventType.EMBEDDING, payload={EventPayload.SERIALIZED: self.to_dict()}
        ) as event:
            if not self.embeddings_cache:
                if self.rate_limiter is not None:
                    self.rate_limiter.acquire()
                query_embedding = self._get_query_embedding(query)
            else:
                try:
                    cache_key = _get_embedding_cache_key(query, self.model_name, embedding_type="query")
                    cached_emb = self.embeddings_cache.get(
                        key=cache_key, collection="embeddings"
                    )
                    
                    if cached_emb is None:
                        cached_emb = self.embeddings_cache.get(
                            key=query, collection="embeddings"
                        )
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        query_embedding = extracted_emb
                        self.cache_stats.record_hit()
                    else:
                        self.cache_stats.record_miss()
                        if self.rate_limiter is not None:
                            self.rate_limiter.acquire()
                        query_embedding = self._get_query_embedding(query)
                        
                        self.embeddings_cache.put(
                            key=cache_key,
                            val=query_embedding,
                            collection="embeddings",
                        )
                        
                        self.embeddings_cache.put(
                            key=query,
                            val={uuid.uuid4().hex: query_embedding},
                            collection="embeddings",
                        )
                except Exception as e:
                    self.cache_stats.record_fallback(reason=str(e))
                    if self.rate_limiter is not None:
                        self.rate_limiter.acquire()
                    query_embedding = self._get_query_embedding(query)

            event.on_end(
                payload={
                    EventPayload.CHUNKS: [query],
                    EventPayload.EMBEDDINGS: [query_embedding],
                },
            )
        dispatcher.event(
            EmbeddingEndEvent(
                chunks=[query],
                embeddings=[query_embedding],
            )
        )
        return query_embedding

    @dispatcher.span
    async def aget_query_embedding(self, query: str) -> Embedding:
        """Get query embedding."""
        model_dict = self.to_dict()
        model_dict.pop("api_key", None)
        dispatcher.event(
            EmbeddingStartEvent(
                model_dict=model_dict,
            )
        )
        with self.callback_manager.event(
            CBEventType.EMBEDDING, payload={EventPayload.SERIALIZED: self.to_dict()}
        ) as event:
            if not self.embeddings_cache:
                if self.rate_limiter is not None:
                    await self.rate_limiter.async_acquire()
                query_embedding = await self._aget_query_embedding(query)
            else:
                try:
                    cache_key = _get_embedding_cache_key(query, self.model_name, embedding_type="query")
                    cached_emb = await self.embeddings_cache.aget(
                        key=cache_key, collection="embeddings"
                    )
                    
                    if cached_emb is None:
                        cached_emb = await self.embeddings_cache.aget(
                            key=query, collection="embeddings"
                        )
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        query_embedding = extracted_emb
                        self.cache_stats.record_hit()
                    else:
                        self.cache_stats.record_miss()
                        if self.rate_limiter is not None:
                            await self.rate_limiter.async_acquire()
                        query_embedding = await self._aget_query_embedding(query)
                        
                        await self.embeddings_cache.aput(
                            key=cache_key,
                            val=query_embedding,
                            collection="embeddings",
                        )
                        
                        await self.embeddings_cache.aput(
                            key=query,
                            val={uuid.uuid4().hex: query_embedding},
                            collection="embeddings",
                        )
                except Exception as e:
                    self.cache_stats.record_fallback(reason=str(e))
                    if self.rate_limiter is not None:
                        await self.rate_limiter.async_acquire()
                    query_embedding = await self._aget_query_embedding(query)

            event.on_end(
                payload={
                    EventPayload.CHUNKS: [query],
                    EventPayload.EMBEDDINGS: [query_embedding],
                },
            )
        dispatcher.event(
            EmbeddingEndEvent(
                chunks=[query],
                embeddings=[query_embedding],
            )
        )
        return query_embedding

    def get_agg_embedding_from_queries(
        self,
        queries: List[str],
        agg_fn: Optional[Callable[..., Embedding]] = None,
    ) -> Embedding:
        """Get aggregated embedding from multiple queries."""
        query_embeddings = [self.get_query_embedding(query) for query in queries]
        agg_fn = agg_fn or mean_agg
        return agg_fn(query_embeddings)

    async def aget_agg_embedding_from_queries(
        self,
        queries: List[str],
        agg_fn: Optional[Callable[..., Embedding]] = None,
    ) -> Embedding:
        """Async get aggregated embedding from multiple queries."""
        query_embeddings = [await self.aget_query_embedding(query) for query in queries]
        agg_fn = agg_fn or mean_agg
        return agg_fn(query_embeddings)

    @abstractmethod
    def _get_text_embedding(self, text: str) -> Embedding:
        """
        Embed the input text synchronously.

        Subclasses should implement this method. Reference get_text_embedding's
        docstring for more information.
        """

    async def _aget_text_embedding(self, text: str) -> Embedding:
        """
        Embed the input text asynchronously.

        Subclasses can implement this method if there is a true async
        implementation. Reference get_text_embedding's docstring for more
        information.
        """
        # Default implementation just falls back on _get_text_embedding
        return self._get_text_embedding(text)

    def _get_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        """
        Embed the input sequence of text synchronously.

        Subclasses can implement this method if batch queries are supported.
        """
        # Default implementation just loops over _get_text_embedding
        return [self._get_text_embedding(text) for text in texts]

    async def _aget_text_embeddings(self, texts: List[str]) -> List[Embedding]:
        """
        Embed the input sequence of text asynchronously.

        Subclasses can implement this method if batch queries are supported.
        """
        return await asyncio.gather(
            *[self._aget_text_embedding(text) for text in texts]
        )

    async def _aget_text_embeddings_rate_limited(
        self, texts: List[str]
    ) -> List[Embedding]:
        """Acquire rate limiter before delegating to _aget_text_embeddings."""
        if self.rate_limiter is not None:
            await self.rate_limiter.async_acquire()
        return await self._aget_text_embeddings(texts)

    def _get_text_embeddings_cached(self, texts: List[str]) -> List[Embedding]:
        """
        Get text embeddings from cache. If not in cache, generate them.
        
        Optimizations:
        - Stable cache key (text hash + model name)
        - Deduplicate texts within the same batch
        - Track cache hits/misses/fallbacks
        - Fallback to direct computation on cache errors
        """
        if self.embeddings_cache is None:
            raise ValueError("embeddings_cache must be defined")

        embeddings: List[Optional[Embedding]] = [None for _ in range(len(texts))]
        
        hit_count = 0
        miss_count = 0
        fallback_count = 0
        
        cache_keys: List[Optional[str]] = [None for _ in range(len(texts))]
        text_to_unique_idx: Dict[str, int] = {}
        unique_indices: List[int] = []
        
        try:
            for i, txt in enumerate(texts):
                cache_key = _get_embedding_cache_key(txt, self.model_name, embedding_type="text")
                cache_keys[i] = cache_key
                
                if txt in text_to_unique_idx:
                    continue
                text_to_unique_idx[txt] = len(unique_indices)
                unique_indices.append(i)
            
            unique_texts = [texts[i] for i in unique_indices]
            unique_cache_keys = [cache_keys[i] for i in unique_indices]
            
            unique_embeddings: List[Optional[Embedding]] = [None for _ in range(len(unique_texts))]
            non_cached_unique_indices: List[int] = []
            
            for unique_i, (orig_i, cache_key) in enumerate(zip(unique_indices, unique_cache_keys)):
                txt = unique_texts[unique_i]
                try:
                    cached_emb = self.embeddings_cache.get(key=cache_key, collection="embeddings")
                    
                    if cached_emb is None:
                        cached_emb = self.embeddings_cache.get(key=txt, collection="embeddings")
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        unique_embeddings[unique_i] = extracted_emb
                        hit_count += 1
                    else:
                        non_cached_unique_indices.append(unique_i)
                except Exception:
                    non_cached_unique_indices.append(unique_i)
                    fallback_count += 1
            
            miss_count = len(non_cached_unique_indices)
            
            if non_cached_unique_indices:
                texts_to_embed = [unique_texts[i] for i in non_cached_unique_indices]
                cache_keys_to_store = [unique_cache_keys[i] for i in non_cached_unique_indices]
                
                text_embeddings = self._get_text_embeddings(texts_to_embed)
                
                for j, (unique_i, text_embedding, cache_key) in enumerate(zip(
                    non_cached_unique_indices, text_embeddings, cache_keys_to_store
                )):
                    unique_embeddings[unique_i] = text_embedding
                    txt = unique_texts[unique_i]
                    
                    try:
                        self.embeddings_cache.put(
                            key=cache_key,
                            val=text_embedding,
                            collection="embeddings",
                        )
                        
                        self.embeddings_cache.put(
                            key=txt,
                            val={uuid.uuid4().hex: text_embedding},
                            collection="embeddings",
                        )
                    except Exception as e:
                        logger.warning(f"Failed to store embedding in cache: {e}")
            
            for i, txt in enumerate(texts):
                unique_i = text_to_unique_idx[txt]
                embeddings[i] = unique_embeddings[unique_i]
        
        except Exception as e:
            fallback_count = len(texts) - hit_count
            miss_count = 0
            logger.warning(f"Cache operation failed, falling back to direct embedding: {e}")
            
            text_embeddings = self._get_text_embeddings(texts)
            for i, emb in enumerate(text_embeddings):
                embeddings[i] = emb
        
        if hit_count > 0:
            self.cache_stats.record_hit(hit_count)
        if miss_count > 0:
            self.cache_stats.record_miss(miss_count)
        if fallback_count > 0:
            self.cache_stats.record_fallback(fallback_count, reason="cache_operation_error")
        
        return cast(List[Embedding], embeddings)

    async def _aget_text_embeddings_cached(self, texts: List[str]) -> List[Embedding]:
        """
        Asynchronously get text embeddings from cache. If not in cache, generate them.
        
        Optimizations:
        - Stable cache key (text hash + model name)
        - Deduplicate texts within the same batch
        - Track cache hits/misses/fallbacks
        - Fallback to direct computation on cache errors
        """
        if self.embeddings_cache is None:
            raise ValueError("embeddings_cache must be defined")

        embeddings: List[Optional[Embedding]] = [None for _ in range(len(texts))]
        
        hit_count = 0
        miss_count = 0
        fallback_count = 0
        
        cache_keys: List[Optional[str]] = [None for _ in range(len(texts))]
        text_to_unique_idx: Dict[str, int] = {}
        unique_indices: List[int] = []
        
        try:
            for i, txt in enumerate(texts):
                cache_key = _get_embedding_cache_key(txt, self.model_name, embedding_type="text")
                cache_keys[i] = cache_key
                
                if txt in text_to_unique_idx:
                    continue
                text_to_unique_idx[txt] = len(unique_indices)
                unique_indices.append(i)
            
            unique_texts = [texts[i] for i in unique_indices]
            unique_cache_keys = [cache_keys[i] for i in unique_indices]
            
            unique_embeddings: List[Optional[Embedding]] = [None for _ in range(len(unique_texts))]
            non_cached_unique_indices: List[int] = []
            
            for unique_i, (orig_i, cache_key) in enumerate(zip(unique_indices, unique_cache_keys)):
                txt = unique_texts[unique_i]
                try:
                    cached_emb = await self.embeddings_cache.aget(key=cache_key, collection="embeddings")
                    
                    if cached_emb is None:
                        cached_emb = await self.embeddings_cache.aget(key=txt, collection="embeddings")
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        unique_embeddings[unique_i] = extracted_emb
                        hit_count += 1
                    else:
                        non_cached_unique_indices.append(unique_i)
                except Exception:
                    non_cached_unique_indices.append(unique_i)
                    fallback_count += 1
            
            miss_count = len(non_cached_unique_indices)
            
            if non_cached_unique_indices:
                texts_to_embed = [unique_texts[i] for i in non_cached_unique_indices]
                cache_keys_to_store = [unique_cache_keys[i] for i in non_cached_unique_indices]
                
                text_embeddings = await self._aget_text_embeddings(texts_to_embed)
                
                for j, (unique_i, text_embedding, cache_key) in enumerate(zip(
                    non_cached_unique_indices, text_embeddings, cache_keys_to_store
                )):
                    unique_embeddings[unique_i] = text_embedding
                    txt = unique_texts[unique_i]
                    
                    try:
                        await self.embeddings_cache.aput(
                            key=cache_key,
                            val=text_embedding,
                            collection="embeddings",
                        )
                        
                        await self.embeddings_cache.aput(
                            key=txt,
                            val={uuid.uuid4().hex: text_embedding},
                            collection="embeddings",
                        )
                    except Exception as e:
                        logger.warning(f"Failed to store embedding in cache: {e}")
            
            for i, txt in enumerate(texts):
                unique_i = text_to_unique_idx[txt]
                embeddings[i] = unique_embeddings[unique_i]
        
        except Exception as e:
            fallback_count = len(texts) - hit_count
            miss_count = 0
            logger.warning(f"Cache operation failed, falling back to direct embedding: {e}")
            
            text_embeddings = await self._aget_text_embeddings(texts)
            for i, emb in enumerate(text_embeddings):
                embeddings[i] = emb
        
        if hit_count > 0:
            self.cache_stats.record_hit(hit_count)
        if miss_count > 0:
            self.cache_stats.record_miss(miss_count)
        if fallback_count > 0:
            self.cache_stats.record_fallback(fallback_count, reason="cache_operation_error")
        
        return cast(List[Embedding], embeddings)

    @dispatcher.span
    def get_text_embedding(self, text: str) -> Embedding:
        """
        Embed the input text.

        When embedding text, depending on the model, a special instruction
        can be prepended to the raw text string. For example, "Represent the
        document for retrieval: ". If you're curious, other examples of
        predefined instructions can be found in embeddings/huggingface_utils.py.
        """
        model_dict = self.to_dict()
        model_dict.pop("api_key", None)
        dispatcher.event(
            EmbeddingStartEvent(
                model_dict=model_dict,
            )
        )
        with self.callback_manager.event(
            CBEventType.EMBEDDING, payload={EventPayload.SERIALIZED: self.to_dict()}
        ) as event:
            if not self.embeddings_cache:
                if self.rate_limiter is not None:
                    self.rate_limiter.acquire()
                text_embedding = self._get_text_embedding(text)
            else:
                try:
                    cache_key = _get_embedding_cache_key(text, self.model_name, embedding_type="text")
                    cached_emb = self.embeddings_cache.get(
                        key=cache_key, collection="embeddings"
                    )
                    
                    if cached_emb is None:
                        cached_emb = self.embeddings_cache.get(
                            key=text, collection="embeddings"
                        )
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        text_embedding = extracted_emb
                        self.cache_stats.record_hit()
                    else:
                        self.cache_stats.record_miss()
                        if self.rate_limiter is not None:
                            self.rate_limiter.acquire()
                        text_embedding = self._get_text_embedding(text)
                        
                        self.embeddings_cache.put(
                            key=cache_key,
                            val=text_embedding,
                            collection="embeddings",
                        )
                        
                        self.embeddings_cache.put(
                            key=text,
                            val={uuid.uuid4().hex: text_embedding},
                            collection="embeddings",
                        )
                except Exception as e:
                    self.cache_stats.record_fallback(reason=str(e))
                    if self.rate_limiter is not None:
                        self.rate_limiter.acquire()
                    text_embedding = self._get_text_embedding(text)

            event.on_end(
                payload={
                    EventPayload.CHUNKS: [text],
                    EventPayload.EMBEDDINGS: [text_embedding],
                }
            )
        dispatcher.event(
            EmbeddingEndEvent(
                chunks=[text],
                embeddings=[text_embedding],
            )
        )
        return text_embedding

    @dispatcher.span
    async def aget_text_embedding(self, text: str) -> Embedding:
        """Async get text embedding."""
        model_dict = self.to_dict()
        model_dict.pop("api_key", None)
        dispatcher.event(
            EmbeddingStartEvent(
                model_dict=model_dict,
            )
        )
        with self.callback_manager.event(
            CBEventType.EMBEDDING, payload={EventPayload.SERIALIZED: self.to_dict()}
        ) as event:
            if not self.embeddings_cache:
                if self.rate_limiter is not None:
                    await self.rate_limiter.async_acquire()
                text_embedding = await self._aget_text_embedding(text)
            else:
                try:
                    cache_key = _get_embedding_cache_key(text, self.model_name, embedding_type="text")
                    cached_emb = await self.embeddings_cache.aget(
                        key=cache_key, collection="embeddings"
                    )
                    
                    if cached_emb is None:
                        cached_emb = await self.embeddings_cache.aget(
                            key=text, collection="embeddings"
                        )
                    
                    extracted_emb = _extract_embedding_from_cache_value(cached_emb)
                    if extracted_emb is not None:
                        text_embedding = extracted_emb
                        self.cache_stats.record_hit()
                    else:
                        self.cache_stats.record_miss()
                        if self.rate_limiter is not None:
                            await self.rate_limiter.async_acquire()
                        text_embedding = await self._aget_text_embedding(text)
                        
                        await self.embeddings_cache.aput(
                            key=cache_key,
                            val=text_embedding,
                            collection="embeddings",
                        )
                        
                        await self.embeddings_cache.aput(
                            key=text,
                            val={uuid.uuid4().hex: text_embedding},
                            collection="embeddings",
                        )
                except Exception as e:
                    self.cache_stats.record_fallback(reason=str(e))
                    if self.rate_limiter is not None:
                        await self.rate_limiter.async_acquire()
                    text_embedding = await self._aget_text_embedding(text)

            event.on_end(
                payload={
                    EventPayload.CHUNKS: [text],
                    EventPayload.EMBEDDINGS: [text_embedding],
                }
            )
        dispatcher.event(
            EmbeddingEndEvent(
                chunks=[text],
                embeddings=[text_embedding],
            )
        )
        return text_embedding

    @dispatcher.span
    def get_text_embedding_batch(
        self,
        texts: List[str],
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[Embedding]:
        """Get a list of text embeddings, with batching."""
        cur_batch: List[str] = []
        result_embeddings: List[Embedding] = []

        queue_with_progress = enumerate(
            get_tqdm_iterable(texts, show_progress, "Generating embeddings")
        )

        model_dict = self.to_dict()
        model_dict.pop("api_key", None)
        for idx, text in queue_with_progress:
            cur_batch.append(text)
            if idx == len(texts) - 1 or len(cur_batch) == self.embed_batch_size:
                # flush
                dispatcher.event(
                    EmbeddingStartEvent(
                        model_dict=model_dict,
                    )
                )
                with self.callback_manager.event(
                    CBEventType.EMBEDDING,
                    payload={EventPayload.SERIALIZED: self.to_dict()},
                ) as event:
                    if self.rate_limiter is not None:
                        self.rate_limiter.acquire()
                    if not self.embeddings_cache:
                        embeddings = self._get_text_embeddings(cur_batch)
                    elif self.embeddings_cache is not None:
                        embeddings = self._get_text_embeddings_cached(cur_batch)
                    result_embeddings.extend(embeddings)
                    event.on_end(
                        payload={
                            EventPayload.CHUNKS: cur_batch,
                            EventPayload.EMBEDDINGS: embeddings,
                        },
                    )
                dispatcher.event(
                    EmbeddingEndEvent(
                        chunks=cur_batch,
                        embeddings=embeddings,
                    )
                )
                cur_batch = []

        return result_embeddings

    @dispatcher.span
    async def aget_text_embedding_batch(
        self,
        texts: List[str],
        show_progress: bool = False,
        **kwargs: Any,
    ) -> List[Embedding]:
        """Asynchronously get a list of text embeddings, with batching."""
        num_workers = self.num_workers

        model_dict = self.to_dict()
        model_dict.pop("api_key", None)

        cur_batch: List[str] = []
        embeddings_coroutines: List[Coroutine] = []
        callback_payloads: List[Tuple[str, List[str]]] = []

        # for idx, text in queue_with_progress:
        for idx, text in enumerate(texts):
            cur_batch.append(text)
            if idx == len(texts) - 1 or len(cur_batch) == self.embed_batch_size:
                # flush
                dispatcher.event(
                    EmbeddingStartEvent(
                        model_dict=model_dict,
                    )
                )
                event_id = self.callback_manager.on_event_start(
                    CBEventType.EMBEDDING,
                    payload={EventPayload.SERIALIZED: self.to_dict()},
                )
                callback_payloads.append((event_id, cur_batch))

                if not self.embeddings_cache:
                    embeddings_coroutines.append(
                        self._aget_text_embeddings_rate_limited(cur_batch)
                    )
                elif self.embeddings_cache is not None:
                    embeddings_coroutines.append(
                        self._aget_text_embeddings_cached(cur_batch)
                    )

                cur_batch = []

        # flatten the results of asyncio.gather, which is a list of embeddings lists
        if len(embeddings_coroutines) > 0:
            if num_workers and num_workers > 1:
                nested_embeddings = await run_jobs(
                    embeddings_coroutines,
                    show_progress=show_progress,
                    workers=self.num_workers,
                    desc="Generating embeddings",
                )
            elif show_progress:
                try:
                    from tqdm.asyncio import tqdm_asyncio

                    nested_embeddings = await tqdm_asyncio.gather(
                        *embeddings_coroutines,
                        total=len(embeddings_coroutines),
                        desc="Generating embeddings",
                    )
                except ImportError:
                    nested_embeddings = await asyncio.gather(*embeddings_coroutines)
            else:
                nested_embeddings = await asyncio.gather(*embeddings_coroutines)
        else:
            nested_embeddings = []

        result_embeddings = [
            embedding for embeddings in nested_embeddings for embedding in embeddings
        ]

        for (event_id, text_batch), embeddings in zip(
            callback_payloads, nested_embeddings
        ):
            dispatcher.event(
                EmbeddingEndEvent(
                    chunks=text_batch,
                    embeddings=embeddings,
                )
            )
            self.callback_manager.on_event_end(
                CBEventType.EMBEDDING,
                payload={
                    EventPayload.CHUNKS: text_batch,
                    EventPayload.EMBEDDINGS: embeddings,
                },
                event_id=event_id,
            )

        return result_embeddings

    def similarity(
        self,
        embedding1: Embedding,
        embedding2: Embedding,
        mode: SimilarityMode = SimilarityMode.DEFAULT,
    ) -> float:
        """Get embedding similarity."""
        return similarity(embedding1=embedding1, embedding2=embedding2, mode=mode)

    def __call__(self, nodes: Sequence[BaseNode], **kwargs: Any) -> Sequence[BaseNode]:
        embeddings = self.get_text_embedding_batch(
            [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes],
            **kwargs,
        )

        for node, embedding in zip(nodes, embeddings):
            node.embedding = embedding

        return nodes

    async def acall(
        self, nodes: Sequence[BaseNode], **kwargs: Any
    ) -> Sequence[BaseNode]:
        embeddings = await self.aget_text_embedding_batch(
            [node.get_content(metadata_mode=MetadataMode.EMBED) for node in nodes],
            **kwargs,
        )

        for node, embedding in zip(nodes, embeddings):
            node.embedding = embedding

        return nodes
