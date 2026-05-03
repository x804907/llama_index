"""Test cases for embedding batch and cache optimizations.

This file tests:
1. Duplicate texts in a batch are only embedded once
2. Batch inputs return correct results in order
3. Cache hits prevent model calls
4. Different models don't share cache
5. Fallback to direct computation on cache errors
6. Cache statistics are tracked correctly
"""

import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from hashlib import sha256

from llama_index.core import MockEmbedding
from llama_index.core.base.embeddings.base import (
    _get_embedding_cache_key,
    EmbeddingCacheStats,
)
from llama_index.core.storage.kvstore import SimpleKVStore


def _get_old_cache_key(text: str) -> str:
    """Old cache key format (just text)."""
    return text


def _get_new_cache_key(text: str, model_name: str, embedding_type: str = "text") -> str:
    """New cache key format (embedding_type + model_name + text_hash)."""
    text_hash = sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{embedding_type}:{model_name}:{text_hash}"


class TestEmbeddingCacheKey:
    """Tests for stable cache key generation."""

    def test_same_text_same_model_same_key(self):
        """Same text with same model should produce same key."""
        text = "Hello world"
        model_name = "test-model"
        
        key1 = _get_embedding_cache_key(text, model_name)
        key2 = _get_embedding_cache_key(text, model_name)
        
        assert key1 == key2
        assert model_name in key1

    def test_different_text_different_key(self):
        """Different text should produce different keys."""
        model_name = "test-model"
        
        key1 = _get_embedding_cache_key("text1", model_name)
        key2 = _get_embedding_cache_key("text2", model_name)
        
        assert key1 != key2

    def test_different_model_different_key(self):
        """Different models should produce different keys even for same text."""
        text = "Hello world"
        
        key1 = _get_embedding_cache_key(text, "model1")
        key2 = _get_embedding_cache_key(text, "model2")
        
        assert key1 != key2

    def test_unicode_text_handling(self):
        """Unicode text should be handled correctly."""
        text = "你好世界 🌍"
        model_name = "test-model"
        
        key = _get_embedding_cache_key(text, model_name)
        
        assert key is not None
        assert model_name in key


class TestEmbeddingCacheStats:
    """Tests for cache statistics tracking."""

    def test_initial_state(self):
        """Initial state should have zero counts."""
        stats = EmbeddingCacheStats()
        
        assert stats.hits == 0
        assert stats.misses == 0
        assert stats.fallbacks == 0
        assert stats.total_queries == 0
        assert stats.hit_rate == 0.0

    def test_record_hit(self):
        """Recording hits should increment hit count."""
        stats = EmbeddingCacheStats()
        
        stats.record_hit()
        assert stats.hits == 1
        assert stats.total_queries == 1
        
        stats.record_hit(5)
        assert stats.hits == 6
        assert stats.total_queries == 6

    def test_record_miss(self):
        """Recording misses should increment miss count."""
        stats = EmbeddingCacheStats()
        
        stats.record_miss()
        assert stats.misses == 1
        assert stats.total_queries == 1
        
        stats.record_miss(3)
        assert stats.misses == 4
        assert stats.total_queries == 4

    def test_hit_rate_calculation(self):
        """Hit rate should be calculated correctly."""
        stats = EmbeddingCacheStats()
        
        stats.record_hit(3)
        stats.record_miss(1)
        
        assert stats.hit_rate == 0.75
        assert stats.total_queries == 4

    def test_reset(self):
        """Reset should clear all counts."""
        stats = EmbeddingCacheStats()
        
        stats.record_hit(5)
        stats.record_miss(3)
        stats.record_fallback(2)
        
        stats.reset()
        
        assert stats.hits == 0
        assert stats.misses == 0
        assert stats.fallbacks == 0


class TestBatchDeduplication:
    """Tests for batch deduplication optimization."""

    def test_duplicate_texts_in_batch_only_embedded_once_sync(self):
        """Duplicate texts in the same batch should only call embedding model once."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache)
        
        texts = ["Hello", "Hello", "Hello", "World", "World"]
        
        call_count = 0
        original_texts = None
        
        def track_calls(texts_list):
            nonlocal call_count, original_texts
            call_count += 1
            original_texts = texts_list
            return [[float(i) for i in range(4)] for _ in texts_list]
        
        with patch.object(
            embed_model,
            "_get_text_embeddings",
            side_effect=track_calls,
        ):
            result = embed_model.get_text_embedding_batch(texts)
            
            assert call_count == 1
            assert len(original_texts) == 2
            assert set(original_texts) == {"Hello", "World"}
            
            assert len(result) == 5
            assert result[0] == result[1] == result[2]
            assert result[3] == result[4]

    @pytest.mark.asyncio
    async def test_duplicate_texts_in_batch_only_embedded_once_async(self):
        """Duplicate texts in the same batch should only call embedding model once (async)."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache)
        
        texts = ["Hello", "Hello", "Hello", "World", "World"]
        
        call_count = 0
        original_texts = None
        
        async def track_calls(texts_list):
            nonlocal call_count, original_texts
            call_count += 1
            original_texts = texts_list
            return [[float(i) for i in range(4)] for _ in texts_list]
        
        with patch.object(
            embed_model,
            "_aget_text_embeddings",
            side_effect=track_calls,
        ):
            result = await embed_model.aget_text_embedding_batch(texts)
            
            assert call_count == 1
            assert len(original_texts) == 2
            assert set(original_texts) == {"Hello", "World"}
            
            assert len(result) == 5
            assert result[0] == result[1] == result[2]
            assert result[3] == result[4]

    def test_batch_order_preserved(self):
        """Results should be returned in the original order."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache)
        
        def custom_embeddings(texts_list):
            return [[float(ord(c)) for c in text[-4:]] for text in texts_list]
        
        with patch.object(
            embed_model,
            "_get_text_embeddings",
            side_effect=custom_embeddings,
        ):
            texts = ["A", "B", "A", "C", "B", "A"]
            result = embed_model.get_text_embedding_batch(texts)
            
            assert len(result) == 6
            assert result[0] == result[2] == result[5]
            assert result[1] == result[4]
            assert result[3] != result[0]
            assert result[3] != result[1]


class TestCacheIsolation:
    """Tests for cache isolation between different models and embedding types."""

    def test_different_models_dont_share_cache(self):
        """Different models should not share the same cache entries."""
        shared_cache = SimpleKVStore()
        
        embed_model1 = MockEmbedding(
            embed_dim=4, 
            model_name="model-v1",
            embeddings_cache=shared_cache
        )
        embed_model2 = MockEmbedding(
            embed_dim=8, 
            model_name="model-v2",
            embeddings_cache=shared_cache
        )
        
        text = "Hello world"
        
        model1_call_count = 0
        model2_call_count = 0
        
        def model1_embedding(text):
            nonlocal model1_call_count
            model1_call_count += 1
            return [0.1, 0.2, 0.3, 0.4]
        
        def model2_embedding(text):
            nonlocal model2_call_count
            model2_call_count += 1
            return [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
        
        with patch.object(embed_model1, "_get_text_embedding", side_effect=model1_embedding):
            result1_first = embed_model1.get_text_embedding(text)
        
        with patch.object(embed_model2, "_get_text_embedding", side_effect=model2_embedding):
            result2_first = embed_model2.get_text_embedding(text)
        
        assert result1_first != result2_first
        
        with patch.object(embed_model1, "_get_text_embedding", side_effect=model1_embedding):
            result1_second = embed_model1.get_text_embedding(text)
        
        with patch.object(embed_model2, "_get_text_embedding", side_effect=model2_embedding):
            result2_second = embed_model2.get_text_embedding(text)
        
        assert model1_call_count == 1
        assert model2_call_count == 1
        
        assert result1_second == result1_first
        assert result2_second == result2_first

    def test_text_and_query_embeddings_dont_share_cache(self):
        """Text embedding and query embedding should not share cache even for same text."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(
            embed_dim=4, 
            model_name="test-model",
            embeddings_cache=embeddings_cache
        )
        
        text = "Hello world"
        
        text_call_count = 0
        query_call_count = 0
        
        def text_embedding(text):
            nonlocal text_call_count
            text_call_count += 1
            return [0.1, 0.2, 0.3, 0.4]
        
        def query_embedding(query):
            nonlocal query_call_count
            query_call_count += 1
            return [0.5, 0.6, 0.7, 0.8]
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=text_embedding):
            text_result1 = embed_model.get_text_embedding(text)
        
        with patch.object(embed_model, "_get_query_embedding", side_effect=query_embedding):
            query_result1 = embed_model.get_query_embedding(text)
        
        assert text_result1 != query_result1
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=text_embedding):
            text_result2 = embed_model.get_text_embedding(text)
        
        with patch.object(embed_model, "_get_query_embedding", side_effect=query_embedding):
            query_result2 = embed_model.get_query_embedding(text)
        
        assert text_call_count == 1
        assert query_call_count == 1
        
        assert text_result2 == text_result1
        assert query_result2 == query_result1


class TestCacheStatistics:
    """Tests for cache statistics tracking in embedding model."""

    def test_cache_stats_available(self):
        """Embedding model should have cache_stats property."""
        embed_model = MockEmbedding(embed_dim=4)
        
        assert hasattr(embed_model, "cache_stats")
        assert embed_model.cache_stats.hits == 0

    def test_cache_hit_increments_stats(self):
        """Cache hit should increment hit count."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "test text"
        
        embed_model.get_text_embedding(text)
        
        assert embed_model.cache_stats.misses == 1
        
        embed_model.get_text_embedding(text)
        
        assert embed_model.cache_stats.hits == 1
        assert embed_model.cache_stats.misses == 1
        assert embed_model.cache_stats.hit_rate == 0.5

    @pytest.mark.asyncio
    async def test_async_cache_hit_increments_stats(self):
        """Cache hit should increment hit count (async)."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "test text"
        
        await embed_model.aget_text_embedding(text)
        
        assert embed_model.cache_stats.misses == 1
        
        await embed_model.aget_text_embedding(text)
        
        assert embed_model.cache_stats.hits == 1
        assert embed_model.cache_stats.misses == 1


class TestBackwardCompatibility:
    """Tests for backward compatibility with old cache format (READ-ONLY).

    Migration Strategy:
    - Old cache format: key=text, value={uuid: embedding}
    New cache format: key=embedding_type:model_name:text_hash, value=embedding
    - The new implementation ONLY READS old format for backward compatibility
    - The new implementation ONLY WRITES new format (to avoid cache pollution)
    - This ensures:
      1. Old cached embeddings can still be used (no cache miss storm)
      2. Different models don't pollute each other's cache
      3. Different embedding types (text/query) don't pollute each other's cache
    """

    def test_old_cache_format_accepted(self):
        """Old cache format {uuid: embedding} should still be readable."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Hello"
        old_embedding = [1.0, 2.0, 3.0, 4.0]
        
        cache_key = _get_new_cache_key(text, "test")
        embeddings_cache.put(
            key=cache_key,
            val={"some-uuid": old_embedding},
            collection="embeddings",
        )
        
        call_count = 0
        def track_calls(text):
            nonlocal call_count
            call_count += 1
            return [0.0, 0.0, 0.0, 0.0]
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=track_calls):
            result = embed_model.get_text_embedding(text)
            
            assert call_count == 0
            assert result == old_embedding

    def test_old_cache_key_format_accepted(self):
        """Old cache key format (just text) should still be readable."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Hello"
        old_embedding = [1.0, 2.0, 3.0, 4.0]
        
        embeddings_cache.put(
            key=text,
            val={"some-uuid": old_embedding},
            collection="embeddings",
        )
        
        call_count = 0
        def track_calls(text):
            nonlocal call_count
            call_count += 1
            return [0.0, 0.0, 0.0, 0.0]
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=track_calls):
            result = embed_model.get_text_embedding(text)
            
            assert call_count == 0
            assert result == old_embedding

    def test_new_cache_format_stored(self):
        """New cache format (direct embedding list) should be stored."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Hello"
        
        embed_model.get_text_embedding(text)
        
        cache_key = _get_new_cache_key(text, "test")
        cached_value = embeddings_cache.get(key=cache_key, collection="embeddings")
        
        assert isinstance(cached_value, list)
        assert not isinstance(cached_value, dict)

    def test_old_format_not_written(self):
        """Old cache format should NOT be written (to avoid pollution between models/types)."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Hello"
        
        embed_model.get_text_embedding(text)
        
        cached_value_old = embeddings_cache.get(key=text, collection="embeddings")
        
        assert cached_value_old is None

    def test_migration_read_old_to_new(self):
        """Migration: read old, write new.
        
        This tests that:
        1. Old cached values are read (backward compatibility)
        2. New values are written in new format
        3. Next read hits new format
        """
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Migration test"
        old_embedding = [0.1, 0.2, 0.3, 0.4]
        
        embeddings_cache.put(
            key=text,
            val={"old-uuid": old_embedding},
            collection="embeddings",
        )
        
        call_count = 0
        def track_calls(text):
            nonlocal call_count
            call_count += 1
            return [0.9, 0.8, 0.7, 0.6]
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=track_calls):
            result1 = embed_model.get_text_embedding(text)
            
            assert call_count == 0
            assert result1 == old_embedding
        
        new_cache_key = _get_new_cache_key(text, "test")
        cached_new = embeddings_cache.get(key=new_cache_key, collection="embeddings")
        cached_old = embeddings_cache.get(key=text, collection="embeddings")
        
        assert cached_new == old_embedding
        assert cached_old is None
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=track_calls):
            result2 = embed_model.get_text_embedding(text)
            
            assert call_count == 0
            assert result2 == old_embedding


class TestCacheErrorFallback:
    """Tests for fallback behavior when cache operations fail."""

    def test_cache_get_error_fallback_sync(self):
        """If cache.get raises error, should fallback to direct computation."""
        mock_cache = MagicMock(spec=SimpleKVStore)
        mock_cache.get.side_effect = Exception("Cache read error")
        mock_cache.put.side_effect = Exception("Cache write error")
        
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=mock_cache, model_name="test")
        
        text = "Hello"
        
        call_count = 0
        def track_calls(text):
            nonlocal call_count
            call_count += 1
            return [0.5, 0.5, 0.5, 0.5]
        
        with patch.object(embed_model, "_get_text_embedding", side_effect=track_calls):
            result = embed_model.get_text_embedding(text)
            
            assert call_count == 1
            assert embed_model.cache_stats.fallbacks >= 1

    @pytest.mark.asyncio
    async def test_cache_get_error_fallback_async(self):
        """If cache.aget raises error, should fallback to direct computation (async)."""
        mock_cache = MagicMock(spec=SimpleKVStore)
        mock_cache.aget = AsyncMock(side_effect=Exception("Cache read error"))
        mock_cache.aput = AsyncMock(side_effect=Exception("Cache write error"))
        
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=mock_cache, model_name="test")
        
        text = "Hello"
        
        call_count = 0
        async def track_calls(text):
            nonlocal call_count
            call_count += 1
            return [0.5, 0.5, 0.5, 0.5]
        
        with patch.object(embed_model, "_aget_text_embedding", side_effect=track_calls):
            result = await embed_model.aget_text_embedding(text)
            
            assert call_count == 1
            assert embed_model.cache_stats.fallbacks >= 1


class TestBatchCacheIntegration:
    """Tests for batch and cache integration."""

    def test_batch_with_mixed_cache_hits_and_misses(self):
        """Batch with some cached and some new texts should work correctly."""
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        cached_text = "Cached"
        new_text1 = "New1"
        new_text2 = "New2"
        
        cache_key = _get_new_cache_key(cached_text, "test")
        embeddings_cache.put(
            key=cache_key,
            val=[1.0, 1.0, 1.0, 1.0],
            collection="embeddings",
        )
        
        def custom_embeddings(texts_list):
            result = []
            for text in texts_list:
                if text == new_text1:
                    result.append([2.0, 2.0, 2.0, 2.0])
                elif text == new_text2:
                    result.append([3.0, 3.0, 3.0, 3.0])
                else:
                    result.append([0.0, 0.0, 0.0, 0.0])
            return result
        
        with patch.object(embed_model, "_get_text_embeddings", side_effect=custom_embeddings):
            texts = [cached_text, new_text1, cached_text, new_text2, new_text1]
            result = embed_model.get_text_embedding_batch(texts)
            
            assert len(result) == 5
            assert result[0] == [1.0, 1.0, 1.0, 1.0]
            assert result[1] == [2.0, 2.0, 2.0, 2.0]
            assert result[2] == [1.0, 1.0, 1.0, 1.0]
            assert result[3] == [3.0, 3.0, 3.0, 3.0]
            assert result[4] == [2.0, 2.0, 2.0, 2.0]
            
            assert embed_model.cache_stats.hits == 2
            assert embed_model.cache_stats.misses == 2

    def test_query_embedding_uses_model_name(self):
        """Query embedding should also use model name in cache key."""
        embeddings_cache = SimpleKVStore()
        
        embed_model1 = MockEmbedding(
            embed_dim=4, 
            model_name="model-v1",
            embeddings_cache=embeddings_cache
        )
        embed_model2 = MockEmbedding(
            embed_dim=4, 
            model_name="model-v2",
            embeddings_cache=embeddings_cache
        )
        
        query = "test query"
        
        model1_call_count = 0
        model2_call_count = 0
        
        def model1_embedding(query):
            nonlocal model1_call_count
            model1_call_count += 1
            return [0.1, 0.1, 0.1, 0.1]
        
        def model2_embedding(query):
            nonlocal model2_call_count
            model2_call_count += 1
            return [0.2, 0.2, 0.2, 0.2]
        
        with patch.object(embed_model1, "_get_query_embedding", side_effect=model1_embedding):
            embed_model1.get_query_embedding(query)
        
        with patch.object(embed_model2, "_get_query_embedding", side_effect=model2_embedding):
            embed_model2.get_query_embedding(query)
        
        with patch.object(embed_model1, "_get_query_embedding", side_effect=model1_embedding):
            embed_model1.get_query_embedding(query)
        
        with patch.object(embed_model2, "_get_query_embedding", side_effect=model2_embedding):
            embed_model2.get_query_embedding(query)
        
        assert model1_call_count == 1
        assert model2_call_count == 1


class TestNodeEmbeddingChain:
    """Tests for Node -> embed_nodes -> VectorStoreIndex embedding chain.
    
    This test suite verifies that:
    1. embed_nodes() checks node.embedding before computing
    2. Duplicate Node content is deduplicated in batch
    3. The full chain works correctly with cache
    """

    def test_embed_nodes_skips_precomputed_embeddings(self):
        """embed_nodes should skip nodes that already have embeddings."""
        from llama_index.core.schema import TextNode, MetadataMode
        from llama_index.core.indices.utils import embed_nodes
        
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        node1 = TextNode(text="Hello world", node_id="id1")
        node2 = TextNode(text="Another text", node_id="id2")
        
        node2.embedding = [0.5, 0.5, 0.5, 0.5]
        
        call_count = 0
        def track_calls(texts_list):
            nonlocal call_count
            call_count += 1
            return [[float(i) for i in range(4)] for _ in texts_list]
        
        with patch.object(embed_model, "_get_text_embeddings", side_effect=track_calls):
            result = embed_nodes([node1, node2], embed_model)
            
            assert call_count == 1
            assert len(result) == 2
            assert "id1" in result
            assert "id2" in result
            assert result["id2"] == [0.5, 0.5, 0.5, 0.5]

    def test_embed_nodes_deduplicates_same_content(self):
        """embed_nodes should benefit from batch deduplication for same content."""
        from llama_index.core.schema import TextNode, MetadataMode
        from llama_index.core.indices.utils import embed_nodes
        
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        node1 = TextNode(text="Same content", node_id="id1")
        node2 = TextNode(text="Same content", node_id="id2")
        node3 = TextNode(text="Same content", node_id="id3")
        node4 = TextNode(text="Different content", node_id="id4")
        
        call_count = 0
        actual_texts_sent = None
        def track_calls(texts_list):
            nonlocal call_count, actual_texts_sent
            call_count += 1
            actual_texts_sent = texts_list
            return [[float(i) for i in range(4)] for _ in texts_list]
        
        with patch.object(embed_model, "_get_text_embeddings", side_effect=track_calls):
            result = embed_nodes([node1, node2, node3, node4], embed_model)
            
            assert call_count == 1
            assert len(actual_texts_sent) == 2
            assert set(actual_texts_sent) == {"Same content", "Different content"}
            
            assert len(result) == 4
            assert result["id1"] == result["id2"] == result["id3"]
            assert result["id4"] != result["id1"]

    def test_full_chain_uses_cache_effectively(self):
        """Full Node -> embed_nodes -> VectorStoreIndex chain should use cache effectively."""
        from llama_index.core.schema import TextNode, MetadataMode
        from llama_index.core.indices.utils import embed_nodes
        
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        text = "Cached text"
        
        cache_key = _get_new_cache_key(text, "test")
        embeddings_cache.put(
            key=cache_key,
            val=[1.0, 2.0, 3.0, 4.0],
            collection="embeddings",
        )
        
        node1 = TextNode(text=text, node_id="id1")
        
        call_count = 0
        def track_calls(texts_list):
            nonlocal call_count
            call_count += 1
            return [[0.0, 0.0, 0.0, 0.0] for _ in texts_list]
        
        with patch.object(embed_model, "_get_text_embeddings", side_effect=track_calls):
            result = embed_nodes([node1], embed_model)
            
            assert call_count == 0
            assert result["id1"] == [1.0, 2.0, 3.0, 4.0]

    def test_multiple_calls_same_node_idempotent(self):
        """Multiple calls with same nodes should be idempotent (cache hits)."""
        from llama_index.core.schema import TextNode, MetadataMode
        from llama_index.core.indices.utils import embed_nodes
        
        embeddings_cache = SimpleKVStore()
        embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
        
        node1 = TextNode(text="Text A", node_id="id1")
        node2 = TextNode(text="Text B", node_id="id2")
        
        call_count = 0
        def track_calls(texts_list):
            nonlocal call_count
            call_count += 1
            return [[float(i) for i in range(4)] for _ in texts_list]
        
        with patch.object(embed_model, "_get_text_embeddings", side_effect=track_calls):
            result1 = embed_nodes([node1, node2], embed_model)
            
            assert call_count == 1
            
            result2 = embed_nodes([node1, node2], embed_model)
            
            assert call_count == 1
            assert result1 == result2
