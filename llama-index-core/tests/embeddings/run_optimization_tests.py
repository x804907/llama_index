"""Standalone test script for embedding batch and cache optimizations.

This script runs tests without the full pytest framework to avoid
dependency issues.
"""

import sys
import os
from hashlib import sha256
from unittest.mock import MagicMock, patch, AsyncMock
import asyncio

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', 'llama-index-instrumentation', 'src')))

from llama_index.core.base.embeddings.base import (
    _get_embedding_cache_key,
    _extract_embedding_from_cache_value,
    EmbeddingCacheStats,
    BaseEmbedding,
)
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.core import MockEmbedding


def _get_new_cache_key(text: str, model_name: str, embedding_type: str = "text") -> str:
    """New cache key format helper."""
    text_hash = sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{embedding_type}:{model_name}:{text_hash}"


class TestResult:
    def __init__(self, name: str, passed: bool, message: str = ""):
        self.name = name
        self.passed = passed
        self.message = message


def run_test(name: str, test_func) -> TestResult:
    """Run a single test and return result."""
    try:
        test_func()
        print(f"✓ {name}")
        return TestResult(name, True)
    except AssertionError as e:
        print(f"✗ {name}: {e}")
        return TestResult(name, False, str(e))
    except Exception as e:
        print(f"✗ {name}: Unexpected error - {e}")
        return TestResult(name, False, f"Unexpected error: {e}")


def test_cache_key_embedding_type_isolation():
    """Cache key should isolate text and query embedding types."""
    text = "Hello world"
    model_name = "test-model"
    
    key_text = _get_embedding_cache_key(text, model_name, embedding_type="text")
    key_query = _get_embedding_cache_key(text, model_name, embedding_type="query")
    
    assert key_text != key_query
    assert "text:" in key_text
    assert "query:" in key_query


def test_cache_key_model_isolation():
    """Cache key should isolate different models."""
    text = "Hello world"
    
    key_model1 = _get_embedding_cache_key(text, "model-v1")
    key_model2 = _get_embedding_cache_key(text, "model-v2")
    
    assert key_model1 != key_model2


def test_cache_key_same_text_same_key():
    """Same text with same model and type should produce same key."""
    text = "Hello world"
    model_name = "test-model"
    
    key1 = _get_embedding_cache_key(text, model_name, embedding_type="text")
    key2 = _get_embedding_cache_key(text, model_name, embedding_type="text")
    
    assert key1 == key2


def test_extract_embedding_from_old_format():
    """Old cache format {uuid: embedding} should be extractable."""
    old_embedding = [1.0, 2.0, 3.0, 4.0]
    old_format = {"some-uuid": old_embedding}
    
    extracted = _extract_embedding_from_cache_value(old_format)
    
    assert extracted == old_embedding


def test_extract_embedding_from_new_format():
    """New cache format (direct list) should be extractable."""
    new_embedding = [1.0, 2.0, 3.0, 4.0]
    
    extracted = _extract_embedding_from_cache_value(new_embedding)
    
    assert extracted == new_embedding


def test_extract_embedding_from_none():
    """None should return None."""
    extracted = _extract_embedding_from_cache_value(None)
    
    assert extracted is None


def test_cache_stats_initial_state():
    """Cache stats initial state should be zero."""
    stats = EmbeddingCacheStats()
    
    assert stats.hits == 0
    assert stats.misses == 0
    assert stats.fallbacks == 0
    assert stats.total_queries == 0
    assert stats.hit_rate == 0.0


def test_cache_stats_record_hit():
    """Recording hits should increment hit count."""
    stats = EmbeddingCacheStats()
    
    stats.record_hit()
    assert stats.hits == 1
    assert stats.total_queries == 1
    
    stats.record_hit(5)
    assert stats.hits == 6
    assert stats.total_queries == 6


def test_cache_stats_hit_rate():
    """Hit rate should be calculated correctly."""
    stats = EmbeddingCacheStats()
    
    stats.record_hit(3)
    stats.record_miss(1)
    
    assert stats.hit_rate == 0.75
    assert stats.total_queries == 4


def test_batch_deduplication_sync():
    """Duplicate texts in same batch should only call embedding model once."""
    embeddings_cache = SimpleKVStore()
    embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache)
    
    texts = ["Hello", "Hello", "Hello", "World", "World"]
    
    call_count = 0
    actual_texts_sent = None
    
    def track_calls(texts_list):
        nonlocal call_count, actual_texts_sent
        call_count += 1
        actual_texts_sent = texts_list
        return [[float(i) for i in range(4)] for _ in texts_list]
    
    with patch.object(embed_model, "_get_text_embeddings", side_effect=track_calls):
        result = embed_model.get_text_embedding_batch(texts)
        
        assert call_count == 1
        assert len(actual_texts_sent) == 2
        assert set(actual_texts_sent) == {"Hello", "World"}
        
        assert len(result) == 5
        assert result[0] == result[1] == result[2]
        assert result[3] == result[4]


def test_text_and_query_embeddings_dont_share_cache():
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


def test_different_models_dont_share_cache():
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


def test_old_cache_format_readable():
    """Old cache format (key=text, value={uuid: embedding}) should be readable."""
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


def test_old_format_not_written():
    """Old cache format should NOT be written (to avoid pollution between models/types)."""
    embeddings_cache = SimpleKVStore()
    embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
    
    text = "Hello"
    
    embed_model.get_text_embedding(text)
    
    cached_value_old = embeddings_cache.get(key=text, collection="embeddings")
    
    assert cached_value_old is None


def test_new_format_written():
    """New cache format should be written."""
    embeddings_cache = SimpleKVStore()
    embed_model = MockEmbedding(embed_dim=4, embeddings_cache=embeddings_cache, model_name="test")
    
    text = "Hello"
    
    embed_model.get_text_embedding(text)
    
    cache_key = _get_new_cache_key(text, "test")
    cached_value = embeddings_cache.get(key=cache_key, collection="embeddings")
    
    assert isinstance(cached_value, list)
    assert not isinstance(cached_value, dict)


def test_migration_read_old_to_new():
    """Migration: read old, write new."""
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


def test_cache_error_fallback_sync():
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


def test_batch_with_mixed_cache_hits_and_misses():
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


def test_embed_nodes_skips_precomputed_embeddings():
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


def test_embed_nodes_deduplicates_same_content():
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


def test_full_chain_uses_cache_effectively():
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


def test_multiple_calls_same_node_idempotent():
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


def run_all_tests():
    """Run all tests."""
    print("=" * 70)
    print("Running Embedding Optimization Tests")
    print("=" * 70)
    
    tests = [
        ("CacheKey: Embedding Type Isolation", test_cache_key_embedding_type_isolation),
        ("CacheKey: Model Isolation", test_cache_key_model_isolation),
        ("CacheKey: Same Text Same Key", test_cache_key_same_text_same_key),
        ("CacheValue: Extract from Old Format", test_extract_embedding_from_old_format),
        ("CacheValue: Extract from New Format", test_extract_embedding_from_new_format),
        ("CacheValue: Extract from None", test_extract_embedding_from_none),
        ("CacheStats: Initial State", test_cache_stats_initial_state),
        ("CacheStats: Record Hit", test_cache_stats_record_hit),
        ("CacheStats: Hit Rate", test_cache_stats_hit_rate),
        ("Batch: Deduplication Sync", test_batch_deduplication_sync),
        ("CacheIsolation: Text vs Query", test_text_and_query_embeddings_dont_share_cache),
        ("CacheIsolation: Different Models", test_different_models_dont_share_cache),
        ("BackwardCompat: Old Format Readable", test_old_cache_format_readable),
        ("BackwardCompat: Old Format Not Written", test_old_format_not_written),
        ("BackwardCompat: New Format Written", test_new_format_written),
        ("BackwardCompat: Migration Read Old Write New", test_migration_read_old_to_new),
        ("ErrorFallback: Sync Cache Error", test_cache_error_fallback_sync),
        ("BatchCache: Mixed Hits and Misses", test_batch_with_mixed_cache_hits_and_misses),
        ("NodeChain: Skip Precomputed", test_embed_nodes_skips_precomputed_embeddings),
        ("NodeChain: Deduplicate Same Content", test_embed_nodes_deduplicates_same_content),
        ("NodeChain: Full Chain Uses Cache", test_full_chain_uses_cache_effectively),
        ("NodeChain: Multiple Calls Idempotent", test_multiple_calls_same_node_idempotent),
    ]
    
    results = []
    for name, test_func in tests:
        result = run_test(name, test_func)
        results.append(result)
    
    print()
    print("=" * 70)
    print("Test Results")
    print("=" * 70)
    
    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    
    print(f"\nTotal: {len(results)} tests")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    
    if failed > 0:
        print("\nFailed tests:")
        for r in results:
            if not r.passed:
                print(f"  - {r.name}: {r.message}")
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
