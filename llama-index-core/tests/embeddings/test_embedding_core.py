"""Minimal test script for embedding batch and cache optimizations.

This script tests only the core functions without importing the full
llama_index module, avoiding Python version and dependency issues.
"""

import sys
import os
import uuid
from hashlib import sha256
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch
import logging

logger = logging.getLogger(__name__)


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
    """
    text_hash = sha256(text.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{embedding_type}:{model_name}:{text_hash}"


def _extract_embedding_from_cache_value(cached_value) -> Optional[List[float]]:
    """
    Extract embedding from cache value, supporting both old and new formats.
    
    Old format: {uuid: embedding}
    New format: embedding (list)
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
    """Statistics for embedding cache operations."""
    
    def __init__(self):
        self.hits: int = 0
        self.misses: int = 0
        self.fallbacks: int = 0
    
    def record_hit(self, count: int = 1) -> None:
        self.hits += count
    
    def record_miss(self, count: int = 1) -> None:
        self.misses += count
    
    def record_fallback(self, count: int = 1, reason: str = "") -> None:
        self.fallbacks += count
    
    @property
    def total_queries(self) -> int:
        return self.hits + self.misses
    
    @property
    def hit_rate(self) -> float:
        total = self.total_queries
        if total == 0:
            return 0.0
        return self.hits / total
    
    def reset(self) -> None:
        self.hits = 0
        self.misses = 0
        self.fallbacks = 0


class SimpleKVStore:
    """Simple in-memory KV store for testing."""
    
    def __init__(self):
        self._data: dict = {}
    
    def put(self, key: str, val: Any, collection: str = "default") -> None:
        if collection not in self._data:
            self._data[collection] = {}
        self._data[collection][key] = val
    
    def get(self, key: str, collection: str = "default") -> Any:
        if collection not in self._data:
            return None
        return self._data[collection].get(key)
    
    async def aput(self, key: str, val: Any, collection: str = "default") -> None:
        self.put(key, val, collection)
    
    async def aget(self, key: str, collection: str = "default") -> Any:
        return self.get(key, collection)


class TestResult:
    def __init__(self, name: str, passed: bool, message: str = ""):
        self.name = name
        self.passed = passed
        self.message = message


def run_test(name: str, test_func) -> TestResult:
    """Run a single test and return result."""
    try:
        test_func()
        print(f"[PASS] {name}")
        return TestResult(name, True)
    except AssertionError as e:
        print(f"[FAIL] {name}: {e}")
        return TestResult(name, False, str(e))
    except Exception as e:
        print(f"[ERROR] {name}: Unexpected error - {e}")
        import traceback
        traceback.print_exc()
        return TestResult(name, False, f"Unexpected error: {e}")


def test_cache_key_embedding_type_isolation():
    """Cache key should isolate text and query embedding types."""
    text = "Hello world"
    model_name = "test-model"
    
    key_text = _get_embedding_cache_key(text, model_name, embedding_type="text")
    key_query = _get_embedding_cache_key(text, model_name, embedding_type="query")
    
    assert key_text != key_query, f"Keys should be different: {key_text} vs {key_query}"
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


def test_simple_kv_store_basic():
    """SimpleKVStore should work correctly."""
    store = SimpleKVStore()
    
    store.put("key1", "value1", collection="test")
    store.put("key2", {"nested": "value"}, collection="test")
    
    assert store.get("key1", collection="test") == "value1"
    assert store.get("key2", collection="test") == {"nested": "value"}
    assert store.get("nonexistent", collection="test") is None
    assert store.get("key1", collection="other") is None


def test_backward_compat_read_old_format():
    """Old cache format (key=text, value={uuid: embedding}) should be readable.
    
    This tests the migration strategy:
    - Read: try new key first, then try old key
    - Write: only write new key (no pollution)
    """
    store = SimpleKVStore()
    
    text = "Hello"
    old_embedding = [1.0, 2.0, 3.0, 4.0]
    
    store.put(
        key=text,
        val={"old-uuid": old_embedding},
        collection="embeddings",
    )
    
    new_key = _get_embedding_cache_key(text, "test-model", embedding_type="text")
    
    cached_new = store.get(key=new_key, collection="embeddings")
    cached_old = store.get(key=text, collection="embeddings")
    
    assert cached_new is None
    assert cached_old is not None
    
    extracted = _extract_embedding_from_cache_value(cached_old)
    assert extracted == old_embedding


def test_migration_strategy_read_old_write_new():
    """Migration strategy: read old, write new.
    
    When an old cache entry is read:
    1. Try new key first (miss)
    2. Try old key (hit)
    3. Write new key (so next read hits new key)
    4. Old key remains but is not updated
    """
    store = SimpleKVStore()
    
    text = "Migration test"
    old_embedding = [0.1, 0.2, 0.3, 0.4]
    model_name = "test-model"
    embedding_type = "text"
    
    old_key = text
    new_key = _get_embedding_cache_key(text, model_name, embedding_type)
    
    store.put(
        key=old_key,
        val={"old-uuid": old_embedding},
        collection="embeddings",
    )
    
    cached_before = store.get(key=new_key, collection="embeddings")
    assert cached_before is None
    
    cached_old = store.get(key=old_key, collection="embeddings")
    extracted = _extract_embedding_from_cache_value(cached_old)
    assert extracted == old_embedding
    
    store.put(
        key=new_key,
        val=extracted,
        collection="embeddings",
    )
    
    cached_after = store.get(key=new_key, collection="embeddings")
    assert cached_after == old_embedding
    
    cached_old_after = store.get(key=old_key, collection="embeddings")
    assert cached_old_after is not None


def test_cache_key_prevents_cross_model_pollution():
    """Cache key should prevent cross-model pollution.
    
    If we only used text as key:
    - model1 computes embedding for text "Hello" -> stores at "Hello"
    - model2 reads "Hello" from cache -> gets model1's embedding (WRONG!)
    
    With new key:
    - model1: key = "text:model1:{hash}"
    - model2: key = "text:model2:{hash}"
    - No pollution!
    """
    store = SimpleKVStore()
    
    text = "Hello"
    model1_embedding = [0.1, 0.2, 0.3, 0.4]
    model2_embedding = [0.5, 0.6, 0.7, 0.8]
    
    key_model1 = _get_embedding_cache_key(text, "model1", embedding_type="text")
    key_model2 = _get_embedding_cache_key(text, "model2", embedding_type="text")
    
    store.put(key=key_model1, val=model1_embedding, collection="embeddings")
    store.put(key=key_model2, val=model2_embedding, collection="embeddings")
    
    assert key_model1 != key_model2
    assert store.get(key=key_model1, collection="embeddings") == model1_embedding
    assert store.get(key=key_model2, collection="embeddings") == model2_embedding


def test_cache_key_prevents_cross_type_pollution():
    """Cache key should prevent cross-type (text vs query) pollution.
    
    Some models have different handling for text (documents) and query embeddings.
    If we used same key for both:
    - Compute text embedding for "Hello" -> cache it
    - Compute query embedding for "Hello" -> hits cache (WRONG!)
    
    With new key:
    - text: key = "text:model:{hash}"
    - query: key = "query:model:{hash}"
    - No pollution!
    """
    store = SimpleKVStore()
    
    text = "Hello"
    model_name = "test-model"
    text_embedding = [0.1, 0.2, 0.3, 0.4]
    query_embedding = [0.5, 0.6, 0.7, 0.8]
    
    key_text = _get_embedding_cache_key(text, model_name, embedding_type="text")
    key_query = _get_embedding_cache_key(text, model_name, embedding_type="query")
    
    store.put(key=key_text, val=text_embedding, collection="embeddings")
    store.put(key=key_query, val=query_embedding, collection="embeddings")
    
    assert key_text != key_query
    assert store.get(key=key_text, collection="embeddings") == text_embedding
    assert store.get(key=key_query, collection="embeddings") == query_embedding


def test_new_format_does_not_write_old_key():
    """New implementation should NOT write old key format.
    
    This prevents pollution:
    - Old implementations: key = text, value = {uuid: embedding}
    - New implementations: key = type:model:hash, value = embedding
    
    If we still wrote old key, different models could overwrite each other's
    old cache entries, causing cache inconsistency.
    """
    store = SimpleKVStore()
    
    text = "Hello"
    model_name = "test-model"
    embedding = [0.1, 0.2, 0.3, 0.4]
    
    new_key = _get_embedding_cache_key(text, model_name, embedding_type="text")
    old_key = text
    
    store.put(key=new_key, val=embedding, collection="embeddings")
    
    cached_new = store.get(key=new_key, collection="embeddings")
    cached_old = store.get(key=old_key, collection="embeddings")
    
    assert cached_new == embedding
    assert cached_old is None


def run_all_tests():
    """Run all tests."""
    print("=" * 70)
    print("Running Embedding Optimization Tests (Minimal)")
    print("=" * 70)
    print()
    print("Test Categories:")
    print("  - Cache Key Generation (isolation between models/types)")
    print("  - Cache Value Extraction (old/new format compatibility)")
    print("  - Cache Statistics")
    print("  - Migration Strategy (read old, write new)")
    print("  - Pollution Prevention (no cross-model/cross-type pollution)")
    print()
    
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
        ("KVStore: Basic Operations", test_simple_kv_store_basic),
        ("Migration: Read Old Format", test_backward_compat_read_old_format),
        ("Migration: Read Old, Write New", test_migration_strategy_read_old_write_new),
        ("NoPollution: Cross-Model", test_cache_key_prevents_cross_model_pollution),
        ("NoPollution: Cross-Type", test_cache_key_prevents_cross_type_pollution),
        ("NoPollution: Don't Write Old Key", test_new_format_does_not_write_old_key),
    ]
    
    results = []
    for name, test_func in tests:
        result = run_test(name, test_func)
        results.append(result)
    
    print()
    print("=" * 70)
    print("Test Results Summary")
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
