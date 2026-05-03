"""Node deduplication postprocessor tests."""

from typing import Dict

import pytest
from llama_index.core.postprocessor.dedup import (
    DedupStrategy,
    MetadataStrategy,
    NodeDedupPostProcessor,
    ScoreStrategy,
)
from llama_index.core.schema import (
    NodeRelationship,
    NodeWithScore,
    QueryBundle,
    RelatedNodeInfo,
    TextNode,
)


class TestNodeDedupPostProcessor:
    """Tests for NodeDedupPostProcessor."""

    def test_empty_nodes(self) -> None:
        """Test deduplication with empty node list."""
        postprocessor = NodeDedupPostProcessor()
        result = postprocessor.postprocess_nodes([])
        assert len(result) == 0

    def test_single_node(self) -> None:
        """Test deduplication with single node."""
        node = TextNode(text="Hello world.", id_="1", metadata={"key": "value"})
        node_with_score = NodeWithScore(node=node, score=0.9)

        postprocessor = NodeDedupPostProcessor()
        result = postprocessor.postprocess_nodes([node_with_score])

        assert len(result) == 1
        assert result[0].node_id == "1"
        assert result[0].score == 0.9
        assert result[0].metadata == {"key": "value"}

    def test_duplicate_by_node_id(self) -> None:
        """Test deduplication by node_id."""
        node1_v1 = TextNode(text="Hello world.", id_="1", metadata={"source": "retriever1"})
        node1_v2 = TextNode(text="Hello world.", id_="1", metadata={"source": "retriever2"})
        
        nodes_with_scores = [
            NodeWithScore(node=node1_v1, score=0.8),
            NodeWithScore(node=node1_v2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.NODE_ID,
            metadata_strategy=MetadataStrategy.KEEP_HIGHEST_SCORE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 1
        assert result[0].node_id == "1"
        assert result[0].score == 0.9

    def test_duplicate_by_content_hash(self) -> None:
        """Test deduplication by content hash (different node_id but same content)."""
        node1 = TextNode(text="Hello world.", id_="1", metadata={"source": "retriever1"})
        node2 = TextNode(text="Hello world.", id_="2", metadata={"source": "retriever2"})
        
        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.8),
            NodeWithScore(node=node2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            metadata_strategy=MetadataStrategy.KEEP_HIGHEST_SCORE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 1
        assert result[0].score == 0.9

    def test_duplicate_both_strategy(self) -> None:
        """Test deduplication with BOTH strategy (node_id or hash match)."""
        node1 = TextNode(text="Hello world.", id_="1", metadata={"source": "retriever1"})
        node2 = TextNode(text="Hello world.", id_="2", metadata={"source": "retriever2"})
        node3 = TextNode(text="Different content.", id_="3", metadata={"source": "retriever1"})
        
        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.8),
            NodeWithScore(node=node2, score=0.9),
            NodeWithScore(node=node3, score=0.7),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.BOTH,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 2

    def test_keep_highest_score(self) -> None:
        """Test that highest score is kept when deduplicating."""
        node1 = TextNode(text="Hello world.", id_="1", metadata={"source": "first"})
        node2 = TextNode(text="Hello world.", id_="2", metadata={"source": "second"})
        
        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.6),
            NodeWithScore(node=node2, score=0.9),
            NodeWithScore(node=TextNode(text="Hello world.", id_="3"), score=0.7),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.KEEP_HIGHEST,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 1
        assert result[0].score == 0.9

    def test_score_strategy_lowest(self) -> None:
        """Test KEEP_LOWEST score strategy."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.9),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.6),
            NodeWithScore(node=TextNode(text="Content", id_="3"), score=0.7),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.KEEP_LOWEST,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].score == 0.6

    def test_score_strategy_average(self) -> None:
        """Test AVERAGE score strategy."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.8),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.6),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.AVERAGE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].score == pytest.approx(0.7)

    def test_score_strategy_sum(self) -> None:
        """Test SUM score strategy."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.8),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.6),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.SUM,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].score == pytest.approx(1.4)

    def test_metadata_merge(self) -> None:
        """Test metadata merging strategy."""
        node1 = TextNode(
            text="Content", 
            id_="1", 
            metadata={"source": "retriever1", "key1": "value1"}
        )
        node2 = TextNode(
            text="Content", 
            id_="2", 
            metadata={"source": "retriever2", "key2": "value2"}
        )

        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.8),
            NodeWithScore(node=node2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            metadata_strategy=MetadataStrategy.MERGE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].metadata["key1"] == "value1"
        assert result[0].metadata["key2"] == "value2"
        assert result[0].metadata["source"] == "retriever2"

    def test_metadata_keep_highest(self) -> None:
        """Test KEEP_HIGHEST_SCORE metadata strategy."""
        node1 = TextNode(
            text="Content", 
            id_="1", 
            metadata={"source": "low_score", "key": "low_value"}
        )
        node2 = TextNode(
            text="Content", 
            id_="2", 
            metadata={"source": "high_score", "key": "high_value"}
        )

        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.6),
            NodeWithScore(node=node2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            metadata_strategy=MetadataStrategy.KEEP_HIGHEST_SCORE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].metadata["source"] == "high_score"
        assert result[0].metadata["key"] == "high_value"

    def test_deep_merge_metadata(self) -> None:
        """Test DEEP_MERGE metadata strategy for nested dicts."""
        node1 = TextNode(
            text="Content",
            id_="1",
            metadata={"nested": {"a": 1, "b": 2}, "flat": "value1"},
        )
        node2 = TextNode(
            text="Content",
            id_="2",
            metadata={"nested": {"b": 20, "c": 3}, "flat": "value2"},
        )

        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.8),
            NodeWithScore(node=node2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            metadata_strategy=MetadataStrategy.DEEP_MERGE,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].metadata["nested"]["a"] == 1
        assert result[0].metadata["nested"]["b"] == 20
        assert result[0].metadata["nested"]["c"] == 3
        assert result[0].metadata["flat"] == "value2"

    def test_original_scores_tracking(self) -> None:
        """Test that original scores are tracked in metadata."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.8),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.6),
            NodeWithScore(node=TextNode(text="Content", id_="3"), score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            keep_original_scores=True,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert "_dedup_original_scores" in result[0].metadata
        assert "_dedup_count" in result[0].metadata
        assert "_dedup_node_ids" in result[0].metadata
        
        assert result[0].metadata["_dedup_count"] == 3
        assert set(result[0].metadata["_dedup_node_ids"]) == {"1", "2", "3"}
        assert set(result[0].metadata["_dedup_original_scores"]) == {0.8, 0.6, 0.9}

    def test_original_scores_tracking_disabled(self) -> None:
        """Test that original scores tracking can be disabled."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.8),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.6),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            keep_original_scores=False,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert "_dedup_original_scores" not in result[0].metadata
        assert "_dedup_count" not in result[0].metadata
        assert "_dedup_node_ids" not in result[0].metadata

    def test_preserve_source_relationship(self) -> None:
        """Test that source node relationships are preserved after deduplication."""
        source_info = RelatedNodeInfo(node_id="doc_1", metadata={"filename": "test.txt"})
        
        node1 = TextNode(
            text="Content",
            id_="1",
            metadata={"retriever": "bm25"},
            relationships={NodeRelationship.SOURCE: source_info},
        )
        node2 = TextNode(
            text="Content",
            id_="2",
            metadata={"retriever": "vector"},
            relationships={NodeRelationship.SOURCE: source_info},
        )

        nodes_with_scores = [
            NodeWithScore(node=node1, score=0.8),
            NodeWithScore(node=node2, score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert result[0].node.source_node is not None
        assert result[0].node.source_node.node_id == "doc_1"
        assert result[0].node.source_node.metadata == {"filename": "test.txt"}

    def test_multiple_distinct_nodes(self) -> None:
        """Test that distinct nodes are not deduplicated."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content 1", id_="1"), score=0.9),
            NodeWithScore(node=TextNode(text="Content 2", id_="2"), score=0.8),
            NodeWithScore(node=TextNode(text="Content 3", id_="3"), score=0.7),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.BOTH,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 3
        assert result[0].score == 0.9
        assert result[1].score == 0.8
        assert result[2].score == 0.7

    def test_mixed_duplicates_and_distinct(self) -> None:
        """Test a mix of duplicates and distinct nodes."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content A", id_="a1"), score=0.9),
            NodeWithScore(node=TextNode(text="Content A", id_="a2"), score=0.8),
            NodeWithScore(node=TextNode(text="Content B", id_="b1"), score=0.7),
            NodeWithScore(node=TextNode(text="Content B", id_="b2"), score=0.85),
            NodeWithScore(node=TextNode(text="Content C", id_="c1"), score=0.6),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.KEEP_HIGHEST,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 3
        assert result[0].score == 0.9
        assert result[1].score == 0.85
        assert result[2].score == 0.6

    def test_nodes_without_scores(self) -> None:
        """Test nodes without scores (score is None)."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=None),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
            score_strategy=ScoreStrategy.KEEP_HIGHEST,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 1
        assert result[0].score == 0.9

    def test_all_nodes_without_scores(self) -> None:
        """Test when all nodes have None scores."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=None),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=None),
        ]

        postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.CONTENT_HASH,
        )
        result = postprocessor.postprocess_nodes(nodes_with_scores)

        assert len(result) == 1
        assert result[0].score is None

    def test_with_query_bundle(self) -> None:
        """Test with query_bundle parameter (should work the same)."""
        nodes_with_scores = [
            NodeWithScore(node=TextNode(text="Content", id_="1"), score=0.8),
            NodeWithScore(node=TextNode(text="Content", id_="2"), score=0.9),
        ]

        postprocessor = NodeDedupPostProcessor()
        query_bundle = QueryBundle(query_str="test query")
        
        result = postprocessor.postprocess_nodes(
            nodes_with_scores, query_bundle=query_bundle
        )

        assert len(result) == 1

    def test_class_name(self) -> None:
        """Test class_name method."""
        postprocessor = NodeDedupPostProcessor()
        assert postprocessor.class_name() == "NodeDedupPostProcessor"

    def test_default_strategies(self) -> None:
        """Test default strategy values."""
        postprocessor = NodeDedupPostProcessor()
        assert postprocessor.dedup_strategy == DedupStrategy.BOTH
        assert postprocessor.score_strategy == ScoreStrategy.KEEP_HIGHEST
        assert postprocessor.metadata_strategy == MetadataStrategy.MERGE
        assert postprocessor.keep_original_scores is True
