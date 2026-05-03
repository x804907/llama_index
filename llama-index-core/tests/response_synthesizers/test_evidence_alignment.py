"""Tests for evidence alignment functionality.

Test coverage:
1. Distinguish between "has citation marker" and "has actual evidence support"
2. Forged/invalid citations are not considered as evidence
3. Old behavior preserved when switch is off
4. Structured responses and regular responses both degrade correctly
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import pytest

from llama_index.core.response_synthesizers.evidence_alignment import (
    EvidenceAligner,
    EvidenceAlignmentResult,
    SentenceEvidence,
    _compute_semantic_overlap,
    _extract_citation_indices,
    _node_with_score_to_dict,
    _remove_citation_markers,
    _split_into_sentences,
)


class MockNode:
    """Mock node for testing."""

    def __init__(self, text: str, node_id: str, metadata: Optional[Dict[str, Any]] = None):
        self.text = text
        self.node_id = node_id
        self.metadata = metadata or {}

    def get_content(self, **kwargs: Any) -> str:
        return self.text


class MockNodeWithScore:
    """Mock NodeWithScore for testing."""

    def __init__(self, node: MockNode, score: float):
        self.node = node
        self.score = score


class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_split_into_sentences_basic(self):
        """Test basic sentence splitting."""
        text = "Hello world. This is a test. How are you?"
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "Hello world."
        assert sentences[1] == "This is a test."
        assert sentences[2] == "How are you?"

    def test_extract_citation_indices(self):
        """Test extracting citation indices."""
        assert _extract_citation_indices("The sky is blue [1].") == [1]
        assert _extract_citation_indices("Test [1] and [2].") == [1, 2]
        assert _extract_citation_indices("No citations here.") == []

    def test_remove_citation_markers(self):
        """Test removing citation markers."""
        assert _remove_citation_markers("The sky is blue [1].") == "The sky is blue."
        assert _remove_citation_markers("Test [1] and [2].") == "Test and."
        assert _remove_citation_markers("No citations.") == "No citations."

    def test_compute_semantic_overlap(self):
        """Test semantic overlap computation."""
        sentence = "The quick brown fox jumps over the lazy dog."
        source_match = "The quick brown fox is fast."
        source_no_match = "The sky is blue and red."

        overlap_match = _compute_semantic_overlap(sentence, source_match)
        overlap_no_match = _compute_semantic_overlap(sentence, source_no_match)

        assert overlap_match > 0.5
        assert overlap_no_match < 0.3

    def test_node_with_score_to_dict(self):
        """Test converting NodeWithScore to dict with complete info."""
        mock_node = MockNode(
            text="The sky is blue.",
            node_id="test_node_123",
            metadata={"source": "document.txt", "page": 1},
        )
        mock_node_with_score = MockNodeWithScore(mock_node, score=0.95)

        result = _node_with_score_to_dict(mock_node_with_score, source_index=3)

        assert result["source_index"] == 3
        assert result["node_id"] == "test_node_123"
        assert result["score"] == 0.95
        assert result["metadata"] == {"source": "document.txt", "page": 1}
        assert result["text"] == "The sky is blue."


class TestEvidenceAlignerCoreLogic:
    """Tests for EvidenceAligner core logic.

    Key test scenarios:
    1. Distinguish between citation markers and actual evidence support
    2. Forged citations (non-existent indices) are detected
    3. Valid citations with matching content are considered supported
    4. Valid citations with non-matching content are NOT considered supported
    """

    @pytest.fixture
    def source_nodes(self):
        """Create test source nodes."""
        nodes = []
        node1 = MockNode(
            text="The sky is blue during the day. At night it is dark.",
            node_id="node_sky",
            metadata={"category": "nature"},
        )
        node2 = MockNode(
            text="The grass is green in spring. Flowers bloom in summer.",
            node_id="node_grass",
            metadata={"category": "nature"},
        )
        nodes.append(MockNodeWithScore(node1, score=0.9))
        nodes.append(MockNodeWithScore(node2, score=0.85))
        return nodes

    @pytest.fixture
    def aligner_enabled(self):
        """Create enabled aligner."""
        return EvidenceAligner(
            enabled=True,
            support_threshold=0.3,
            require_citation=True,
        )

    def test_forged_citation_not_considered_supported(self, aligner_enabled, source_nodes):
        """Test that forged/non-existent citations are NOT considered as evidence.

        Scenario: Sentence has a citation marker [99] but that index doesn't exist.
        Expected: has_support = False
        """
        response_text = "The sky is blue [99]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].citation_indices == [99]
        assert result.sentence_evidences[0].valid_citation_indices == []
        assert result.sentence_evidences[0].invalid_citation_indices == [99]
        assert result.sentence_evidences[0].has_support is False
        assert result.metadata["invalid_citations_found"] is True

    def test_valid_citation_with_matching_content_is_supported(
        self, aligner_enabled, source_nodes
    ):
        """Test that valid citations with matching content ARE considered as evidence.

        Scenario: Sentence has [1] citation, and content "sky is blue" matches source 1.
        Expected: has_support = True
        """
        response_text = "The sky is blue [1]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].citation_indices == [1]
        assert result.sentence_evidences[0].valid_citation_indices == [1]
        assert result.sentence_evidences[0].invalid_citation_indices == []
        assert result.sentence_evidences[0].has_support is True
        assert len(result.sentence_evidences[0].supporting_nodes) > 0
        assert result.sentence_evidences[0].supporting_nodes[0]["node_id"] == "node_sky"
        assert result.sentence_evidences[0].supporting_nodes[0]["score"] == 0.9
        assert result.sentence_evidences[0].supporting_nodes[0]["metadata"] == {"category": "nature"}

    def test_valid_citation_without_matching_content_not_supported(
        self, aligner_enabled, source_nodes
    ):
        """Test that valid citations without matching content are NOT considered as evidence.

        Scenario: Sentence has [1] citation, but content "dragons are real" doesn't match source 1.
        Expected: has_support = False
        """
        response_text = "Dragons are real and breathe fire [1]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].citation_indices == [1]
        assert result.sentence_evidences[0].valid_citation_indices == [1]
        assert result.sentence_evidences[0].has_support is False
        assert len(result.sentence_evidences[0].cited_nodes) == 1
        assert len(result.sentence_evidences[0].supporting_nodes) == 0

    def test_mixed_valid_and_invalid_citations(self, aligner_enabled, source_nodes):
        """Test mixed valid and invalid citations.

        Scenario: Sentence has [1] (valid, matching) and [99] (invalid).
        Expected: has_support = True (because [1] is valid and matches)
                  invalid_citations_found = True
        """
        response_text = "The sky is blue [1] and dragons exist [99]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].citation_indices == [1, 99]
        assert result.sentence_evidences[0].valid_citation_indices == [1]
        assert result.sentence_evidences[0].invalid_citation_indices == [99]
        assert result.sentence_evidences[0].has_support is True
        assert result.metadata["invalid_citations_found"] is True

    def test_no_citation_marked_uncertain(self, aligner_enabled, source_nodes):
        """Test that sentences without any citations are marked as uncertain."""
        response_text = "Unicorns are magical creatures. They live in forests."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 2
        assert result.sentence_evidences[0].has_support is False
        assert result.sentence_evidences[1].has_support is False
        assert "[不确定]" in result.processed_response
        assert "知识库中没有明确依据" in result.processed_response


class TestEvidenceAlignerSwitchBehavior:
    """Tests for switch behavior - old behavior preserved when disabled."""

    @pytest.fixture
    def source_nodes(self):
        """Create test source nodes."""
        nodes = []
        node1 = MockNode(text="The sky is blue.", node_id="node_1", metadata={})
        nodes.append(MockNodeWithScore(node1, score=0.9))
        return nodes

    def test_disabled_aligner_returns_original_response(self, source_nodes):
        """Test that disabled aligner returns original response unchanged.

        Key requirement: "关闭开关旧行为完全不变"
        """
        aligner_disabled = EvidenceAligner(enabled=False)
        response_text = "The sky is blue [1]. Unicorns are real."

        result = aligner_disabled.align(response_text, source_nodes)

        assert result.original_response == response_text
        assert result.processed_response == response_text
        assert result.sentence_evidences == []
        assert result.metadata["enabled"] is False

    def test_enabled_aligner_modifies_unsupported_sentences(self, source_nodes):
        """Test that enabled aligner modifies unsupported sentences."""
        aligner_enabled = EvidenceAligner(enabled=True)
        response_text = "Unicorns are real."

        result = aligner_enabled.align(response_text, source_nodes)

        assert result.original_response == response_text
        assert "[不确定]" in result.processed_response
        assert "知识库中没有明确依据" in result.processed_response
        assert len(result.sentence_evidences) == 1


class TestEvidenceAlignerNodeInfoPreservation:
    """Tests for complete NodeWithScore information preservation.

    Key requirement: 保留完整的 NodeWithScore 关联信息，包括原始 node_id、score、metadata
    """

    @pytest.fixture
    def source_nodes(self):
        """Create test source nodes with complete information."""
        nodes = []
        node1 = MockNode(
            text="The sky is blue during the day.",
            node_id="doc_001_page_5",
            metadata={
                "source_file": "astronomy_101.pdf",
                "page_number": 5,
                "chapter": "Atmosphere",
                "confidence": 0.98,
            },
        )
        node2 = MockNode(
            text="The grass is green in spring.",
            node_id="doc_002_page_12",
            metadata={
                "source_file": "biology_101.pdf",
                "page_number": 12,
                "chapter": "Plants",
            },
        )
        nodes.append(MockNodeWithScore(node1, score=0.92))
        nodes.append(MockNodeWithScore(node2, score=0.87))
        return nodes

    @pytest.fixture
    def aligner_enabled(self):
        return EvidenceAligner(enabled=True, support_threshold=0.3)

    def test_supporting_nodes_complete_info(self, aligner_enabled, source_nodes):
        """Test that supporting_nodes contains complete NodeWithScore information."""
        response_text = "The sky is blue during the day [1]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert len(result.sentence_evidences[0].supporting_nodes) == 1

        supporting_node = result.sentence_evidences[0].supporting_nodes[0]

        assert supporting_node["source_index"] == 1
        assert supporting_node["node_id"] == "doc_001_page_5"
        assert supporting_node["score"] == 0.92
        assert supporting_node["text"] == "The sky is blue during the day."
        assert supporting_node["metadata"]["source_file"] == "astronomy_101.pdf"
        assert supporting_node["metadata"]["page_number"] == 5
        assert supporting_node["metadata"]["chapter"] == "Atmosphere"

    def test_cited_nodes_complete_info(self, aligner_enabled, source_nodes):
        """Test that cited_nodes contains complete information even if not supporting."""
        response_text = "Dragons breathe fire [1]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert len(result.sentence_evidences[0].cited_nodes) == 1
        assert len(result.sentence_evidences[0].supporting_nodes) == 0

        cited_node = result.sentence_evidences[0].cited_nodes[0]

        assert cited_node["node_id"] == "doc_001_page_5"
        assert cited_node["score"] == 0.92
        assert cited_node["metadata"]["source_file"] == "astronomy_101.pdf"

    def test_source_nodes_info_in_result(self, aligner_enabled, source_nodes):
        """Test that source_nodes_info contains complete information for all sources."""
        response_text = "The sky is blue [1]."

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.source_nodes_info) == 2

        assert result.source_nodes_info[0]["source_index"] == 1
        assert result.source_nodes_info[0]["node_id"] == "doc_001_page_5"
        assert result.source_nodes_info[0]["score"] == 0.92

        assert result.source_nodes_info[1]["source_index"] == 2
        assert result.source_nodes_info[1]["node_id"] == "doc_002_page_12"
        assert result.source_nodes_info[1]["score"] == 0.87


class TestEvidenceAlignerEnrichMetadata:
    """Tests for enrich_response_metadata method."""

    @pytest.fixture
    def aligner_enabled(self):
        return EvidenceAligner(enabled=True)

    @pytest.fixture
    def source_nodes(self):
        nodes = []
        node1 = MockNode(text="The sky is blue.", node_id="node_1", metadata={})
        nodes.append(MockNodeWithScore(node1, score=0.9))
        return nodes

    def test_enrich_metadata_adds_evidence_alignment_info(self, aligner_enabled, source_nodes):
        """Test that enrich_response_metadata adds evidence alignment info."""
        response_text = "The sky is blue [1]. Unicorns are real."
        alignment_result = aligner_enabled.align(response_text, source_nodes)

        original_metadata = {"existing_key": "existing_value"}
        enriched = aligner_enabled.enrich_response_metadata(original_metadata, alignment_result)

        assert enriched["existing_key"] == "existing_value"
        assert "evidence_alignment" in enriched

        ea_info = enriched["evidence_alignment"]
        assert ea_info["original_response"] == response_text
        assert len(ea_info["sentence_evidences"]) == 2
        assert ea_info["stats"]["total_sentences"] == 2
        assert ea_info["stats"]["supported_sentences"] == 1
        assert ea_info["stats"]["unsupported_sentences"] == 1

    def test_enrich_metadata_none_original(self, aligner_enabled, source_nodes):
        """Test that enrich_response_metadata handles None original metadata."""
        response_text = "The sky is blue [1]."
        alignment_result = aligner_enabled.align(response_text, source_nodes)

        enriched = aligner_enabled.enrich_response_metadata(None, alignment_result)

        assert enriched is not None
        assert "evidence_alignment" in enriched

    def test_enrich_metadata_disabled_result(self, source_nodes):
        """Test that disabled result doesn't add evidence_alignment info."""
        aligner_disabled = EvidenceAligner(enabled=False)
        response_text = "The sky is blue [1]."
        alignment_result = aligner_disabled.align(response_text, source_nodes)

        original_metadata = {"existing_key": "existing_value"}
        enriched = aligner_disabled.enrich_response_metadata(original_metadata, alignment_result)

        assert enriched == {"existing_key": "existing_value"}
        assert "evidence_alignment" not in enriched


class TestEvidenceAlignerEdgeCases:
    """Tests for edge cases."""

    @pytest.fixture
    def aligner_enabled(self):
        return EvidenceAligner(enabled=True)

    def test_empty_response(self, aligner_enabled):
        """Test handling of empty response."""
        source_nodes = []
        result = aligner_enabled.align("", source_nodes)

        assert result.original_response == ""
        assert result.processed_response == ""
        assert result.sentence_evidences == []

    def test_empty_source_nodes(self, aligner_enabled):
        """Test handling of empty source nodes."""
        response_text = "The sky is blue [1]."
        source_nodes = []

        result = aligner_enabled.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].invalid_citation_indices == [1]
        assert result.sentence_evidences[0].has_support is False

    def test_require_citation_false(self):
        """Test behavior when require_citation is False.

        In this mode, sentences can be supported by content matching even without citations.
        """
        aligner = EvidenceAligner(enabled=True, require_citation=False, support_threshold=0.3)

        node1 = MockNode(text="The sky is blue.", node_id="node_1", metadata={})
        source_nodes = [MockNodeWithScore(node1, score=0.9)]

        response_text = "The sky is blue."

        result = aligner.align(response_text, source_nodes)

        assert len(result.sentence_evidences) == 1
        assert result.sentence_evidences[0].has_support is True


class TestEvidenceAlignerMarkUncertainOption:
    """Tests for mark_uncertain option."""

    @pytest.fixture
    def source_nodes(self):
        node1 = MockNode(text="The sky is blue.", node_id="node_1", metadata={})
        return [MockNodeWithScore(node1, score=0.9)]

    def test_mark_uncertain_false_preserves_original(self, source_nodes):
        """Test that mark_uncertain=False preserves original text."""
        aligner = EvidenceAligner(enabled=True, mark_uncertain=False)
        response_text = "Unicorns are real."

        result = aligner.align(response_text, source_nodes)

        assert result.processed_response == response_text
        assert "[不确定]" not in result.processed_response

    def test_mark_uncertain_true_adds_markers(self, source_nodes):
        """Test that mark_uncertain=True adds uncertainty markers."""
        aligner = EvidenceAligner(enabled=True, mark_uncertain=True)
        response_text = "Unicorns are real."

        result = aligner.align(response_text, source_nodes)

        assert "[不确定]" in result.processed_response
        assert "知识库中没有明确依据" in result.processed_response
