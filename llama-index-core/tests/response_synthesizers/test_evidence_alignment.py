"""Tests for evidence alignment functionality."""

import pytest

from llama_index.core.response_synthesizers.evidence_alignment import (
    EvidenceAligner,
    EvidenceAlignmentResult,
    SentenceEvidence,
    _extract_citation_indices,
    _remove_citation_markers,
    _split_into_sentences,
)


class TestSentenceSplitting:
    """Tests for sentence splitting utility."""

    def test_split_into_sentences_basic(self):
        """Test basic sentence splitting."""
        text = "Hello world. This is a test. How are you?"
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "Hello world."
        assert sentences[1] == "This is a test."
        assert sentences[2] == "How are you?"

    def test_split_into_sentences_chinese(self):
        """Test sentence splitting with Chinese punctuation."""
        text = "你好世界。这是一个测试。你好吗？"
        sentences = _split_into_sentences(text)
        assert len(sentences) == 3
        assert sentences[0] == "你好世界。"
        assert sentences[1] == "这是一个测试。"
        assert sentences[2] == "你好吗？"

    def test_split_into_sentences_empty(self):
        """Test sentence splitting with empty text."""
        assert _split_into_sentences("") == []
        assert _split_into_sentences("   ") == []


class TestCitationExtraction:
    """Tests for citation extraction utilities."""

    def test_extract_citation_indices_single(self):
        """Test extracting single citation index."""
        sentence = "The sky is blue [1]."
        indices = _extract_citation_indices(sentence)
        assert indices == [1]

    def test_extract_citation_indices_multiple(self):
        """Test extracting multiple citation indices."""
        sentence = "The sky is blue [1], and it is also red [2] in the evening."
        indices = _extract_citation_indices(sentence)
        assert indices == [1, 2]

    def test_extract_citation_indices_none(self):
        """Test extracting citation indices when none exist."""
        sentence = "The sky is blue."
        indices = _extract_citation_indices(sentence)
        assert indices == []

    def test_remove_citation_markers(self):
        """Test removing citation markers from text."""
        text = "The sky is blue [1], and it is also red [2] in the evening."
        cleaned = _remove_citation_markers(text)
        assert cleaned == "The sky is blue, and it is also red in the evening."

    def test_remove_citation_markers_none(self):
        """Test removing citation markers when none exist."""
        text = "The sky is blue."
        cleaned = _remove_citation_markers(text)
        assert cleaned == "The sky is blue."


class TestEvidenceAligner:
    """Tests for the EvidenceAligner class."""

    def test_aligner_disabled(self):
        """Test that disabled aligner returns original response."""
        aligner = EvidenceAligner(enabled=False)
        response_text = "The sky is blue [1]. The grass is green [2]."
        source_nodes = []
        source_index_to_node_id = {1: "node_1", 2: "node_2"}

        result = aligner.align(response_text, source_nodes, source_index_to_node_id)

        assert result.original_response == response_text
        assert result.processed_response == response_text
        assert result.sentence_evidences == []
        assert result.metadata["enabled"] is False

    def test_aligner_enabled_with_citations(self):
        """Test that enabled aligner processes sentences with citations."""
        aligner = EvidenceAligner(enabled=True)
        response_text = "The sky is blue [1]. The grass is green [2]."
        source_nodes = []
        source_index_to_node_id = {1: "node_1", 2: "node_2"}

        result = aligner.align(response_text, source_nodes, source_index_to_node_id)

        assert len(result.sentence_evidences) == 2

        assert result.sentence_evidences[0].sentence == "The sky is blue [1]."
        assert result.sentence_evidences[0].has_support is True
        assert result.sentence_evidences[0].supporting_source_indices == [1]
        assert result.sentence_evidences[0].supporting_node_ids == ["node_1"]
        assert result.sentence_evidences[0].processed_text == "The sky is blue [1]."

        assert result.sentence_evidences[1].sentence == "The grass is green [2]."
        assert result.sentence_evidences[1].has_support is True
        assert result.sentence_evidences[1].supporting_source_indices == [2]
        assert result.sentence_evidences[1].supporting_node_ids == ["node_2"]

    def test_aligner_enabled_without_citations(self):
        """Test that enabled aligner marks sentences without citations as uncertain."""
        aligner = EvidenceAligner(
            enabled=True,
            mark_uncertain=True,
            uncertain_prefix="[不确定] ",
            uncertain_suffix="（知识库中没有明确依据）",
        )
        response_text = "The sky is pink. The grass is purple."
        source_nodes = []
        source_index_to_node_id = {}

        result = aligner.align(response_text, source_nodes, source_index_to_node_id)

        assert len(result.sentence_evidences) == 2

        assert result.sentence_evidences[0].sentence == "The sky is pink."
        assert result.sentence_evidences[0].has_support is False
        assert "[不确定]" in result.sentence_evidences[0].processed_text
        assert "知识库中没有明确依据" in result.sentence_evidences[0].processed_text

        assert result.sentence_evidences[1].sentence == "The grass is purple."
        assert result.sentence_evidences[1].has_support is False

    def test_aligner_mixed_sentences(self):
        """Test that aligner handles mixed sentences correctly."""
        aligner = EvidenceAligner(enabled=True)
        response_text = "The sky is blue [1]. Unicorns are real."
        source_nodes = []
        source_index_to_node_id = {1: "node_1"}

        result = aligner.align(response_text, source_nodes, source_index_to_node_id)

        assert len(result.sentence_evidences) == 2

        assert result.sentence_evidences[0].has_support is True
        assert result.sentence_evidences[1].has_support is False

        assert "The sky is blue [1]." in result.processed_response
        assert "[不确定]" in result.processed_response

    def test_enrich_response_metadata(self):
        """Test enriching response metadata with alignment info."""
        aligner = EvidenceAligner(enabled=True)
        response_text = "The sky is blue [1]."
        source_nodes = []
        source_index_to_node_id = {1: "node_1"}

        result = aligner.align(response_text, source_nodes, source_index_to_node_id)

        original_metadata = {"existing_key": "existing_value"}
        enriched = aligner.enrich_response_metadata(original_metadata, result)

        assert enriched["existing_key"] == "existing_value"
        assert "evidence_alignment" in enriched

        ea_info = enriched["evidence_alignment"]
        assert ea_info["original_response"] == response_text
        assert ea_info["processed_response"] == response_text
        assert len(ea_info["sentence_evidences"]) == 1
        assert ea_info["stats"]["total_sentences"] == 1
        assert ea_info["stats"]["supported_sentences"] == 1
        assert ea_info["stats"]["unsupported_sentences"] == 0


class TestEvidenceAlignmentResult:
    """Tests for EvidenceAlignmentResult dataclass."""

    def test_result_creation(self):
        """Test creating an EvidenceAlignmentResult."""
        sentence_evidence = SentenceEvidence(
            sentence="The sky is blue [1].",
            has_support=True,
            supporting_source_indices=[1],
            supporting_node_ids=["node_1"],
            processed_text="The sky is blue [1].",
        )

        result = EvidenceAlignmentResult(
            original_response="The sky is blue [1].",
            processed_response="The sky is blue [1].",
            sentence_evidences=[sentence_evidence],
            source_node_map={1: "node_1"},
            metadata={"test": "value"},
        )

        assert result.original_response == "The sky is blue [1]."
        assert result.processed_response == "The sky is blue [1]."
        assert len(result.sentence_evidences) == 1
        assert result.source_node_map == {1: "node_1"}
        assert result.metadata == {"test": "value"}
