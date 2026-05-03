"""Tests for evidence alignment in CitationQueryEngine."""

from unittest.mock import MagicMock, patch

import pytest

from llama_index.core.base.response.schema import Response
from llama_index.core.query_engine.citation_query_engine import CitationQueryEngine
from llama_index.core.response_synthesizers.evidence_alignment import EvidenceAligner
from llama_index.core.schema import NodeWithScore, TextNode


class TestCitationQueryEngineEvidenceAlignment:
    """Tests for evidence alignment in CitationQueryEngine."""

    @pytest.fixture
    def mock_retriever(self):
        """Create a mock retriever."""
        retriever = MagicMock()
        return retriever

    @pytest.fixture
    def mock_llm(self):
        """Create a mock LLM."""
        llm = MagicMock()
        llm.predict.return_value = "The sky is blue [1]. The grass is green [2]."
        return llm

    @pytest.fixture
    def source_nodes(self):
        """Create test source nodes."""
        node1 = TextNode(text="The sky is blue and red.", node_id="node_1")
        node2 = TextNode(text="The grass is green.", node_id="node_2")
        return [
            NodeWithScore(node=node1, score=0.9),
            NodeWithScore(node=node2, score=0.8),
        ]

    def test_evidence_alignment_disabled_by_default(self, mock_retriever, mock_llm):
        """Test that evidence alignment is disabled by default."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
        )

        assert engine._enable_evidence_alignment is False
        assert engine._evidence_aligner.enabled is False

    def test_evidence_alignment_enabled(self, mock_retriever, mock_llm):
        """Test that evidence alignment can be enabled."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        assert engine._enable_evidence_alignment is True
        assert engine._evidence_aligner.enabled is True

    def test_create_citation_nodes_returns_mapping(self, mock_retriever, mock_llm, source_nodes):
        """Test that _create_citation_nodes returns both nodes and mapping."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
        )

        citation_nodes, source_index_to_node_id = engine._create_citation_nodes(source_nodes)

        assert len(citation_nodes) == 2
        assert source_index_to_node_id == {1: "node_1", 2: "node_2"}

        assert "Source 1:" in citation_nodes[0].node.get_content()
        assert "Source 2:" in citation_nodes[1].node.get_content()

    def test_apply_evidence_alignment_disabled(self, mock_retriever, mock_llm, source_nodes):
        """Test that _apply_evidence_alignment does nothing when disabled."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=False,
        )

        original_response = Response(
            response="The sky is blue. The grass is green.",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        assert result.response == "The sky is blue. The grass is green."
        assert result.metadata is None or "evidence_alignment" not in (result.metadata or {})

    def test_apply_evidence_alignment_enabled_with_supported_sentences(
        self, mock_retriever, mock_llm, source_nodes
    ):
        """Test that supported sentences are preserved when alignment is enabled."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        original_response = Response(
            response="The sky is blue [1]. The grass is green [2].",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        assert "The sky is blue [1]." in result.response
        assert "The grass is green [2]." in result.response
        assert result.metadata is not None
        assert "evidence_alignment" in result.metadata

        ea_info = result.metadata["evidence_alignment"]
        assert ea_info["stats"]["supported_sentences"] == 2
        assert ea_info["stats"]["unsupported_sentences"] == 0

    def test_apply_evidence_alignment_enabled_with_unsupported_sentences(
        self, mock_retriever, mock_llm, source_nodes
    ):
        """Test that unsupported sentences are marked as uncertain."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        original_response = Response(
            response="The sky is blue [1]. Unicorns are real.",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        assert "The sky is blue [1]." in result.response
        assert "[不确定]" in result.response
        assert "知识库中没有明确依据" in result.response
        assert result.metadata is not None
        assert "evidence_alignment" in result.metadata

        ea_info = result.metadata["evidence_alignment"]
        assert ea_info["stats"]["supported_sentences"] == 1
        assert ea_info["stats"]["unsupported_sentences"] == 1

        sentence_evidences = ea_info["sentence_evidences"]
        assert sentence_evidences[0]["has_support"] is True
        assert sentence_evidences[1]["has_support"] is False

    def test_apply_evidence_alignment_mixed_sentences(
        self, mock_retriever, mock_llm, source_nodes
    ):
        """Test that mixed sentences are handled correctly."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        original_response = Response(
            response="The sky is blue [1]. This is unsupported. The grass is green [2].",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        assert "The sky is blue [1]." in result.response
        assert "The grass is green [2]." in result.response
        assert "[不确定]" in result.response
        assert result.metadata is not None
        assert "evidence_alignment" in result.metadata

        ea_info = result.metadata["evidence_alignment"]
        assert ea_info["stats"]["total_sentences"] == 3
        assert ea_info["stats"]["supported_sentences"] == 2
        assert ea_info["stats"]["unsupported_sentences"] == 1

    def test_sentence_evidences_contains_source_mapping(
        self, mock_retriever, mock_llm, source_nodes
    ):
        """Test that sentence evidences contain correct source mapping."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        original_response = Response(
            response="The sky is blue [1]. The grass is green [2].",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        ea_info = result.metadata["evidence_alignment"]
        sentence_evidences = ea_info["sentence_evidences"]

        assert sentence_evidences[0]["supporting_source_indices"] == [1]
        assert sentence_evidences[0]["supporting_node_ids"] == ["node_1"]
        assert sentence_evidences[1]["supporting_source_indices"] == [2]
        assert sentence_evidences[1]["supporting_node_ids"] == ["node_2"]

    def test_source_node_map_preserved(self, mock_retriever, mock_llm, source_nodes):
        """Test that source node map is preserved in metadata."""
        engine = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        original_response = Response(
            response="The sky is blue [1].",
            source_nodes=source_nodes,
        )

        result = engine._apply_evidence_alignment(
            original_response, source_nodes, {1: "node_1", 2: "node_2"}
        )

        ea_info = result.metadata["evidence_alignment"]
        assert ea_info["source_node_map"] == {1: "node_1", 2: "node_2"}

    def test_old_behavior_preserved_when_disabled(self, mock_retriever, mock_llm, source_nodes):
        """Test that old behavior is preserved when evidence alignment is disabled."""
        engine_enabled = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=True,
        )

        engine_disabled = CitationQueryEngine(
            retriever=mock_retriever,
            llm=mock_llm,
            enable_evidence_alignment=False,
        )

        response_with_unsupported = Response(
            response="Unicorns are real.",
            source_nodes=source_nodes,
        )

        result_enabled = engine_enabled._apply_evidence_alignment(
            response_with_unsupported, source_nodes, {1: "node_1", 2: "node_2"}
        )

        result_disabled = engine_disabled._apply_evidence_alignment(
            Response(
                response="Unicorns are real.",
                source_nodes=source_nodes,
            ),
            source_nodes,
            {1: "node_1", 2: "node_2"},
        )

        assert "[不确定]" in result_enabled.response
        assert "知识库中没有明确依据" in result_enabled.response

        assert result_disabled.response == "Unicorns are real."
        assert "[不确定]" not in result_disabled.response
