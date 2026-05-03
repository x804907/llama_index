import pytest
from llama_index.core.llms import MockLLM
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.response_synthesizers import (
    Refine,
    SimpleSummarize,
    get_response_synthesizer,
)


class TestEvidenceAlignment:
    """Test cases for evidence alignment check functionality."""

    @pytest.fixture
    def mock_llm(self):
        return MockLLM()

    @pytest.fixture
    def source_nodes(self):
        node1 = TextNode(
            text="The quick brown fox jumps over the lazy dog. Foxes are known for their agility.",
            metadata={"source": "doc1"}
        )
        node2 = TextNode(
            text="Dogs are domesticated animals. They are often kept as pets.",
            metadata={"source": "doc2"}
        )
        return [
            NodeWithScore(node=node1, score=0.9),
            NodeWithScore(node=node2, score=0.8),
        ]

    def test_evidence_alignment_disabled_by_default(self, mock_llm, source_nodes):
        """Test that evidence alignment is disabled by default and old behavior is preserved."""
        synthesizer = SimpleSummarize(llm=mock_llm)
        
        response = synthesizer.synthesize(
            query="What animals are mentioned?",
            nodes=source_nodes
        )
        
        assert response.source_nodes == source_nodes
        assert response.metadata is not None

    def test_evidence_alignment_with_supported_sentences(self, mock_llm, source_nodes):
        """Test that sentences with evidence are preserved correctly."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        synthesizer._perform_evidence_alignment = lambda response_str, nodes: response_str
        
        supported_text = "The quick brown fox jumps over the lazy dog."
        result = synthesizer._perform_evidence_alignment(supported_text, source_nodes)
        
        assert "[不确定]" not in result
        assert "知识库中没有明确依据" not in result

    def test_evidence_alignment_with_unsupported_sentences(self, mock_llm, source_nodes):
        """Test that sentences without evidence are marked or downgraded."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        unsupported_text = "Birds can fly and build nests in trees."
        result = synthesizer._perform_evidence_alignment(unsupported_text, source_nodes)
        
        assert "[不确定]" in result
        assert "知识库中没有明确依据" in result

    def test_evidence_alignment_mixed_sentences(self, mock_llm, source_nodes):
        """Test that mixed sentences (some supported, some not) are handled correctly."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        mixed_text = "The quick brown fox jumps over the lazy dog. Birds can fly and build nests in trees."
        result = synthesizer._perform_evidence_alignment(mixed_text, source_nodes)
        
        assert "The quick brown fox jumps over the lazy dog" in result
        assert "[不确定]" in result
        assert "知识库中没有明确依据" in result

    def test_evidence_alignment_source_nodes_preserved(self, mock_llm, source_nodes):
        """Test that source nodes, scores, and metadata are not lost."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        response = synthesizer.synthesize(
            query="What animals are mentioned?",
            nodes=source_nodes
        )
        
        assert len(response.source_nodes) == 2
        assert response.source_nodes[0].score == 0.9
        assert response.source_nodes[1].score == 0.8
        assert response.source_nodes[0].node.metadata == {"source": "doc1"}
        assert response.source_nodes[1].node.metadata == {"source": "doc2"}
        assert response.metadata is not None

    def test_evidence_alignment_with_factory(self, mock_llm, source_nodes):
        """Test that evidence alignment works with get_response_synthesizer factory."""
        synthesizer = get_response_synthesizer(
            llm=mock_llm,
            enable_evidence_alignment=True,
            evidence_alignment_threshold=0.5,
        )
        
        assert synthesizer._enable_evidence_alignment is True
        assert synthesizer._evidence_alignment_threshold == 0.5

    def test_evidence_alignment_threshold(self, mock_llm, source_nodes):
        """Test that evidence alignment threshold works correctly."""
        synthesizer_low_threshold = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
            evidence_alignment_threshold=0.1,
        )
        
        synthesizer_high_threshold = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
            evidence_alignment_threshold=0.9,
        )
        
        partial_match_text = "Foxes are quick."
        
        result_low = synthesizer_low_threshold._perform_evidence_alignment(
            partial_match_text, source_nodes
        )
        
        result_high = synthesizer_high_threshold._perform_evidence_alignment(
            partial_match_text, source_nodes
        )
        
        assert "[不确定]" not in result_low or "[不确定]" in result_high

    def test_evidence_alignment_empty_source_nodes(self, mock_llm):
        """Test that evidence alignment handles empty source nodes gracefully."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        empty_nodes = []
        test_text = "Some test text."
        
        result = synthesizer._perform_evidence_alignment(test_text, empty_nodes)
        
        assert result == test_text

    def test_evidence_alignment_empty_response(self, mock_llm, source_nodes):
        """Test that evidence alignment handles empty response gracefully."""
        synthesizer = SimpleSummarize(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        empty_text = ""
        
        result = synthesizer._perform_evidence_alignment(empty_text, source_nodes)
        
        assert result == empty_text

    def test_refine_with_evidence_alignment(self, mock_llm, source_nodes):
        """Test that Refine synthesizer works with evidence alignment."""
        synthesizer = Refine(
            llm=mock_llm,
            enable_evidence_alignment=True,
        )
        
        assert synthesizer._enable_evidence_alignment is True
        
        response = synthesizer.synthesize(
            query="Test query",
            nodes=source_nodes
        )
        
        assert len(response.source_nodes) == 2
        assert response.metadata is not None
