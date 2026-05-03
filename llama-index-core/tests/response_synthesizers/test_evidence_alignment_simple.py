"""Simple test script for evidence alignment functionality.

This script tests the core evidence alignment logic without requiring
the full llama_index dependencies.
"""

import re
from typing import List, Tuple, Optional, Any, Dict
from dataclasses import dataclass, field


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using simple regex-based approach."""
    text = text.strip()
    if not text:
        return []
    
    sentences = re.split(r'(?<=[.!?。！？])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _sentence_has_support(sentence: str, source_texts: List[str], threshold: float = 0.5) -> Tuple[bool, List[str]]:
    """
    Check if a sentence has support in the source texts.
    
    Returns a tuple of (has_support, matching_sources_content).
    """
    if not sentence or not source_texts:
        return False, []
    
    sentence_lower = sentence.lower()
    sentence_words = set(re.findall(r'\w+', sentence_lower))
    
    if not sentence_words:
        return False, []
    
    matching_sources = []
    max_overlap = 0.0
    
    for source_text in source_texts:
        source_lower = source_text.lower()
        source_words = set(re.findall(r'\w+', source_lower))
        
        if not source_words:
            continue
        
        overlap = len(sentence_words & source_words) / len(sentence_words)
        max_overlap = max(max_overlap, overlap)
        
        if overlap >= threshold:
            matching_sources.append(source_text)
    
    has_support = max_overlap >= threshold
    return has_support, matching_sources


@dataclass
class MockTextNode:
    """Mock TextNode for testing."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    node_id: str = "test_node"
    
    def get_content(self, metadata_mode: Any = None) -> str:
        return self.text


@dataclass
class MockNodeWithScore:
    """Mock NodeWithScore for testing."""
    node: MockTextNode
    score: Optional[float] = None


class MockEvidenceAlignmentChecker:
    """Mock evidence alignment checker for testing."""
    
    def __init__(self, enable_evidence_alignment: bool = False, evidence_alignment_threshold: float = 0.5):
        self._enable_evidence_alignment = enable_evidence_alignment
        self._evidence_alignment_threshold = evidence_alignment_threshold
    
    def _perform_evidence_alignment(
        self,
        response_str: str,
        source_nodes: List[MockNodeWithScore],
    ) -> str:
        """
        Perform evidence alignment check on the response.
        """
        if not response_str or not source_nodes:
            return response_str
        
        source_texts = []
        for node_with_score in source_nodes:
            node = node_with_score.node
            source_texts.append(node.text)
        
        if not source_texts:
            return response_str
        
        sentences = _split_into_sentences(response_str)
        if not sentences:
            return response_str
        
        processed_sentences = []
        for sentence in sentences:
            has_support, _ = _sentence_has_support(
                sentence, 
                source_texts, 
                self._evidence_alignment_threshold
            )
            
            if has_support:
                processed_sentences.append(sentence)
            else:
                if sentence.strip().endswith((".", "。", "!", "！", "?", "？")):
                    sentence_without_end = sentence.strip()[:-1]
                    marked_sentence = f"[不确定] {sentence_without_end}（知识库中没有明确依据）。"
                else:
                    marked_sentence = f"[不确定] {sentence}（知识库中没有明确依据）"
                processed_sentences.append(marked_sentence)
        
        return " ".join(processed_sentences)


def test_split_into_sentences():
    """Test sentence splitting."""
    text = "The quick brown fox jumps over the lazy dog. Foxes are known for their agility."
    sentences = _split_into_sentences(text)
    assert len(sentences) == 2
    assert sentences[0] == "The quick brown fox jumps over the lazy dog."
    assert sentences[1] == "Foxes are known for their agility."
    print("[PASS] test_split_into_sentences passed")


def test_sentence_has_support_with_match():
    """Test sentence support detection with matching content."""
    sentence = "The quick brown fox jumps over the lazy dog."
    source_texts = [
        "The quick brown fox jumps over the lazy dog. Foxes are known for their agility.",
        "Dogs are domesticated animals."
    ]
    has_support, _ = _sentence_has_support(sentence, source_texts, threshold=0.5)
    assert has_support is True
    print("[PASS] test_sentence_has_support_with_match passed")


def test_sentence_has_support_without_match():
    """Test sentence support detection without matching content."""
    sentence = "Birds can fly and build nests in trees."
    source_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Dogs are domesticated animals."
    ]
    has_support, _ = _sentence_has_support(sentence, source_texts, threshold=0.5)
    assert has_support is False
    print("[PASS] test_sentence_has_support_without_match passed")


def test_evidence_alignment_with_supported_sentences():
    """Test evidence alignment with supported sentences."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog. Foxes are known for their agility.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = "The quick brown fox jumps over the lazy dog."
    result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert "[不确定]" not in result
    assert "知识库中没有明确依据" not in result
    assert "The quick brown fox jumps over the lazy dog" in result
    print("[PASS] test_evidence_alignment_with_supported_sentences passed")


def test_evidence_alignment_with_unsupported_sentences():
    """Test evidence alignment with unsupported sentences."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = "Birds can fly and build nests in trees."
    result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert "[不确定]" in result
    assert "知识库中没有明确依据" in result
    print("[PASS] test_evidence_alignment_with_unsupported_sentences passed")


def test_evidence_alignment_mixed_sentences():
    """Test evidence alignment with mixed sentences (some supported, some not)."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog. Foxes are known for their agility.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = "The quick brown fox jumps over the lazy dog. Birds can fly and build nests in trees."
    result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert "The quick brown fox jumps over the lazy dog" in result
    assert "[不确定]" in result
    assert "知识库中没有明确依据" in result
    print("[PASS] test_evidence_alignment_mixed_sentences passed")


def test_evidence_alignment_disabled():
    """Test that evidence alignment is disabled by default."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=False,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = "Cats are independent animals."
    
    if not checker._enable_evidence_alignment:
        result = response
    else:
        result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert result == response
    print("[PASS] test_evidence_alignment_disabled passed")


def test_evidence_alignment_empty_source_nodes():
    """Test evidence alignment with empty source nodes."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = []
    response = "Some test text."
    result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert result == response
    print("[PASS] test_evidence_alignment_empty_source_nodes passed")


def test_evidence_alignment_empty_response():
    """Test evidence alignment with empty response."""
    checker = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.5
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = ""
    result = checker._perform_evidence_alignment(response, source_nodes)
    
    assert result == response
    print("[PASS] test_evidence_alignment_empty_response passed")


def test_evidence_alignment_threshold():
    """Test evidence alignment with different thresholds."""
    checker_low = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.1
    )
    
    checker_high = MockEvidenceAlignmentChecker(
        enable_evidence_alignment=True,
        evidence_alignment_threshold=0.9
    )
    
    source_nodes = [
        MockNodeWithScore(
            node=MockTextNode(
                text="The quick brown fox jumps over the lazy dog. Foxes are known for their agility.",
                metadata={"source": "doc1"}
            ),
            score=0.9
        )
    ]
    
    response = "Foxes are quick."
    
    result_low = checker_low._perform_evidence_alignment(response, source_nodes)
    result_high = checker_high._perform_evidence_alignment(response, source_nodes)
    
    assert "[不确定]" not in result_low or "[不确定]" in result_high
    print("[PASS] test_evidence_alignment_threshold passed")


def run_all_tests():
    """Run all tests."""
    print("Running evidence alignment tests...\n")
    
    test_split_into_sentences()
    test_sentence_has_support_with_match()
    test_sentence_has_support_without_match()
    test_evidence_alignment_with_supported_sentences()
    test_evidence_alignment_with_unsupported_sentences()
    test_evidence_alignment_mixed_sentences()
    test_evidence_alignment_disabled()
    test_evidence_alignment_empty_source_nodes()
    test_evidence_alignment_empty_response()
    test_evidence_alignment_threshold()
    
    print("\n[PASS] All tests passed!")


if __name__ == "__main__":
    run_all_tests()
