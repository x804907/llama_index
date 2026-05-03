"""Evidence alignment module for RAG response validation.

This module provides functionality to verify that generated responses
are supported by the retrieved source nodes, and to track the mapping
between response sentences and their supporting evidence.

Key design principles:
1. Distinguish between "has citation marker" and "has actual evidence support"
2. Validate that the cited source node content actually supports the sentence
3. Preserve complete NodeWithScore information (node_id, score, metadata)
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SentenceEvidence:
    """Evidence alignment information for a single sentence.

    Attributes:
        sentence: The original sentence text (without citation markers).
        has_support: Whether the sentence has actual supporting evidence.
        citation_indices: List of citation indices found in the sentence (e.g., [1], [2]).
        valid_citation_indices: List of valid citation indices that exist in source nodes.
        invalid_citation_indices: List of invalid citation indices (forged/non-existent).
        supporting_nodes: List of NodeWithScore objects that actually support this sentence.
        cited_nodes: List of NodeWithScore objects cited by the sentence (may not support).
        processed_text: The processed text (may be marked as uncertain if no support).
        support_score: A score indicating the strength of evidence support (0.0 to 1.0).
    """

    sentence: str
    has_support: bool
    citation_indices: List[int] = field(default_factory=list)
    valid_citation_indices: List[int] = field(default_factory=list)
    invalid_citation_indices: List[int] = field(default_factory=list)
    supporting_nodes: List[Dict[str, Any]] = field(default_factory=list)
    cited_nodes: List[Dict[str, Any]] = field(default_factory=list)
    processed_text: str = ""
    support_score: float = 0.0


@dataclass
class EvidenceAlignmentResult:
    """Result of evidence alignment check.

    Attributes:
        original_response: The original response text.
        processed_response: The processed response text (with uncertainty markers).
        sentence_evidences: List of SentenceEvidence objects for each sentence.
        source_nodes_info: Complete information about source nodes (node_id, score, metadata).
        metadata: Additional metadata about the alignment.
    """

    original_response: str
    processed_response: str
    sentence_evidences: List[SentenceEvidence]
    source_nodes_info: List[Dict[str, Any]]
    metadata: Dict[str, Any] = field(default_factory=dict)


def _split_into_sentences(text: str) -> List[str]:
    """Split text into sentences using simple regex-based approach.

    Args:
        text: The input text to split.

    Returns:
        List of sentences.
    """
    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def _extract_citation_indices(sentence: str) -> List[int]:
    """Extract citation indices from a sentence.

    Citations are in the format [1], [2], etc.

    Args:
        sentence: The sentence to extract citations from.

    Returns:
        List of citation indices (1-based).
    """
    pattern = r"\[(\d+)\]"
    matches = re.findall(pattern, sentence)
    return [int(match) for match in matches]


def _remove_citation_markers(text: str) -> str:
    """Remove citation markers like [1], [2] from text.

    Args:
        text: The text to process.

    Returns:
        Text without citation markers.
    """
    pattern = r"\s*\[\d+\]"
    return re.sub(pattern, "", text).strip()


def _compute_semantic_overlap(sentence: str, source_text: str) -> float:
    """Compute semantic overlap between a sentence and source text.

    This uses a word-based overlap approach as a simple proxy for semantic similarity.
    In a production system, this could be replaced with embeddings-based similarity.

    Args:
        sentence: The sentence to check.
        source_text: The source text to compare against.

    Returns:
        Overlap score between 0.0 and 1.0.
    """
    sentence_clean = _remove_citation_markers(sentence).lower()
    source_clean = source_text.lower()

    sentence_words = set(re.findall(r"\w+", sentence_clean))
    source_words = set(re.findall(r"\w+", source_clean))

    if not sentence_words:
        return 0.0

    common_words = sentence_words & source_words
    overlap = len(common_words) / len(sentence_words)

    return overlap


def _node_with_score_to_dict(node_with_score: Any, source_index: int) -> Dict[str, Any]:
    """Convert a NodeWithScore object to a dictionary with complete information.

    Args:
        node_with_score: NodeWithScore object.
        source_index: The 1-based source index.

    Returns:
        Dictionary containing node_id, score, metadata, source_index, and text.
    """
    result = {
        "source_index": source_index,
        "node_id": "",
        "score": None,
        "metadata": {},
        "text": "",
    }

    if hasattr(node_with_score, "score"):
        result["score"] = node_with_score.score

    if hasattr(node_with_score, "node"):
        node = node_with_score.node
        if hasattr(node, "node_id"):
            result["node_id"] = node.node_id or ""
        if hasattr(node, "metadata"):
            result["metadata"] = node.metadata or {}
        if hasattr(node, "get_content"):
            try:
                result["text"] = node.get_content()
            except Exception:
                pass
        elif hasattr(node, "text"):
            result["text"] = node.text or ""

    return result


class EvidenceAligner:
    """Aligns generated response sentences with source node evidence.

    This class provides true evidence alignment by:
    1. Extracting citation indices from sentences
    2. Validating that cited indices actually exist in source nodes
    3. Verifying that the cited source content actually supports the sentence
       (using semantic overlap)
    4. Marking sentences without genuine support as uncertain

    Attributes:
        enabled: Whether evidence alignment is enabled.
        mark_uncertain: Whether to mark sentences without genuine support as uncertain.
        uncertain_prefix: Prefix for uncertain sentences.
        uncertain_suffix: Suffix for uncertain sentences.
        support_threshold: Minimum overlap score to consider a sentence supported (0.0 to 1.0).
        require_citation: Whether a valid citation is required for support.
    """

    def __init__(
        self,
        enabled: bool = False,
        mark_uncertain: bool = True,
        uncertain_prefix: str = "[不确定] ",
        uncertain_suffix: str = "（知识库中没有明确依据）",
        support_threshold: float = 0.3,
        require_citation: bool = True,
    ) -> None:
        """Initialize the EvidenceAligner.

        Args:
            enabled: Whether evidence alignment is enabled.
            mark_uncertain: Whether to mark sentences without genuine support as uncertain.
            uncertain_prefix: Prefix for uncertain sentences.
            uncertain_suffix: Suffix for uncertain sentences.
            support_threshold: Minimum overlap score to consider a sentence supported.
            require_citation: Whether a valid citation is required for support.
        """
        self.enabled = enabled
        self.mark_uncertain = mark_uncertain
        self.uncertain_prefix = uncertain_prefix
        self.uncertain_suffix = uncertain_suffix
        self.support_threshold = support_threshold
        self.require_citation = require_citation

    def _validate_and_verify_support(
        self,
        sentence: str,
        citation_indices: List[int],
        source_index_map: Dict[int, Dict[str, Any]],
    ) -> Tuple[List[int], List[int], List[Dict[str, Any]], List[Dict[str, Any]], float]:
        """Validate citations and verify actual evidence support.

        Args:
            sentence: The sentence to check.
            citation_indices: List of citation indices from the sentence.
            source_index_map: Mapping from source index to node info dict.

        Returns:
            Tuple of (valid_indices, invalid_indices, supporting_nodes, cited_nodes, max_support_score)
        """
        valid_indices: List[int] = []
        invalid_indices: List[int] = []
        cited_nodes: List[Dict[str, Any]] = []
        supporting_nodes: List[Dict[str, Any]] = []
        max_support_score = 0.0

        for idx in citation_indices:
            if idx in source_index_map:
                valid_indices.append(idx)
                node_info = source_index_map[idx]
                cited_nodes.append(node_info)

                overlap = _compute_semantic_overlap(sentence, node_info["text"])
                max_support_score = max(max_support_score, overlap)

                if overlap >= self.support_threshold:
                    if node_info not in supporting_nodes:
                        supporting_nodes.append(node_info)
            else:
                invalid_indices.append(idx)

        return valid_indices, invalid_indices, supporting_nodes, cited_nodes, max_support_score

    def align(
        self,
        response_text: str,
        source_nodes: List[Any],
        source_index_to_node_id: Optional[Dict[int, str]] = None,
    ) -> EvidenceAlignmentResult:
        """Align response sentences with source node evidence.

        This method performs true evidence alignment:
        1. Splits the response into sentences
        2. Extracts citation indices from each sentence
        3. Validates that cited indices exist (detects forged citations)
        4. Verifies that cited source content actually supports the sentence
        5. Marks sentences without genuine support as uncertain

        Args:
            response_text: The generated response text.
            source_nodes: List of source nodes (NodeWithScore objects).
            source_index_to_node_id: Optional mapping from source index (1-based) to node ID.
                If not provided, it will be built from source_nodes.

        Returns:
            EvidenceAlignmentResult containing alignment information.
        """
        if not self.enabled:
            source_nodes_info = [
                _node_with_score_to_dict(node, i + 1) for i, node in enumerate(source_nodes)
            ]
            return EvidenceAlignmentResult(
                original_response=response_text,
                processed_response=response_text,
                sentence_evidences=[],
                source_nodes_info=source_nodes_info,
                metadata={"enabled": False},
            )

        source_index_map: Dict[int, Dict[str, Any]] = {}
        for i, node in enumerate(source_nodes):
            source_index = i + 1
            source_index_map[source_index] = _node_with_score_to_dict(node, source_index)

        sentences = _split_into_sentences(response_text)
        sentence_evidences: List[SentenceEvidence] = []
        processed_sentences: List[str] = []

        for sentence in sentences:
            citation_indices = _extract_citation_indices(sentence)
            sentence_clean = _remove_citation_markers(sentence)

            (
                valid_indices,
                invalid_indices,
                supporting_nodes,
                cited_nodes,
                max_support_score,
            ) = self._validate_and_verify_support(sentence, citation_indices, source_index_map)

            has_support = False
            if self.require_citation:
                has_support = len(valid_indices) > 0 and len(supporting_nodes) > 0
            else:
                has_support = len(supporting_nodes) > 0

            if has_support or not self.mark_uncertain:
                processed_text = sentence
            else:
                if sentence_clean.endswith((".", "。", "!", "！", "?", "？")):
                    base_sentence = sentence_clean[:-1]
                    end_punct = sentence_clean[-1]
                    processed_text = (
                        f"{self.uncertain_prefix}{base_sentence}{self.uncertain_suffix}{end_punct}"
                    )
                else:
                    processed_text = (
                        f"{self.uncertain_prefix}{sentence_clean}{self.uncertain_suffix}"
                    )

            sentence_evidences.append(
                SentenceEvidence(
                    sentence=sentence_clean,
                    has_support=has_support,
                    citation_indices=citation_indices,
                    valid_citation_indices=valid_indices,
                    invalid_citation_indices=invalid_indices,
                    supporting_nodes=supporting_nodes,
                    cited_nodes=cited_nodes,
                    processed_text=processed_text,
                    support_score=max_support_score,
                )
            )
            processed_sentences.append(processed_text)

        processed_response = " ".join(processed_sentences)
        source_nodes_info = list(source_index_map.values())

        return EvidenceAlignmentResult(
            original_response=response_text,
            processed_response=processed_response,
            sentence_evidences=sentence_evidences,
            source_nodes_info=source_nodes_info,
            metadata={
                "enabled": True,
                "total_sentences": len(sentences),
                "supported_sentences": sum(1 for se in sentence_evidences if se.has_support),
                "unsupported_sentences": sum(1 for se in sentence_evidences if not se.has_support),
                "invalid_citations_found": any(
                    len(se.invalid_citation_indices) > 0 for se in sentence_evidences
                ),
            },
        )

    def enrich_response_metadata(
        self,
        response_metadata: Optional[Dict[str, Any]],
        alignment_result: EvidenceAlignmentResult,
    ) -> Dict[str, Any]:
        """Enrich response metadata with evidence alignment information.

        Args:
            response_metadata: The original response metadata.
            alignment_result: The evidence alignment result.

        Returns:
            Enriched metadata dictionary.
        """
        if response_metadata is None:
            response_metadata = {}

        if alignment_result.metadata.get("enabled", False):
            sentence_info = []
            for se in alignment_result.sentence_evidences:
                sentence_info.append(
                    {
                        "sentence": se.sentence,
                        "has_support": se.has_support,
                        "citation_indices": se.citation_indices,
                        "valid_citation_indices": se.valid_citation_indices,
                        "invalid_citation_indices": se.invalid_citation_indices,
                        "supporting_nodes": se.supporting_nodes,
                        "cited_nodes": se.cited_nodes,
                        "processed_text": se.processed_text,
                        "support_score": se.support_score,
                    }
                )

            response_metadata["evidence_alignment"] = {
                "original_response": alignment_result.original_response,
                "processed_response": alignment_result.processed_response,
                "sentence_evidences": sentence_info,
                "source_nodes_info": alignment_result.source_nodes_info,
                "stats": {
                    "total_sentences": alignment_result.metadata.get("total_sentences", 0),
                    "supported_sentences": alignment_result.metadata.get("supported_sentences", 0),
                    "unsupported_sentences": alignment_result.metadata.get("unsupported_sentences", 0),
                    "invalid_citations_found": alignment_result.metadata.get("invalid_citations_found", False),
                },
            }

        return response_metadata
