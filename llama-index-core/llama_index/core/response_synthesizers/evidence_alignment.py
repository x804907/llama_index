"""Evidence alignment module for RAG response validation.

This module provides functionality to verify that generated responses
are supported by the retrieved source nodes, and to track the mapping
between response sentences and their supporting evidence.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SentenceEvidence:
    """Evidence alignment information for a single sentence.

    Attributes:
        sentence: The original sentence text.
        has_support: Whether the sentence has supporting evidence.
        supporting_source_indices: List of source node indices (1-based) that support this sentence.
        supporting_node_ids: List of node IDs that support this sentence.
        processed_text: The processed text (may be marked as uncertain if no support).
    """

    sentence: str
    has_support: bool
    supporting_source_indices: List[int] = field(default_factory=list)
    supporting_node_ids: List[str] = field(default_factory=list)
    processed_text: str = ""


@dataclass
class EvidenceAlignmentResult:
    """Result of evidence alignment check.

    Attributes:
        original_response: The original response text.
        processed_response: The processed response text (with uncertainty markers).
        sentence_evidences: List of SentenceEvidence objects for each sentence.
        source_node_map: Mapping from source index (1-based) to node ID.
        metadata: Additional metadata about the alignment.
    """

    original_response: str
    processed_response: str
    sentence_evidences: List[SentenceEvidence]
    source_node_map: Dict[int, str]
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


class EvidenceAligner:
    """Aligns generated response sentences with source node evidence.

    This class leverages the existing citation mechanism (e.g., [1], [2] markers)
    to map response sentences to their supporting source nodes. It also identifies
    sentences without citations and marks them as uncertain.

    Attributes:
        enabled: Whether evidence alignment is enabled.
        mark_uncertain: Whether to mark sentences without citations as uncertain.
        uncertain_prefix: Prefix for uncertain sentences.
        uncertain_suffix: Suffix for uncertain sentences.
    """

    def __init__(
        self,
        enabled: bool = False,
        mark_uncertain: bool = True,
        uncertain_prefix: str = "[不确定] ",
        uncertain_suffix: str = "（知识库中没有明确依据）",
    ) -> None:
        """Initialize the EvidenceAligner.

        Args:
            enabled: Whether evidence alignment is enabled.
            mark_uncertain: Whether to mark sentences without citations as uncertain.
            uncertain_prefix: Prefix for uncertain sentences.
            uncertain_suffix: Suffix for uncertain sentences.
        """
        self.enabled = enabled
        self.mark_uncertain = mark_uncertain
        self.uncertain_prefix = uncertain_prefix
        self.uncertain_suffix = uncertain_suffix

    def align(
        self,
        response_text: str,
        source_nodes: List[Any],
        source_index_to_node_id: Optional[Dict[int, str]] = None,
    ) -> EvidenceAlignmentResult:
        """Align response sentences with source node evidence.

        This method:
        1. Splits the response into sentences
        2. Extracts citation indices from each sentence
        3. Maps citation indices to actual node IDs
        4. Marks sentences without citations as uncertain (if enabled)

        Args:
            response_text: The generated response text.
            source_nodes: List of source nodes (NodeWithScore objects).
            source_index_to_node_id: Optional mapping from source index (1-based) to node ID.
                If not provided, it will be built from source_nodes.

        Returns:
            EvidenceAlignmentResult containing alignment information.
        """
        if not self.enabled:
            return EvidenceAlignmentResult(
                original_response=response_text,
                processed_response=response_text,
                sentence_evidences=[],
                source_node_map=source_index_to_node_id or {},
                metadata={"enabled": False},
            )

        if source_index_to_node_id is None:
            source_index_to_node_id = {}
            for i, node in enumerate(source_nodes):
                if hasattr(node, "node") and hasattr(node.node, "node_id"):
                    source_index_to_node_id[i + 1] = node.node.node_id
                elif hasattr(node, "node_id"):
                    source_index_to_node_id[i + 1] = node.node_id

        sentences = _split_into_sentences(response_text)
        sentence_evidences: List[SentenceEvidence] = []
        processed_sentences: List[str] = []

        for sentence in sentences:
            citation_indices = _extract_citation_indices(sentence)

            supporting_node_ids: List[str] = []
            for idx in citation_indices:
                if idx in source_index_to_node_id:
                    supporting_node_ids.append(source_index_to_node_id[idx])

            has_support = len(citation_indices) > 0

            if has_support or not self.mark_uncertain:
                processed_text = sentence
            else:
                sentence_without_citations = _remove_citation_markers(sentence)
                if sentence_without_citations.endswith((".", "。", "!", "！", "?", "？")):
                    base_sentence = sentence_without_citations[:-1]
                    end_punct = sentence_without_citations[-1]
                    processed_text = (
                        f"{self.uncertain_prefix}{base_sentence}{self.uncertain_suffix}{end_punct}"
                    )
                else:
                    processed_text = (
                        f"{self.uncertain_prefix}{sentence_without_citations}{self.uncertain_suffix}"
                    )

            sentence_evidences.append(
                SentenceEvidence(
                    sentence=sentence,
                    has_support=has_support,
                    supporting_source_indices=citation_indices,
                    supporting_node_ids=supporting_node_ids,
                    processed_text=processed_text,
                )
            )
            processed_sentences.append(processed_text)

        processed_response = " ".join(processed_sentences)

        return EvidenceAlignmentResult(
            original_response=response_text,
            processed_response=processed_response,
            sentence_evidences=sentence_evidences,
            source_node_map=source_index_to_node_id,
            metadata={
                "enabled": True,
                "total_sentences": len(sentences),
                "supported_sentences": sum(1 for se in sentence_evidences if se.has_support),
                "unsupported_sentences": sum(1 for se in sentence_evidences if not se.has_support),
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
                        "supporting_source_indices": se.supporting_source_indices,
                        "supporting_node_ids": se.supporting_node_ids,
                        "processed_text": se.processed_text,
                    }
                )

            response_metadata["evidence_alignment"] = {
                "original_response": alignment_result.original_response,
                "processed_response": alignment_result.processed_response,
                "sentence_evidences": sentence_info,
                "source_node_map": alignment_result.source_node_map,
                "stats": {
                    "total_sentences": alignment_result.metadata.get("total_sentences", 0),
                    "supported_sentences": alignment_result.metadata.get("supported_sentences", 0),
                    "unsupported_sentences": alignment_result.metadata.get("unsupported_sentences", 0),
                },
            }

        return response_metadata
