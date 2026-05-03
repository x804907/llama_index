"""Node deduplication postprocessor."""

from enum import Enum
from typing import Dict, List, Optional

from llama_index.core.bridge.pydantic import Field
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle


class DedupStrategy(str, Enum):
    """Deduplication strategy.
    
    Attributes:
        NODE_ID: Deduplicate by node_id (exact match).
        CONTENT_HASH: Deduplicate by content hash (same content).
        BOTH: Deduplicate by both node_id and content hash.
    """

    NODE_ID = "node_id"
    CONTENT_HASH = "content_hash"
    BOTH = "both"


class ScoreStrategy(str, Enum):
    """Strategy for handling scores when deduplicating.
    
    Attributes:
        KEEP_HIGHEST: Keep the highest score.
        KEEP_LOWEST: Keep the lowest score.
        AVERAGE: Take the average of all scores.
        SUM: Sum all scores.
    """

    KEEP_HIGHEST = "keep_highest"
    KEEP_LOWEST = "keep_lowest"
    AVERAGE = "average"
    SUM = "sum"


class MetadataStrategy(str, Enum):
    """Strategy for handling metadata when deduplicating.
    
    Attributes:
        KEEP_HIGHEST_SCORE: Keep metadata from the node with highest score.
        MERGE: Merge metadata from all duplicates (later values override earlier ones).
        DEEP_MERGE: Deep merge metadata (for nested dicts).
    """

    KEEP_HIGHEST_SCORE = "keep_highest_score"
    MERGE = "merge"
    DEEP_MERGE = "deep_merge"


class NodeDedupPostProcessor(BaseNodePostprocessor):
    """Node deduplication postprocessor.
    
    This postprocessor deduplicates nodes based on node_id or content hash,
    while preserving metadata and source information.
    
    Features:
    - Deduplicate by node_id, content hash, or both
    - Preserve highest score (or configurable strategy)
    - Merge metadata from duplicate nodes
    - Preserve source node relationships
    - Keep track of all deduplicated nodes for traceability
    
    Example:
        ```python
        from llama_index.core.postprocessor import NodeDedupPostProcessor
        
        dedup_postprocessor = NodeDedupPostProcessor(
            dedup_strategy=DedupStrategy.BOTH,
            score_strategy=ScoreStrategy.KEEP_HIGHEST,
            metadata_strategy=MetadataStrategy.MERGE,
        )
        
        # Use in query engine
        query_engine = RetrieverQueryEngine(
            retriever=retriever,
            node_postprocessors=[dedup_postprocessor, reranker],
        )
        ```
    """

    dedup_strategy: DedupStrategy = Field(
        default=DedupStrategy.BOTH,
        description="Strategy for deduplicating nodes.",
    )
    score_strategy: ScoreStrategy = Field(
        default=ScoreStrategy.KEEP_HIGHEST,
        description="Strategy for handling scores of duplicate nodes.",
    )
    metadata_strategy: MetadataStrategy = Field(
        default=MetadataStrategy.MERGE,
        description="Strategy for handling metadata of duplicate nodes.",
    )
    keep_original_scores: bool = Field(
        default=True,
        description="Whether to track all original scores in metadata.",
    )

    @classmethod
    def class_name(cls) -> str:
        return "NodeDedupPostProcessor"

    def _deep_merge(
        self, base_dict: Dict, merge_dict: Dict
    ) -> Dict:
        """Deep merge two dictionaries.
        
        Args:
            base_dict: The base dictionary to merge into.
            merge_dict: The dictionary to merge from.
            
        Returns:
            The merged dictionary.
        """
        result = dict(base_dict)
        for key, value in merge_dict.items():
            if (
                key in result
                and isinstance(result[key], dict)
                and isinstance(value, dict)
            ):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result

    def _merge_metadata(
        self,
        nodes: List[NodeWithScore],
        highest_score_node: NodeWithScore,
    ) -> Dict:
        """Merge metadata from all duplicate nodes.
        
        Args:
            nodes: List of duplicate nodes.
            highest_score_node: The node with the highest score.
            
        Returns:
            Merged metadata dictionary.
        """
        if self.metadata_strategy == MetadataStrategy.KEEP_HIGHEST_SCORE:
            return dict(highest_score_node.node.metadata)

        base_metadata = dict(highest_score_node.node.metadata)

        for node_with_score in nodes:
            if node_with_score.node_id == highest_score_node.node_id:
                continue

            if self.metadata_strategy == MetadataStrategy.MERGE:
                base_metadata.update(node_with_score.node.metadata)
            elif self.metadata_strategy == MetadataStrategy.DEEP_MERGE:
                base_metadata = self._deep_merge(
                    base_metadata, node_with_score.node.metadata
                )

        return base_metadata

    def _compute_score(
        self, nodes: List[NodeWithScore]
    ) -> Optional[float]:
        """Compute the final score based on the score strategy.
        
        Args:
            nodes: List of duplicate nodes.
            
        Returns:
            The computed score.
        """
        if not nodes:
            return None

        scores = [n.score for n in nodes if n.score is not None]
        
        if not scores:
            return None

        if self.score_strategy == ScoreStrategy.KEEP_HIGHEST:
            return max(scores)
        elif self.score_strategy == ScoreStrategy.KEEP_LOWEST:
            return min(scores)
        elif self.score_strategy == ScoreStrategy.AVERAGE:
            return sum(scores) / len(scores)
        elif self.score_strategy == ScoreStrategy.SUM:
            return sum(scores)
        
        return max(scores)

    def _get_dedup_keys(
        self, node_with_score: NodeWithScore
    ) -> List[str]:
        """Get the deduplication keys for a node.
        
        Args:
            node_with_score: The node to get keys for.
            
        Returns:
            List of deduplication keys.
        """
        keys = []
        
        if (
            self.dedup_strategy == DedupStrategy.NODE_ID
            or self.dedup_strategy == DedupStrategy.BOTH
        ):
            keys.append(f"id:{node_with_score.node_id}")

        if (
            self.dedup_strategy == DedupStrategy.CONTENT_HASH
            or self.dedup_strategy == DedupStrategy.BOTH
        ):
            keys.append(f"hash:{node_with_score.node.hash}")

        return keys

    def _postprocess_nodes(
        self,
        nodes: List[NodeWithScore],
        query_bundle: Optional[QueryBundle] = None,
    ) -> List[NodeWithScore]:
        """Postprocess nodes by deduplicating them.
        
        Args:
            nodes: List of nodes to deduplicate.
            query_bundle: Query bundle (not used in this postprocessor).
            
        Returns:
            Deduplicated list of nodes.
        """
        if len(nodes) <= 1:
            return nodes

        key_to_node_indices: Dict[str, List[int]] = {}
        index_to_visited: Dict[int, bool] = {}

        for idx, node_with_score in enumerate(nodes):
            index_to_visited[idx] = False
            for key in self._get_dedup_keys(node_with_score):
                if key not in key_to_node_indices:
                    key_to_node_indices[key] = []
                key_to_node_indices[key].append(idx)

        merged_groups: List[List[int]] = []

        for idx in range(len(nodes)):
            if index_to_visited[idx]:
                continue

            group_indices = set()
            to_visit = [idx]

            while to_visit:
                current_idx = to_visit.pop()
                if index_to_visited[current_idx]:
                    continue

                index_to_visited[current_idx] = True
                group_indices.add(current_idx)

                for key in self._get_dedup_keys(nodes[current_idx]):
                    for neighbor_idx in key_to_node_indices.get(key, []):
                        if not index_to_visited[neighbor_idx]:
                            to_visit.append(neighbor_idx)

            merged_groups.append(list(group_indices))

        result: List[NodeWithScore] = []

        for group_indices in merged_groups:
            group_nodes = [nodes[idx] for idx in group_indices]

            sorted_nodes = sorted(
                group_nodes,
                key=lambda x: x.score if x.score is not None else -float("inf"),
                reverse=True,
            )
            highest_score_node = sorted_nodes[0]

            final_score = self._compute_score(group_nodes)

            merged_metadata = self._merge_metadata(group_nodes, highest_score_node)

            if self.keep_original_scores:
                original_scores = [
                    n.score for n in group_nodes if n.score is not None
                ]
                if original_scores:
                    merged_metadata["_dedup_original_scores"] = original_scores
                    merged_metadata["_dedup_count"] = len(group_nodes)
                    merged_metadata["_dedup_node_ids"] = [
                        n.node_id for n in group_nodes
                    ]

            new_node = highest_score_node.node.model_copy(deep=True)
            new_node.metadata = merged_metadata

            result.append(
                NodeWithScore(node=new_node, score=final_score)
            )

        result = sorted(
            result,
            key=lambda x: x.score if x.score is not None else -float("inf"),
            reverse=True,
        )

        return result
