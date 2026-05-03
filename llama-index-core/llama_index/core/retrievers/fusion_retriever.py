import asyncio
from enum import Enum
from typing import Dict, List, Optional, Tuple, cast

from llama_index.core.async_utils import run_async_tasks
from llama_index.core.callbacks.base import CallbackManager
from llama_index.core.constants import DEFAULT_SIMILARITY_TOP_K
from llama_index.core.llms.utils import LLMType, resolve_llm
from llama_index.core.prompts import PromptTemplate
from llama_index.core.prompts.mixin import PromptDictType
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import IndexNode, NodeWithScore, QueryBundle
from llama_index.core.settings import Settings

QUERY_GEN_PROMPT = (
    "You are a helpful assistant that generates multiple search queries based on a "
    "single input query. Generate {num_queries} search queries, one on each line, "
    "related to the following input query:\n"
    "Query: {query}\n"
    "Queries:\n"
)


class FUSION_MODES(str, Enum):
    """Enum for different fusion modes."""

    RECIPROCAL_RANK = "reciprocal_rerank"  # apply reciprocal rank fusion
    RELATIVE_SCORE = "relative_score"  # apply relative score fusion
    DIST_BASED_SCORE = "dist_based_score"  # apply distance-based score fusion
    SIMPLE = "simple"  # simple re-ordering of results based on original scores


class QueryFusionRetriever(BaseRetriever):
    def __init__(
        self,
        retrievers: List[BaseRetriever],
        llm: Optional[LLMType] = None,
        query_gen_prompt: Optional[str] = None,
        mode: FUSION_MODES = FUSION_MODES.SIMPLE,
        similarity_top_k: int = DEFAULT_SIMILARITY_TOP_K,
        num_queries: int = 4,
        use_async: bool = True,
        verbose: bool = False,
        callback_manager: Optional[CallbackManager] = None,
        objects: Optional[List[IndexNode]] = None,
        object_map: Optional[dict] = None,
        retriever_weights: Optional[List[float]] = None,
    ) -> None:
        self.num_queries = num_queries
        self.query_gen_prompt = query_gen_prompt or QUERY_GEN_PROMPT
        self.similarity_top_k = similarity_top_k
        self.mode = mode
        self.use_async = use_async

        self._retrievers = retrievers
        if retriever_weights is None:
            self._retriever_weights = [1.0 / len(retrievers)] * len(retrievers)
        else:
            # Sum of retriever_weights must be 1
            total_weight = sum(retriever_weights)
            self._retriever_weights = [w / total_weight for w in retriever_weights]
        self._llm = (
            resolve_llm(llm, callback_manager=callback_manager) if llm else Settings.llm
        )
        super().__init__(
            callback_manager=callback_manager,
            object_map=object_map,
            objects=objects,
            verbose=verbose,
        )

    def _get_prompts(self) -> PromptDictType:
        """Get prompts."""
        return {"query_gen_prompt": PromptTemplate(self.query_gen_prompt)}

    def _update_prompts(self, prompts: PromptDictType) -> None:
        """Update prompts."""
        if "query_gen_prompt" in prompts:
            self.query_gen_prompt = cast(
                PromptTemplate, prompts["query_gen_prompt"]
            ).template

    async def _aget_queries(self, original_query: str) -> List[QueryBundle]:
        prompt_str = self.query_gen_prompt.format(
            num_queries=self.num_queries - 1,
            query=original_query,
        )
        response = await self._llm.acomplete(prompt_str)
        queries = response.text.strip("`").split("\n")
        queries = [q.strip() for q in queries if q.strip()]
        if self._verbose:
            queries_str = "\n".join(queries)
            print(f"Generated queries:\n{queries_str}")
        return [QueryBundle(q) for q in queries[: self.num_queries - 1]]

    def _get_queries(self, original_query: str) -> List[QueryBundle]:
        prompt_str = self.query_gen_prompt.format(
            num_queries=self.num_queries - 1,
            query=original_query,
        )
        response = self._llm.complete(prompt_str)

        # Strip code block and assume LLM properly put each query on a newline
        queries = response.text.strip("`").split("\n")
        queries = [q.strip() for q in queries if q.strip()]
        if self._verbose:
            queries_str = "\n".join(queries)
            print(f"Generated queries:\n{queries_str}")

        # The LLM often returns more queries than we asked for, so trim the list.
        return [QueryBundle(q) for q in queries[: self.num_queries - 1]]

    def _reciprocal_rerank_fusion(
        self, results: Dict[Tuple[str, int], List[NodeWithScore]]
    ) -> List[NodeWithScore]:
        """
        Apply reciprocal rank fusion.

        The original paper uses k=60 for best results:
        https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf
        """
        k = 60.0  # `k` is a parameter used to control the impact of outlier rankings.

        all_flat_nodes: List[NodeWithScore] = []
        node_to_rrf_score: Dict[int, float] = {}
        node_to_provenance: Dict[int, Dict] = {}

        for (query_str, retriever_idx), nodes_with_scores in results.items():
            sorted_nodes = sorted(
                nodes_with_scores, key=lambda x: x.score or 0.0, reverse=True
            )
            for rank, node_with_score in enumerate(sorted_nodes):
                node_idx = len(all_flat_nodes)
                all_flat_nodes.append(node_with_score)

                if node_idx not in node_to_rrf_score:
                    node_to_rrf_score[node_idx] = 0.0
                node_to_rrf_score[node_idx] += 1.0 / (rank + k)

                if node_idx not in node_to_provenance:
                    node_to_provenance[node_idx] = {
                        "_fusion_original_scores": [],
                        "_fusion_queries": [],
                        "_fusion_retriever_indices": [],
                    }

                if node_with_score.score is not None:
                    node_to_provenance[node_idx]["_fusion_original_scores"].append(
                        node_with_score.score
                    )
                if query_str not in node_to_provenance[node_idx]["_fusion_queries"]:
                    node_to_provenance[node_idx]["_fusion_queries"].append(query_str)
                if retriever_idx not in node_to_provenance[node_idx]["_fusion_retriever_indices"]:
                    node_to_provenance[node_idx]["_fusion_retriever_indices"].append(
                        retriever_idx
                    )

        parent: Dict[int, int] = {i: i for i in range(len(all_flat_nodes))}

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u: int, v: int) -> None:
            parent[find(u)] = find(v)

        node_id_to_indices: Dict[str, List[int]] = {}
        text_to_indices: Dict[str, List[int]] = {}

        for idx, node_with_score in enumerate(all_flat_nodes):
            node = node_with_score.node
            if node.node_id not in node_id_to_indices:
                node_id_to_indices[node.node_id] = []
            node_id_to_indices[node.node_id].append(idx)

            if hasattr(node, "text") and node.text is not None:
                text = node.text
                if text not in text_to_indices:
                    text_to_indices[text] = []
                text_to_indices[text].append(idx)

        for indices in node_id_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        for indices in text_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        root_to_indices: Dict[int, List[int]] = {}
        for idx in range(len(all_flat_nodes)):
            root = find(idx)
            if root not in root_to_indices:
                root_to_indices[root] = []
            root_to_indices[root].append(idx)

        result_nodes: List[NodeWithScore] = []

        for indices in root_to_indices.values():
            group_nodes = [all_flat_nodes[i] for i in indices]

            best_idx = max(
                indices,
                key=lambda i: node_to_rrf_score.get(i, 0.0)
            )
            best_node_with_score = all_flat_nodes[best_idx]

            final_score = sum(
                node_to_rrf_score.get(i, 0.0) for i in indices
            )

            merged_metadata = dict(best_node_with_score.node.metadata)
            for node_with_score in group_nodes:
                for key, value in node_with_score.node.metadata.items():
                    if key not in merged_metadata:
                        merged_metadata[key] = value

            provenance: Dict = {
                "_fusion_original_scores": [],
                "_fusion_queries": [],
                "_fusion_retriever_indices": [],
            }
            for idx in indices:
                prov = node_to_provenance[idx]
                provenance["_fusion_original_scores"].extend(prov["_fusion_original_scores"])
                for q in prov["_fusion_queries"]:
                    if q not in provenance["_fusion_queries"]:
                        provenance["_fusion_queries"].append(q)
                for r in prov["_fusion_retriever_indices"]:
                    if r not in provenance["_fusion_retriever_indices"]:
                        provenance["_fusion_retriever_indices"].append(r)

            merged_metadata.update(provenance)

            if len(indices) > 1:
                merged_metadata["_fusion_dedup_count"] = len(indices)
                merged_metadata["_fusion_dedup_node_ids"] = [
                    all_flat_nodes[i].node_id for i in indices]

            new_node = best_node_with_score.node.model_copy(deep=True)
            new_node.metadata = merged_metadata

            result_nodes.append(NodeWithScore(node=new_node, score=final_score))

        return sorted(result_nodes, key=lambda x: x.score or 0.0, reverse=True)

    def _relative_score_fusion(
        self,
        results: Dict[Tuple[str, int], List[NodeWithScore]],
        dist_based: Optional[bool] = False,
    ) -> List[NodeWithScore]:
        """Apply relative score fusion."""
        all_flat_nodes: List[NodeWithScore] = []
        node_to_original_score: Dict[int, Optional[float]] = {}
        node_to_normalized_score: Dict[int, float] = {}
        node_to_query_str: Dict[int, str] = {}
        node_to_retriever_idx: Dict[int, int] = {}

        min_max_scores = {}

        for query_tuple, nodes_with_scores in results.items():
            if not nodes_with_scores:
                min_max_scores[query_tuple] = (0.0, 0.0)
                continue
            scores = [
                node_with_score.score or 0.0 for node_with_score in nodes_with_scores
            ]
            if dist_based:
                mean_score = sum(scores) / len(scores)
                std_dev = (
                    sum((x - mean_score) ** 2 for x in scores) / len(scores)
                ) ** 0.5
                min_score = mean_score - 3 * std_dev
                max_score = mean_score + 3 * std_dev
            else:
                min_score = min(scores)
                max_score = max(scores)
            min_max_scores[query_tuple] = (min_score, max_score)

        for (query_str, retriever_idx), nodes_with_scores in results.items():
            min_score, max_score = min_max_scores[(query_str, retriever_idx)]
            for node_with_score in nodes_with_scores:
                node_idx = len(all_flat_nodes)
                all_flat_nodes.append(node_with_score)

                node_to_original_score[node_idx] = node_with_score.score
                node_to_query_str[node_idx] = query_str
                node_to_retriever_idx[node_idx] = retriever_idx

                if max_score == min_score:
                    normalized_score = 1.0 if max_score > 0 else 0.0
                else:
                    normalized_score = (
                        (node_with_score.score or 0.0) - min_score
                    ) / (max_score - min_score)

                normalized_score = normalized_score * self._retriever_weights[retriever_idx]
                normalized_score /= self.num_queries

                node_to_normalized_score[node_idx] = normalized_score

        parent: Dict[int, int] = {i: i for i in range(len(all_flat_nodes))}

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u: int, v: int) -> None:
            parent[find(u)] = find(v)

        node_id_to_indices: Dict[str, List[int]] = {}
        text_to_indices: Dict[str, List[int]] = {}

        for idx, node_with_score in enumerate(all_flat_nodes):
            node = node_with_score.node
            if node.node_id not in node_id_to_indices:
                node_id_to_indices[node.node_id] = []
            node_id_to_indices[node.node_id].append(idx)

            if hasattr(node, "text") and node.text is not None:
                text = node.text
                if text not in text_to_indices:
                    text_to_indices[text] = []
                text_to_indices[text].append(idx)

        for indices in node_id_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        for indices in text_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        root_to_indices: Dict[int, List[int]] = {}
        for idx in range(len(all_flat_nodes)):
            root = find(idx)
            if root not in root_to_indices:
                root_to_indices[root] = []
            root_to_indices[root].append(idx)

        result_nodes: List[NodeWithScore] = []

        for indices in root_to_indices.values():
            group_nodes = [all_flat_nodes[i] for i in indices]

            best_idx = max(
                indices,
                key=lambda i: node_to_normalized_score.get(i, 0.0)
            )
            best_node_with_score = all_flat_nodes[best_idx]

            final_score = sum(
                node_to_normalized_score.get(i, 0.0) for i in indices
            )

            merged_metadata = dict(best_node_with_score.node.metadata)
            for node_with_score in group_nodes:
                for key, value in node_with_score.node.metadata.items():
                    if key not in merged_metadata:
                        merged_metadata[key] = value

            provenance: Dict = {
                "_fusion_original_scores": [],
                "_fusion_queries": [],
                "_fusion_retriever_indices": [],
            }
            for idx in indices:
                orig_score = node_to_original_score.get(idx)
                if orig_score is not None:
                    provenance["_fusion_original_scores"].append(orig_score)
                q = node_to_query_str.get(idx)
                if q is not None and q not in provenance["_fusion_queries"]:
                    provenance["_fusion_queries"].append(q)
                r = node_to_retriever_idx.get(idx)
                if r is not None and r not in provenance["_fusion_retriever_indices"]:
                    provenance["_fusion_retriever_indices"].append(r)

            merged_metadata.update(provenance)

            if len(indices) > 1:
                merged_metadata["_fusion_dedup_count"] = len(indices)
                merged_metadata["_fusion_dedup_node_ids"] = [
                    all_flat_nodes[i].node_id for i in indices]

            new_node = best_node_with_score.node.model_copy(deep=True)
            new_node.metadata = merged_metadata

            result_nodes.append(NodeWithScore(node=new_node, score=final_score))

        return sorted(result_nodes, key=lambda x: x.score or 0.0, reverse=True)

    def _simple_fusion(
        self, results: Dict[Tuple[str, int], List[NodeWithScore]]
    ) -> List[NodeWithScore]:
        """Apply simple fusion."""
        all_flat_nodes: List[NodeWithScore] = []
        node_to_provenance: Dict[int, Dict] = {}

        for (query_str, retriever_idx), nodes_with_scores in results.items():
            for node_with_score in nodes_with_scores:
                node_idx = len(all_flat_nodes)
                all_flat_nodes.append(node_with_score)

                if node_idx not in node_to_provenance:
                    node_to_provenance[node_idx] = {
                        "_fusion_original_scores": [],
                        "_fusion_queries": [],
                        "_fusion_retriever_indices": [],
                    }

                if node_with_score.score is not None:
                    node_to_provenance[node_idx]["_fusion_original_scores"].append(
                        node_with_score.score
                    )
                if query_str not in node_to_provenance[node_idx]["_fusion_queries"]:
                    node_to_provenance[node_idx]["_fusion_queries"].append(query_str)
                if retriever_idx not in node_to_provenance[node_idx]["_fusion_retriever_indices"]:
                    node_to_provenance[node_idx]["_fusion_retriever_indices"].append(
                        retriever_idx
                    )

        parent: Dict[int, int] = {i: i for i in range(len(all_flat_nodes))}

        def find(u: int) -> int:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(u: int, v: int) -> None:
            parent[find(u)] = find(v)

        node_id_to_indices: Dict[str, List[int]] = {}
        text_to_indices: Dict[str, List[int]] = {}

        for idx, node_with_score in enumerate(all_flat_nodes):
            node = node_with_score.node
            if node.node_id not in node_id_to_indices:
                node_id_to_indices[node.node_id] = []
            node_id_to_indices[node.node_id].append(idx)

            if hasattr(node, "text") and node.text is not None:
                text = node.text
                if text not in text_to_indices:
                    text_to_indices[text] = []
                text_to_indices[text].append(idx)

        for indices in node_id_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        for indices in text_to_indices.values():
            if len(indices) > 1:
                for i in range(1, len(indices)):
                    union(indices[0], indices[i])

        root_to_indices: Dict[int, List[int]] = {}
        for idx in range(len(all_flat_nodes)):
            root = find(idx)
            if root not in root_to_indices:
                root_to_indices[root] = []
            root_to_indices[root].append(idx)

        result_nodes: List[NodeWithScore] = []

        for indices in root_to_indices.values():
            group_nodes = [all_flat_nodes[i] for i in indices]

            best_idx = max(
                indices,
                key=lambda i: all_flat_nodes[i].score or 0.0
            )
            best_node_with_score = all_flat_nodes[best_idx]

            final_score = max(
                (n.score or 0.0 for n in group_nodes),
                default=0.0
            )

            merged_metadata = dict(best_node_with_score.node.metadata)
            for node_with_score in group_nodes:
                for key, value in node_with_score.node.metadata.items():
                    if key not in merged_metadata:
                        merged_metadata[key] = value

            provenance: Dict = {
                "_fusion_original_scores": [],
                "_fusion_queries": [],
                "_fusion_retriever_indices": [],
            }
            for idx in indices:
                prov = node_to_provenance[idx]
                provenance["_fusion_original_scores"].extend(prov["_fusion_original_scores"])
                for q in prov["_fusion_queries"]:
                    if q not in provenance["_fusion_queries"]:
                        provenance["_fusion_queries"].append(q)
                for r in prov["_fusion_retriever_indices"]:
                    if r not in provenance["_fusion_retriever_indices"]:
                        provenance["_fusion_retriever_indices"].append(r)

            merged_metadata.update(provenance)

            if len(indices) > 1:
                merged_metadata["_fusion_dedup_count"] = len(indices)
                merged_metadata["_fusion_dedup_node_ids"] = [
                    all_flat_nodes[i].node_id for i in indices]

            new_node = best_node_with_score.node.model_copy(deep=True)
            new_node.metadata = merged_metadata

            result_nodes.append(NodeWithScore(node=new_node, score=final_score))

        return sorted(result_nodes, key=lambda x: x.score or 0.0, reverse=True)

    def _run_nested_async_queries(
        self, queries: List[QueryBundle]
    ) -> Dict[Tuple[str, int], List[NodeWithScore]]:
        tasks, task_queries = [], []
        for query in queries:
            for i, retriever in enumerate(self._retrievers):
                tasks.append(retriever.aretrieve(query))
                task_queries.append((query.query_str, i))

        task_results = run_async_tasks(tasks)

        results = {}
        for query_tuple, query_result in zip(task_queries, task_results):
            results[query_tuple] = query_result

        return results

    async def _run_async_queries(
        self, queries: List[QueryBundle]
    ) -> Dict[Tuple[str, int], List[NodeWithScore]]:
        tasks, task_queries = [], []
        for query in queries:
            for i, retriever in enumerate(self._retrievers):
                tasks.append(retriever.aretrieve(query))
                task_queries.append((query.query_str, i))

        task_results = await asyncio.gather(*tasks)

        results = {}
        for query_tuple, query_result in zip(task_queries, task_results):
            results[query_tuple] = query_result

        return results

    def _run_sync_queries(
        self, queries: List[QueryBundle]
    ) -> Dict[Tuple[str, int], List[NodeWithScore]]:
        results = {}
        for query in queries:
            for i, retriever in enumerate(self._retrievers):
                results[(query.query_str, i)] = retriever.retrieve(query)

        return results

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        queries: List[QueryBundle] = [query_bundle]
        if self.num_queries > 1:
            queries.extend(self._get_queries(query_bundle.query_str))

        if self.use_async:
            results = self._run_nested_async_queries(queries)
        else:
            results = self._run_sync_queries(queries)

        if self.mode == FUSION_MODES.RECIPROCAL_RANK:
            return self._reciprocal_rerank_fusion(results)[: self.similarity_top_k]
        elif self.mode == FUSION_MODES.RELATIVE_SCORE:
            return self._relative_score_fusion(results)[: self.similarity_top_k]
        elif self.mode == FUSION_MODES.DIST_BASED_SCORE:
            return self._relative_score_fusion(results, dist_based=True)[
                : self.similarity_top_k
            ]
        elif self.mode == FUSION_MODES.SIMPLE:
            return self._simple_fusion(results)[: self.similarity_top_k]
        else:
            raise ValueError(f"Invalid fusion mode: {self.mode}")

    async def _aretrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        queries: List[QueryBundle] = [query_bundle]
        if self.num_queries > 1:
            queries.extend(await self._aget_queries(query_bundle.query_str))

        results = await self._run_async_queries(queries)

        if self.mode == FUSION_MODES.RECIPROCAL_RANK:
            return self._reciprocal_rerank_fusion(results)[: self.similarity_top_k]
        elif self.mode == FUSION_MODES.RELATIVE_SCORE:
            return self._relative_score_fusion(results)[: self.similarity_top_k]
        elif self.mode == FUSION_MODES.DIST_BASED_SCORE:
            return self._relative_score_fusion(results, dist_based=True)[
                : self.similarity_top_k
            ]
        elif self.mode == FUSION_MODES.SIMPLE:
            return self._simple_fusion(results)[: self.similarity_top_k]
        else:
            raise ValueError(f"Invalid fusion mode: {self.mode}")
