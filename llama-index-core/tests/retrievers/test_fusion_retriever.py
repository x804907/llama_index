import pytest

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.llms.mock import MockLLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode


class MockRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return [NodeWithScore(node=TextNode(text="result"), score=1.0)]


class FixedNodesRetriever(BaseRetriever):
    def __init__(self, nodes):
        super().__init__()
        self._nodes = nodes

    def _retrieve(self, query_bundle: QueryBundle):
        return self._nodes

    async def _aretrieve(self, query_bundle: QueryBundle):
        return self._nodes


class EmptyRetriever(BaseRetriever):
    def _retrieve(self, query_bundle: QueryBundle):
        return []

    async def _aretrieve(self, query_bundle: QueryBundle):
        return []


@pytest.mark.asyncio
async def test_aretrieve_uses_async_query_generation():
    async_called = []

    class AsyncTrackingLLM(MockLLM):
        def complete(self, prompt: str, formatted: bool = False, **kwargs):
            raise AssertionError("sync complete() must not be called from _aretrieve")

        async def acomplete(self, prompt: str, formatted: bool = False, **kwargs):
            async_called.append(True)
            return CompletionResponse(text="q1\nq2\nq3")

    retriever = QueryFusionRetriever(
        retrievers=[MockRetriever()],
        llm=AsyncTrackingLLM(),
        num_queries=4,
    )

    await retriever.aretrieve("test query")

    assert async_called


def test_reciprocal_rerank_default_weights_preserve_relative_order():
    """测试：默认权重下相对排序保持不变。
    
    场景：
    - ret0 返回 [nodeA (rank 0), nodeB (rank 1)]
    - ret1 返回 [nodeC (rank 0)]
    
    预期：
    - 默认权重下，相对排序应该是 nodeA ≈ nodeC > nodeB
    - 因为：
      - nodeA 分数：0.5 * 1/(0+60)
      - nodeC 分数：0.5 * 1/(0+60)
      - nodeB 分数：0.5 * 1/(1+60)
    """
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=0.9)
    node_c = NodeWithScore(node=TextNode(text="C"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a, node_b])
    ret1 = FixedNodesRetriever([node_c])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
    )
    
    results = retriever.retrieve("test query")
    
    assert len(results) == 3
    
    result_texts = [r.node.text for r in results]
    
    assert "A" in result_texts[:2]
    assert "C" in result_texts[:2]
    assert result_texts[2] == "B"


def test_reciprocal_rerank_custom_weights_change_scores_and_order():
    """测试：自定义权重直接影响融合分数和排序。
    
    场景：
    - ret0 返回 [nodeA]
    - ret1 返回 [nodeB]
    
    预期：
    - 权重 [0.9, 0.1] 时：
      - nodeA 分数：0.9 * 1/60
      - nodeB 分数：0.1 * 1/60
      - 排序：A > B
    - 权重 [0.1, 0.9] 时：
      - nodeA 分数：0.1 * 1/60
      - nodeB 分数：0.9 * 1/60
      - 排序：B > A
    """
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a])
    ret1 = FixedNodesRetriever([node_b])
    
    retriever_high_a = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.9, 0.1],
    )
    
    results_high_a = retriever_high_a.retrieve("test query")
    assert len(results_high_a) == 2
    assert results_high_a[0].node.text == "A"
    assert results_high_a[1].node.text == "B"
    assert results_high_a[0].score > results_high_a[1].score
    
    retriever_high_b = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results_high_b = retriever_high_b.retrieve("test query")
    assert len(results_high_b) == 2
    assert results_high_b[0].node.text == "B"
    assert results_high_b[1].node.text == "A"
    assert results_high_b[0].score > results_high_b[1].score


def test_reciprocal_rerank_high_weight_retriever_ranks_higher():
    """测试：高权重 retriever 的结果排名显著提高。
    
    场景：
    - ret0 返回 [nodeA (rank 0), nodeB (rank 1)]
    - ret1 返回 [nodeC (rank 0)]
    
    权重 [0.1, 0.9] 时：
    - nodeA 分数：0.1 * 1/60 ≈ 0.001667
    - nodeC 分数：0.9 * 1/60 = 0.015
    - nodeB 分数：0.1 * 1/61 ≈ 0.001639
    
    预期排序：C > A > B
    """
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=0.9)
    node_c = NodeWithScore(node=TextNode(text="C"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a, node_b])
    ret1 = FixedNodesRetriever([node_c])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results = retriever.retrieve("test query")
    assert len(results) == 3
    
    assert results[0].node.text == "C"
    assert results[1].node.text == "A"
    assert results[2].node.text == "B"
    
    assert results[0].score > results[1].score
    assert results[1].score > results[2].score


def test_reciprocal_rerank_duplicate_nodes_merged_correctly():
    """测试：重复节点（被多个 retriever 返回）的分数正确合并。
    
    场景：
    - ret0 返回 [nodeA (rank 0)]
    - ret1 返回 [nodeA (rank 0)]
    - 权重 [0.6, 0.4]
    
    预期：
    - nodeA 分数：0.6 * 1/60 + 0.4 * 1/60 = 1.0 * 1/60
    """
    shared_node = TextNode(text="A")
    node_a1 = NodeWithScore(node=shared_node, score=1.0)
    node_a2 = NodeWithScore(node=shared_node, score=1.0)
    
    ret0 = FixedNodesRetriever([node_a1])
    ret1 = FixedNodesRetriever([node_a2])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.6, 0.4],
    )
    
    results = retriever.retrieve("test query")
    
    assert len(results) == 1
    assert results[0].node.text == "A"
    
    expected_score = (0.6 + 0.4) * (1.0 / 60.0)
    assert abs(results[0].score - expected_score) < 1e-10


def test_reciprocal_rerank_empty_results_handled():
    """测试：空结果被正确处理。
    
    场景：
    - ret0 返回 []（空）
    - ret1 返回 [nodeB]
    - 权重 [0.5, 0.5]
    
    预期：只返回 nodeB
    """
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = EmptyRetriever()
    ret1 = FixedNodesRetriever([node_b])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.5, 0.5],
    )
    
    results = retriever.retrieve("test query")
    
    assert len(results) == 1
    assert results[0].node.text == "B"


def test_reciprocal_rerank_sync_path_weights_effective():
    """测试：同步路径下权重有效。"""
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a])
    ret1 = FixedNodesRetriever([node_b])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results = retriever.retrieve("test query")
    
    assert results[0].node.text == "B"
    assert results[1].node.text == "A"


@pytest.mark.asyncio
async def test_reciprocal_rerank_async_path_weights_effective():
    """测试：异步路径下权重有效。"""
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a])
    ret1 = FixedNodesRetriever([node_b])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results = await retriever.aretrieve("test query")
    
    assert results[0].node.text == "B"
    assert results[1].node.text == "A"
