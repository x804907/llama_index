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
    """测试默认权重不破坏相对排序。
    
    场景：2 个 retrievers，各返回不同节点
    - ret0 返回 [nodeA (score=1.0), nodeB (score=0.9)]
    - ret1 返回 [nodeC (score=1.0), nodeD (score=0.9)]
    
    预期：相对排序应该是 nodeA ≈ nodeC > nodeB ≈ nodeD
    （因为它们的排名相同，权重相同）
    """
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=0.9)
    node_c = NodeWithScore(node=TextNode(text="C"), score=1.0)
    node_d = NodeWithScore(node=TextNode(text="D"), score=0.9)
    
    ret0 = FixedNodesRetriever([node_a, node_b])
    ret1 = FixedNodesRetriever([node_c, node_d])
    
    retriever = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
    )
    
    results = retriever.retrieve("test query")
    
    assert len(results) == 4
    
    result_texts = [r.node.text for r in results]
    
    assert "A" in result_texts[:2]
    assert "C" in result_texts[:2]
    
    assert "B" in result_texts[2:]
    assert "D" in result_texts[2:]


def test_reciprocal_rerank_custom_weights_change_order():
    """测试自定义权重会改变排序。
    
    场景：2 个 retrievers，各返回不同节点
    - ret0 返回 [nodeA]
    - ret1 返回 [nodeB]
    
    预期：
    - 权重 [0.9, 0.1] 时，nodeA > nodeB
    - 权重 [0.1, 0.9] 时，nodeB > nodeA
    """
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a])
    ret1 = FixedNodesRetriever([node_b])
    
    retriever1 = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.9, 0.1],
    )
    
    results1 = retriever1.retrieve("test query")
    assert len(results1) == 2
    assert results1[0].node.text == "A"
    assert results1[1].node.text == "B"
    
    retriever2 = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results2 = retriever2.retrieve("test query")
    assert len(results2) == 2
    assert results2[0].node.text == "B"
    assert results2[1].node.text == "A"


def test_reciprocal_rerank_high_weight_retriever_ranks_higher():
    """测试高权重 retriever 的结果排名提高。
    
    场景：2 个 retrievers，各返回不同节点
    - ret0 返回 [nodeA (排名 0), nodeB (排名 1)]
    - ret1 返回 [nodeC (排名 0)]
    
    权重 [0.1, 0.9] 时：
    - nodeA 分数：0.1 * 1/60 ≈ 0.001667
    - nodeC 分数：0.9 * 1/60 = 0.015
    - nodeB 分数：0.1 * 1/61 ≈ 0.001639
    - 排序：C > A > B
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


@pytest.mark.asyncio
async def test_reciprocal_rerank_async_path_with_weights():
    """测试异步路径也支持 weights。"""
    node_a = NodeWithScore(node=TextNode(text="A"), score=1.0)
    node_b = NodeWithScore(node=TextNode(text="B"), score=1.0)
    
    ret0 = FixedNodesRetriever([node_a])
    ret1 = FixedNodesRetriever([node_b])
    
    retriever_with_weights = QueryFusionRetriever(
        retrievers=[ret0, ret1],
        mode="reciprocal_rerank",
        num_queries=1,
        use_async=False,
        retriever_weights=[0.1, 0.9],
    )
    
    results_with_weights = await retriever_with_weights.aretrieve("test query")
    assert len(results_with_weights) == 2
    assert results_with_weights[0].node.text == "B"
    assert results_with_weights[1].node.text == "A"
