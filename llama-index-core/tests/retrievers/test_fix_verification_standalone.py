import sys
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class MockTextNode:
    text: str
    _hash: str = ""
    
    @property
    def hash(self):
        if self._hash:
            return self._hash
        return hash(self.text)


@dataclass
class MockNodeWithScore:
    node: MockTextNode
    score: float = 0.0


def original_reciprocal_rerank_fusion(
    results: Dict[Tuple[str, int], List[MockNodeWithScore]]
) -> List[MockNodeWithScore]:
    """原始的 RRF 实现（没有使用 weights）"""
    k = 60.0
    fused_scores = {}
    hash_to_node = {}

    for nodes_with_scores in results.values():
        for rank, node_with_score in enumerate(
            sorted(nodes_with_scores, key=lambda x: x.score or 0.0, reverse=True)
        ):
            hash_val = node_with_score.node.hash
            hash_to_node[hash_val] = node_with_score
            if hash_val not in fused_scores:
                fused_scores[hash_val] = 0.0
            fused_scores[hash_val] += 1.0 / (rank + k)

    reranked_results = dict(
        sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    )

    reranked_nodes: List[MockNodeWithScore] = []
    for hash_val, score in reranked_results.items():
        reranked_nodes.append(hash_to_node[hash_val])
        reranked_nodes[-1].score = score

    return reranked_nodes


def fixed_reciprocal_rerank_fusion(
    results: Dict[Tuple[str, int], List[MockNodeWithScore]],
    retriever_weights: List[float]
) -> List[MockNodeWithScore]:
    """修复后的 RRF 实现（使用 weights）"""
    k = 60.0
    fused_scores = {}
    hash_to_node = {}

    for (query_str, retriever_idx), nodes_with_scores in results.items():
        retriever_weight = retriever_weights[retriever_idx]
        for rank, node_with_score in enumerate(
            sorted(nodes_with_scores, key=lambda x: x.score or 0.0, reverse=True)
        ):
            hash_val = node_with_score.node.hash
            hash_to_node[hash_val] = node_with_score
            if hash_val not in fused_scores:
                fused_scores[hash_val] = 0.0
            fused_scores[hash_val] += retriever_weight * (1.0 / (rank + k))

    reranked_results = dict(
        sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
    )

    reranked_nodes: List[MockNodeWithScore] = []
    for hash_val, score in reranked_results.items():
        reranked_nodes.append(hash_to_node[hash_val])
        reranked_nodes[-1].score = score

    return reranked_nodes


def test_default_weights_preserve_relative_order():
    """测试 1：默认权重不破坏相对排序"""
    print("=" * 60)
    print("测试 1：默认权重不破坏相对排序")
    print("=" * 60)
    
    node_a = MockNodeWithScore(node=MockTextNode(text="A", _hash="A"), score=1.0)
    node_b = MockNodeWithScore(node=MockTextNode(text="B", _hash="B"), score=0.9)
    node_c = MockNodeWithScore(node=MockTextNode(text="C", _hash="C"), score=1.0)
    node_d = MockNodeWithScore(node=MockTextNode(text="D", _hash="D"), score=0.9)
    
    results = {
        ("query", 0): [node_a, node_b],
        ("query", 1): [node_c, node_d],
    }
    
    original_results = original_reciprocal_rerank_fusion(results)
    original_order = [n.node.text for n in original_results]
    original_scores = [n.score for n in original_results]
    
    print(f"原始实现 - 排序: {original_order}")
    print(f"原始实现 - 分数: {original_scores}")
    
    default_weights = [0.5, 0.5]
    fixed_results = fixed_reciprocal_rerank_fusion(results, default_weights)
    fixed_order = [n.node.text for n in fixed_results]
    fixed_scores = [n.score for n in fixed_results]
    
    print(f"修复后实现（默认权重）- 排序: {fixed_order}")
    print(f"修复后实现（默认权重）- 分数: {fixed_scores}")
    
    assert original_order == fixed_order, f"相对排序应该保持不变！原始: {original_order}, 修复后: {fixed_order}"
    
    print("[PASS] 测试 1 通过：相对排序保持不变")
    print()


def test_custom_weights_change_order():
    """测试 2：自定义权重会改变排序"""
    print("=" * 60)
    print("测试 2：自定义权重会改变排序")
    print("=" * 60)
    
    node_a = MockNodeWithScore(node=MockTextNode(text="A", _hash="A"), score=1.0)
    node_b = MockNodeWithScore(node=MockTextNode(text="B", _hash="B"), score=1.0)
    
    results = {
        ("query", 0): [node_a],
        ("query", 1): [node_b],
    }
    
    original_results = original_reciprocal_rerank_fusion(results)
    original_order = [n.node.text for n in original_results]
    print(f"原始实现 - 排序: {original_order}")
    
    weights_1 = [0.9, 0.1]
    fixed_results_1 = fixed_reciprocal_rerank_fusion(results, weights_1)
    fixed_order_1 = [n.node.text for n in fixed_results_1]
    fixed_scores_1 = [n.score for n in fixed_results_1]
    print(f"修复后实现（权重 [0.9, 0.1]）- 排序: {fixed_order_1}")
    print(f"修复后实现（权重 [0.9, 0.1]）- 分数: {fixed_scores_1}")
    
    assert fixed_order_1 == ["A", "B"], f"权重 [0.9, 0.1] 时，A 应该排在前面！实际: {fixed_order_1}"
    
    weights_2 = [0.1, 0.9]
    fixed_results_2 = fixed_reciprocal_rerank_fusion(results, weights_2)
    fixed_order_2 = [n.node.text for n in fixed_results_2]
    fixed_scores_2 = [n.score for n in fixed_results_2]
    print(f"修复后实现（权重 [0.1, 0.9]）- 排序: {fixed_order_2}")
    print(f"修复后实现（权重 [0.1, 0.9]）- 分数: {fixed_scores_2}")
    
    assert fixed_order_2 == ["B", "A"], f"权重 [0.1, 0.9] 时，B 应该排在前面！实际: {fixed_order_2}"
    
    print("[PASS] 测试 2 通过：自定义权重改变了排序")
    print()


def test_high_weight_retriever_ranks_higher():
    """测试 3：高权重 retriever 的结果排名提高"""
    print("=" * 60)
    print("测试 3：高权重 retriever 的结果排名提高")
    print("=" * 60)
    
    node_a = MockNodeWithScore(node=MockTextNode(text="A", _hash="A"), score=1.0)
    node_b = MockNodeWithScore(node=MockTextNode(text="B", _hash="B"), score=0.9)
    node_c = MockNodeWithScore(node=MockTextNode(text="C", _hash="C"), score=1.0)
    
    results = {
        ("query", 0): [node_a, node_b],
        ("query", 1): [node_c],
    }
    
    default_weights = [0.5, 0.5]
    default_results = fixed_reciprocal_rerank_fusion(results, default_weights)
    default_order = [n.node.text for n in default_results]
    default_scores = [n.score for n in default_results]
    print(f"默认权重 [0.5, 0.5] - 排序: {default_order}")
    print(f"默认权重 [0.5, 0.5] - 分数: {default_scores}")
    
    high_weight_for_c = [0.1, 0.9]
    high_weight_results = fixed_reciprocal_rerank_fusion(results, high_weight_for_c)
    high_weight_order = [n.node.text for n in high_weight_results]
    high_weight_scores = [n.score for n in high_weight_results]
    print(f"高权重给 C [0.1, 0.9] - 排序: {high_weight_order}")
    print(f"高权重给 C [0.1, 0.9] - 分数: {high_weight_scores}")
    
    assert high_weight_order[0] == "C", f"C 应该排在第一位！实际: {high_weight_order}"
    
    print("[PASS] 测试 3 通过：高权重 retriever 的结果排名提高")
    print()


def main():
    print("=" * 60)
    print("验证 _reciprocal_rerank_fusion 修复")
    print("=" * 60)
    print()
    
    try:
        test_default_weights_preserve_relative_order()
        test_custom_weights_change_order()
        test_high_weight_retriever_ranks_higher()
        
        print("=" * 60)
        print("[PASS] 所有测试通过！")
        print("=" * 60)
        return True
    except AssertionError as e:
        print(f"[FAIL] 测试失败: {e}")
        return False
    except Exception as e:
        print(f"[ERROR] 发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
