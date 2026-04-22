import networkx as nx
from functools import lru_cache
from typing import Dict, List, Tuple

class PPRExpander:
    def __init__(self, graph: nx.Graph, alpha: float = 0.15, top_k: int = 30):
        self.G = graph
        self.alpha = alpha
        self.top_k = top_k

    def _personalization_vector(self, query_tokens: List[str]) -> Dict[str, float]:
        nodes_in_graph = [t for t in query_tokens if self.G.has_node(t)]
        if not nodes_in_graph:
            return {}
        weight = 1.0 / len(nodes_in_graph)
        return {t: weight for t in nodes_in_graph}

    def expand(self, query_tokens: List[str]) -> Dict[str, float]:
        # Cache basata sulla tupla ordinata dei token (hashable)
        return self._expand_cached(tuple(sorted(set(query_tokens))))

    @lru_cache(maxsize=512)
    def _expand_cached(self, query_key: tuple) -> Dict[str, float]:
        personalization = self._personalization_vector(list(query_key))
        if not personalization:
            return {}
        ppr_scores = nx.pagerank(
            self.G,
            alpha=1 - self.alpha,
            personalization=personalization,
            weight="weight",
            max_iter=200,
            tol=1e-6,
        )
        sorted_tokens = sorted(ppr_scores.items(), key=lambda x: x[1], reverse=True)
        top_tokens = sorted_tokens[: self.top_k]
        total = sum(v for _, v in top_tokens)
        if total == 0:
            return {}
        return {t: v / total for t, v in top_tokens}