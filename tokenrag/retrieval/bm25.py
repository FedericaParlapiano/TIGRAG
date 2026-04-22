import math
import numpy as np
from typing import Dict, List

class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunk_ids: List[str] = []
        self.tf: Dict[str, Dict[str, float]] = {}
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.chunk_lengths: Dict[str, int] = {}
        self.avgdl: float = 0.0
        self.N: int = 0
        self._inverted: Dict[str, set] = {}

    def build(self, chunk_tokens_registry: Dict[str, List[str]]) -> None:
        self.chunk_ids = list(chunk_tokens_registry.keys())
        self.N = len(self.chunk_ids)
        total_length = 0

        for cid, tokens in chunk_tokens_registry.items():
            self.chunk_lengths[cid] = len(tokens)
            total_length += len(tokens)
            tf_c: Dict[str, float] = {}
            for t in tokens:
                tf_c[t] = tf_c.get(t, 0) + 1
            self.tf[cid] = tf_c
            for t in set(tokens):
                self.df[t] = self.df.get(t, 0) + 1
                self._inverted.setdefault(t, set()).add(cid)

        self.avgdl = total_length / self.N if self.N > 0 else 1.0
        for t, df_t in self.df.items():
            self.idf[t] = math.log((self.N - df_t + 0.5) / (df_t + 0.5) + 1)

    def bm25_term(self, token: str, chunk_id: str) -> float:
        if token not in self.idf:
            return 0.0
        tf_tc = self.tf.get(chunk_id, {}).get(token, 0)
        if tf_tc == 0:
            return 0.0
        idf = self.idf[token]
        length_c = self.chunk_lengths.get(chunk_id, 0)
        norm_ = tf_tc + self.k1 * (1 - self.b + self.b * (length_c / self.avgdl))
        return idf * (tf_tc * (self.k1 + 1)) / norm_

    def score(self, query_tokens: List[str], chunk_id: str) -> float:
        return sum(self.bm25_term(t, chunk_id) for t in query_tokens)

    def score_batch(self, query_tokens: List[str], chunk_ids: List[str]) -> np.ndarray:
        scores = np.zeros(len(chunk_ids), dtype=np.float64)
        cid_index = {cid: i for i, cid in enumerate(chunk_ids)}

        for t in query_tokens:
            if t not in self.idf:
                continue
            idf_t = self.idf[t]
            k1, b, avgdl = self.k1, self.b, self.avgdl
            for cid in self._inverted.get(t, set()):
                if cid not in cid_index:
                    continue
                tf_tc = self.tf[cid].get(t, 0)
                if tf_tc == 0:
                    continue
                length_c = self.chunk_lengths[cid]
                norm_ = tf_tc + k1 * (1 - b + b * (length_c / avgdl))
                scores[cid_index[cid]] += idf_t * (tf_tc * (k1 + 1)) / norm_

        return scores

