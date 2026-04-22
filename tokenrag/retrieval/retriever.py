from functools import lru_cache
from typing import Dict, List
import numpy as np
import networkx as nx
from numpy.linalg import norm

from tokenrag.retrieval.bm25 import BM25Index
from tokenrag.retrieval.ppr import PPRExpander
from tokenrag.nlp_utils import tokenize_text
from tokenrag.embeddings import _get_ollama_embedding

def cosine_similarity(vec1: np.ndarray, vec_matrix: np.ndarray) -> np.ndarray:
    dot_product = np.dot(vec_matrix, vec1)
    norm_vec1 = norm(vec1)
    norm_matrix = norm(vec_matrix, axis=1)
    denominator = norm_vec1 * norm_matrix
    denominator[denominator == 0] = 1e-10
    return dot_product / denominator

class PPRBm25Retriever:
    def __init__(
        self,
        graph: nx.Graph,
        chunk_registry: Dict[str, str],
        chunk_tokens_registry: Dict[str, List[str]],
        chunk_embeddings_nomic,
        stopwords: set,
        phraser=None,
        alpha: float = 0.15,
        top_k_ppr: int = 30,
        tau_value: float = 0.5,
        lambda_weight: float = 0.5,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        rep_times: int = 3,
        
    ):
        self.chunk_registry = chunk_registry
        self.chunk_embeddings_nomic = chunk_embeddings_nomic
        self.stopwords = stopwords
        self.phraser = phraser
        self.lambda_weight = lambda_weight
        self.tau_value = tau_value
        self.rep_times = rep_times

        self.bm25 = BM25Index(k1=bm25_k1, b=bm25_b)
        self.bm25.build(chunk_tokens_registry)

        self._token_to_chunks: Dict[str, set] = {}
        for cid, tokens in chunk_tokens_registry.items():
            for t in set(tokens):
                self._token_to_chunks.setdefault(t, set()).add(cid)

        self.ppr = PPRExpander(graph, alpha=alpha, top_k=top_k_ppr)

    def _retrieve_candidate_chunks(self, query_tokens, expanded_tokens) -> set:
        candidates = set()
        for t in query_tokens:
            candidates.update(self._token_to_chunks.get(t, set()))
        for t in expanded_tokens:
            candidates.update(self._token_to_chunks.get(t, set()))
        return candidates

    def _retrieve_single_hop(self, query, nomic_queries=None, top_n=10, rerank_pool=100):
        from requests import post as rpost  # import locale per uso in worker

        query_tokens = tokenize_text(query, self.stopwords, self.phraser)
        if not query_tokens:
            return []

        expanded_tokens = self.ppr.expand(query_tokens)
        candidate_ids = self._retrieve_candidate_chunks(query_tokens, expanded_tokens)
        if not candidate_ids:
            return []

        cid_list = list(candidate_ids)

        bm25_scores = self.bm25.score_batch(query_tokens, cid_list)

        expanded_scores = np.zeros(len(cid_list), dtype=np.float64)
        cid_index = {cid: i for i, cid in enumerate(cid_list)}
        for t, ppr_weight in expanded_tokens.items():
            for cid in self._token_to_chunks.get(t, set()):
                if cid in cid_index:
                    expanded_scores[cid_index[cid]] += ppr_weight * self.bm25.bm25_term(t, cid)

        lw = self.lambda_weight
        final_scores = lw * bm25_scores + (1 - lw) * expanded_scores

        order = np.argsort(final_scores)[::-1]
        sorted_scores = final_scores[order]
        sorted_cids = [cid_list[i] for i in order]

        total_score = sorted_scores.sum()
        if total_score > 0:
            cumsum = np.cumsum(sorted_scores)
            cutoff_idx = int(np.searchsorted(cumsum, total_score * self.tau_value)) + 1
        else:
            cutoff_idx = len(sorted_cids)

        dynamic_pool_size = max(top_n, min(cutoff_idx, 3000))
        pool_cids = sorted_cids[:dynamic_pool_size]
        pool_scores = sorted_scores[:dynamic_pool_size]

        if not pool_cids:
            return []

        if self.chunk_embeddings_nomic is not None:
            try:
                queries_to_embed = nomic_queries if nomic_queries else [query]
                query_embs = [_get_ollama_embedding(q) for q in queries_to_embed]

                chunk_embs, valid_cids, valid_texts = [], [], []
                for cid in pool_cids:
                    if cid in self.chunk_embeddings_nomic:
                        chunk_embs.append(self.chunk_embeddings_nomic[cid])
                        valid_cids.append(cid)
                        valid_texts.append(self.chunk_registry.get(cid, ""))

                if chunk_embs:
                    chunk_embs_matrix = np.array(chunk_embs)
                    max_sim_scores = np.zeros(len(valid_cids))
                    for q_emb in query_embs:
                        sim_scores = cosine_similarity(q_emb, chunk_embs_matrix)
                        max_sim_scores = np.maximum(max_sim_scores, sim_scores)

                    reranked = list(zip(valid_cids, max_sim_scores.tolist(), valid_texts))
                    reranked.sort(key=lambda x: x[1], reverse=True)
                    return reranked[:top_n]

            except Exception as e:
                print(f"Errore nel re-ranking Nomic, fallback su PPR-BM25: {e}")

        return [
            (cid, float(score), self.chunk_registry.get(cid, ""))
            for cid, score in zip(pool_cids[:top_n], pool_scores[:top_n])
        ]

    def retrieve(self, query, top_n=10, rerank_pool=150, hop_docs=3, max_hops=3):
        import spacy
        nlp = spacy.load("en_core_web_sm")
    
        def extract_entities(results, num_docs):
            """Estrae entità NER dai top `num_docs` risultati."""
            top_texts = " ".join([text for _, _, text in results[:num_docs]])
            doc = nlp(top_texts)
            return set([
                ent.text for ent in doc.ents
                if ent.label_ in ['PERSON', 'ORG', 'GPE', 'WORK_OF_ART']
            ])
    
        def build_query_and_nomic(base_query, entities, rep_times):
            """Costruisce la query espansa e la lista di query Nomic."""
            entity_string = " ".join(entities)
            expanded_query = base_query + " " + (entity_string + " ") * rep_times
            nomic_queries = [f"{base_query} {ent}" for ent in entities]
            return expanded_query, nomic_queries
    
        def merge_results(*result_lists):
            """Unisce più liste di risultati tenendo lo score massimo per chunk."""
            merged = {}
            for results in result_lists:
                for cid, score, text in results:
                    if cid in merged:
                        merged[cid] = (cid, max(merged[cid][1], score), text)
                    else:
                        merged[cid] = (cid, score, text)
            return sorted(merged.values(), key=lambda x: x[1], reverse=True)
    
        # ── HOP 1 ──────────────────────────────────────────────────────────────
        hop1_results = self._retrieve_single_hop(query, top_n=20, rerank_pool=rerank_pool)
        
        # Se non ci sono risultati o è richiesto solo 1 hop, ci fermiamo qui
        if not hop1_results or max_hops <= 1:
            return hop1_results[:top_n]
    
        entities_hop1 = extract_entities(hop1_results, hop_docs)
        if not entities_hop1:
            return hop1_results[:top_n]
    
        # ── HOP 2 ──────────────────────────────────────────────────────────────
        expanded_query_2, nomic_queries_2 = build_query_and_nomic(query, entities_hop1, self.rep_times)
        hop2_results = self._retrieve_single_hop(
            query=expanded_query_2,
            nomic_queries=nomic_queries_2,
            top_n=20,
            rerank_pool=rerank_pool,
        )
    
        if max_hops <= 2:
            return merge_results(hop1_results, hop2_results)[:top_n]
    
        entities_hop2 = extract_entities(hop2_results, hop_docs) - entities_hop1
        if not entities_hop2:
            # Nessuna entità nuova: il 3° hop non aggiunge valore
            return merge_results(hop1_results, hop2_results)[:top_n]
    
        # ── HOP 3 ──────────────────────────────────────────────────────────────
        all_entities = entities_hop1 | entities_hop2
        expanded_query_3, nomic_queries_3 = build_query_and_nomic(query, all_entities, self.rep_times)
        hop3_results = self._retrieve_single_hop(
            query=expanded_query_3,
            nomic_queries=nomic_queries_3,
            top_n=20,
            rerank_pool=rerank_pool,
        )
    
        # ── MERGE FINALE ───────────────────────────────────────────────────────
        return merge_results(hop1_results, hop2_results, hop3_results)[:top_n]
