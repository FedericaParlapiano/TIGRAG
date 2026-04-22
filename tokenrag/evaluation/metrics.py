import requests as _requests
import hashlib
import numpy as np

def _get_ollama_embedding(query: str, model: str = "nomic-embed-text:latest") -> np.ndarray:
    url = "http://localhost:11504/api/embed"
    response = _requests.post(url, json={"model": model, "input": [query]})
    emb = response.json().get("embeddings", [])[0]
    return np.array(emb, dtype=np.float32)

def get_gold_targets(supporting_facts, data_context, sentences_per_chunk=6,
                     sentence_overlap=2, dataset_name="2wikimultihopqa", paragraphs=None):
    valid_targets_per_fact = []
    if dataset_name in ["2wikimultihopqa", "hotpotqa"]:
        stride = sentences_per_chunk - sentence_overlap
        context_map = {item[0]: item[1] for item in data_context}
        for title, sent_idx in supporting_facts:
            if title not in context_map:
                continue
            sentences = context_map[title]
            full_text = " ".join(sentences)
            clean_content = "".join(filter(str.isalnum, (title + full_text))).lower()
            doc_id = hashlib.md5(clean_content.encode("utf-8")).hexdigest()
            valid_chunks = set()
            for i in range(0, len(sentences), stride):
                if sent_idx in range(i, i + sentences_per_chunk):
                    found_chunk_idx = i // stride
                    valid_chunks.add(f"{doc_id}:::{found_chunk_idx}")
            if valid_chunks:
                valid_targets_per_fact.append(valid_chunks)
    elif dataset_name == "musique" and paragraphs is not None:
        for p in paragraphs:
            if p.get("is_supporting", False):
                title = p.get("title", "")
                text  = p.get("paragraph_text", "")
                clean_content = "".join(filter(str.isalnum, (title + text))).lower()
                doc_id = hashlib.md5(clean_content.encode("utf-8")).hexdigest()
                valid_targets_per_fact.append({doc_id})
    return valid_targets_per_fact

def recall_at_k(retrieved_chunk_ids, gold_chunk_ids, k, dataset_name="2wikimultihopqa"):
    if not gold_chunk_ids:
        return 0.0
    def extract_doc_id(cid):
        if isinstance(cid, set):
            cid = list(cid)[0] if cid else ""
        elif isinstance(cid, (list, tuple)):
            cid = cid[0] if cid else ""
        return str(cid).split(":::")[0]

    top_k_doc_ids = set(extract_doc_id(cid) for cid in retrieved_chunk_ids[:k])
    gold_doc_ids  = set(extract_doc_id(cid) for cid in gold_chunk_ids)
    hits = gold_doc_ids & top_k_doc_ids
    return len(hits) / len(gold_doc_ids) if gold_doc_ids else 0.0