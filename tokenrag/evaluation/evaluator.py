import os
import json
import time
import pickle
from typing import List, Dict, Optional, Any
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# Import interni al tuo pacchetto
from tokenrag.evaluation.metrics import get_gold_targets, recall_at_k
from tokenrag.retrieval.retriever import PPRBm25Retriever
from tokenrag.nlp_utils import tokenize_text

def _process_sample(args: tuple) -> dict:
    """
    Worker function eseguita in un processo separato.
    """
    sample, retriever_state, sentences_per_chunk, sentence_overlap, dataset_name, top_n, ks, hop_docs = args
    retriever = retriever_state

    question  = sample.get("question", "")
    sample_id = sample.get("_id", sample.get("id", ""))
    gold_answer = sample.get("answer", "")

    # Calcolo dei target gold usando la funzione dal modulo metrics
    gold_targets = get_gold_targets(
        supporting_facts=sample.get("supporting_facts", []),
        data_context=sample.get("context", []),
        sentences_per_chunk=sentences_per_chunk,
        sentence_overlap=sentence_overlap,
        dataset_name=dataset_name,
        paragraphs=sample.get("paragraphs", []),
    )

    # Retrieval
    retrieved = retriever.retrieve(query=question, top_n=top_n, hop_docs=hop_docs)
    retrieved_chunk_ids = [r[0] for r in retrieved]

    # Calcolo Recall@K
    recall_at_k_sample = {
        f"R@{k}": recall_at_k(retrieved_chunk_ids, gold_targets, k, dataset_name)
        for k in ks
    }

    retrieved_titles = [
        f"DOC_ID: {cid.split(':::')[0]} | TITLE: {text.split(chr(10))[0]}\n{text}"
        for cid, score, text in retrieved
    ]

    return {
        "id": sample_id,
        "question": question,
        "gold_answer": gold_answer,
        "gold_targets": [list(s) for s in gold_targets],
        "recall_at_k": recall_at_k_sample,
        "retrieved_chunk_ids": retrieved_chunk_ids,
        "retrieved_titles": retrieved_titles,
    }


def evaluate(
    retriever: PPRBm25Retriever,
    dataset_path: str,
    dataset_name: str,
    sentences_per_chunk: int = 6,
    sentence_overlap: int = 2,
    top_n: int = 10,
    ks: List[int] = [1, 2, 5, 10, 15, 20],
    output_path: str = "retrieval_results.json",
    max_samples: Optional[int] = None,
    num_workers: int = 4,
    hop_docs: int = 3
) -> dict:
    """
    Esegue la valutazione del retriever su un dataset, parallelizzando su più core.
    """
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if max_samples:
        dataset = dataset[:max_samples]

    # Prepara gli argomenti per ogni worker
    tasks = [
        (sample, retriever, sentences_per_chunk, sentence_overlap, dataset_name, top_n, ks, hop_docs)
        for sample in dataset
    ]

    results_per_sample = []
    recall_accum = defaultdict(float)

    start_time = time.time()

    # Esecuzione in parallelo
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_process_sample, t): t for t in tasks}
        for future in tqdm(as_completed(futures), total=len(tasks), desc=f"Valutazione ({dataset_name})"):
            result = future.result()
            results_per_sample.append(result)
            for k in ks:
                recall_accum[k] += result["recall_at_k"][f"R@{k}"]
                
    total_time = start_time - time.time()    

    n = len(dataset)
    summary = {
        "num_samples": n,
        "top_n_retrieved": top_n,
        "retrieval_recall": {
            f"R@{k}": round(recall_accum[k] / n, 4) for k in ks
        },
        "total_time": total_time,
        "average_time": total_time / n if n > 0 else 0
    }
    
    output = {"summary": summary, "results": results_per_sample}

    # Salvataggio
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 50}")
    print(f"Valutazione completata su {n} campioni")
    for k in ks:
        print(f"  R@{k:<3} = {summary['retrieval_recall'][f'R@{k}']:.4f}")
    print(f"Risultati salvati in: {output_path}")
    print(f"{'=' * 50}\n")
    
    return output


def run_evaluation_grid(
    datasets: List[str], 
    lambda_weights: List[float], 
    alpha_values: List[float], 
    tau_values: List[float], 
    data_dir: str = "DataQA",
    graphs_dir: str = "tokens_graphs",
    results_dir: str = "results",
    max_samples: int = 1000,
    stopwords: Optional[set] = None, 
    num_workers: int = 4, 
    hop_docs: int = 3, 
    rep_times: int = 3,
    num_hops: int = 3
) -> None:
    """
    Carica i dati (grafo, embedding, ecc.) una sola volta per dataset e itera 
    sugli iperparametri per lanciare la valutazione.
    """
    for dataset in datasets:
        # Costruzione dei path
        chunk_registry_path         = os.path.join(graphs_dir, f"chunk_registry_{dataset}_nophraser.pickle")
        chunk_tokens_registry_path  = os.path.join(graphs_dir, f"chunk_tokens_registry_{dataset}_nophraser.pickle")
        graph_path                  = os.path.join(graphs_dir, f"graph_{dataset}_nophraser.pickle")
        phraser_path                = os.path.join(graphs_dir, f"phraser_{dataset}_nophraser.pickle")
        chunk_embeddings_nomic_path = os.path.join(graphs_dir, f"chunk_embeddings_nomic_{dataset}_nophraser.pickle")

        print(f"Caricamento dati in memoria per {dataset}...")
        with open(graph_path, "rb") as f:
            G = pickle.load(f)
        with open(chunk_registry_path, "rb") as f:
            chunk_registry = pickle.load(f)
        with open(chunk_tokens_registry_path, "rb") as f:
            chunk_tokens_registry = pickle.load(f)
        with open(chunk_embeddings_nomic_path, "rb") as f:
            chunk_embeddings_nomic = pickle.load(f)
        with open(phraser_path, "rb") as f:
            phraser = pickle.load(f)
            
        # Ricerca a griglia (Grid Search) sugli iperparametri
        for alpha_value in alpha_values:
            for lambda_weight in lambda_weights:
                for tau_value in tau_values:
                    print(f" Costruzione retriever -> Lambda: {lambda_weight} | Alpha: {alpha_value} | Tau: {tau_value}")
                    
                    retriever = PPRBm25Retriever(
                        graph=G,
                        chunk_registry=chunk_registry,
                        chunk_tokens_registry=chunk_tokens_registry,
                        chunk_embeddings_nomic=chunk_embeddings_nomic,
                        stopwords=stopwords,
                        phraser=phraser,
                        alpha=alpha_value,
                        top_k_ppr=100,
                        tau_value=tau_value,
                        lambda_weight=lambda_weight,
                        rep_times=rep_times
                    )
        
                    out_filename = f"{dataset}_{max_samples}_perc0_5_sentences6_21.json"
                    out_folder = os.path.join(
                        results_dir, 
                        f"lambda{lambda_weight}_alpha{alpha_value}_topkppr{tau_value}_hopdocs{hop_docs}_reptimes{rep_times}_numhops{num_hops}"
                    )
                    out_path = os.path.join(out_folder, out_filename)
                    
                    evaluate(
                        retriever=retriever,
                        dataset_path=os.path.join(data_dir, f"{dataset}.json"),
                        dataset_name=dataset,
                        top_n=20,
                        output_path=out_path,
                        max_samples=max_samples,
                        num_workers=num_workers,
                        hop_docs=hop_docs
                    )