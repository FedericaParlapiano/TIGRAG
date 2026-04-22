import argparse
import os
import pickle

# Import dal tuo pacchetto
from tokenrag.graph_builder import build_graph
from tokenrag.embeddings import precompute_ollama_embeddings, precompute_sentence_transformers_embeddings

# python scripts/01_build_graph.py --dataset hotpotqa --chunk_size 6 --overlap 2

def main():
    parser = argparse.ArgumentParser(description="Costruzione del TokenGraph e calcolo degli embedding per RAG.")
    
    # Argomenti principali
    parser.add_argument("--dataset", type=str, required=True, help="Nome del dataset (es. hotpotqa, 2wikimultihopqa)")
    parser.add_argument("--data_dir", type=str, default="DataQA", help="Cartella contenente i JSON dei dataset")
    parser.add_argument("--out_dir", type=str, default="tokens_graphs", help="Cartella di destinazione per i file pickle")
    
    # Iperparametri del grafo
    parser.add_argument("--chunk_size", type=int, default=6, help="Numero di frasi per chunk")
    parser.add_argument("--overlap", type=int, default=2, help="Overlap di frasi tra chunk")
    parser.add_argument("--max_tokens", type=int, default=256, help="Limite massimo di token per frase")
    
    # Embedding
    parser.add_argument("--skip_ollama", action="store_true", help="Salta il calcolo degli embedding Ollama (Nomic)")
    parser.add_argument("--skip_st", action="store_true", help="Salta il calcolo degli embedding SentenceTransformers (MiniLM)")

    args = parser.parse_args()

    # Creazione cartella di output se non esiste
    os.makedirs(args.out_dir, exist_ok=True)
    
    json_path = os.path.join(args.data_dir, f"{args.dataset}_corpus.json")
    
    if not os.path.exists(json_path):
        print(f"ERRORE: Il file {json_path} non esiste.")
        return

    print(f"\n--- INIZIO COSTRUZIONE GRAFO PER: {args.dataset} ---")
    
    # 1. Costruzione del Grafo
    graph, chunk_registry, chunk_embeddings, chunk_tokens_registry, phraser = build_graph(
        json_path=json_path,
        sentences_per_chunk=args.chunk_size,
        sentence_overlap=args.overlap,
        max_tokens_per_sent=args.max_tokens
    )
    
    # 2. Calcolo Embedding Documentali
    if not args.skip_ollama:
        print("\nCalcolo embedding con Ollama (Nomic)...")
        nomic_embeddings = precompute_ollama_embeddings(chunk_registry, batch_size=100)
        nomic_path = os.path.join(args.out_dir, f"chunk_embeddings_nomic_{args.dataset}_nophraser.pickle")
        with open(nomic_path, 'wb') as f:
            pickle.dump(nomic_embeddings, f)
            
    # if not args.skip_st:
    #     print("\nCalcolo embedding con SentenceTransformers (MiniLM)...")
    #     minilm_embeddings = precompute_sentence_transformers_embeddings(chunk_registry, batch_size=128)
    #     minilm_path = os.path.join(args.out_dir, f"chunk_embeddings_all_minilm_{args.dataset}.pickle")
    #     with open(minilm_path, 'wb') as f:
    #         pickle.dump(minilm_embeddings, f)

    # 3. Salvataggio componenti Core
    print("\nSalvataggio del grafo e dei registri su disco...")
    
    core_files = {
        "chunk_registry": chunk_registry,
        "chunk_tokens_registry": chunk_tokens_registry,
        "graph": graph,
        "phraser": phraser
    }
    
    for name, data in core_files.items():
        file_path = os.path.join(args.out_dir, f"{name}_{args.dataset}_nophraser.pickle")
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
            
    print(f"\nOperazione completata! Tutti i file sono in: {args.out_dir}/")

if __name__ == "__main__":
    main()