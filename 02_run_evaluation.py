import argparse
import os

# Import dal tuo pacchetto
from tokenrag.evaluation.evaluator import run_evaluation_grid
from tokenrag.config import ALL_STOPWORDS

# python scripts/02_run_evaluation.py --datasets hotpotqa 2wikimultihopqa --lambda_weights 0.0 0.5 1.0 --tau_values 0.8 --max_samples 500 --num_workers 8

def main():
    parser = argparse.ArgumentParser(description="Valutazione del TokenRAG su vari iperparametri.")
    
    # Supporto per liste di dataset e iperparametri
    parser.add_argument("--datasets", nargs='+', required=True, help="Lista dei dataset (es. --datasets hotpotqa 2wikimultihopqa)")
    
    # Iperparametri (Accettano liste multiple per la Grid Search)
    parser.add_argument("--lambda_weights", nargs='+', type=float, default=[0.0, 0.5, 1.0], help="Pesi Lambda (es. 0.0 0.2 0.5)")
    parser.add_argument("--alpha_values", nargs='+', type=float, default=[0.3], help="Valori di Alpha per PPR")
    parser.add_argument("--tau_values", nargs='+', type=float, default=[0.8], help="Valori di Tau per il taglio dinamico")
    
    # Configurazioni generali
    parser.add_argument("--max_samples", type=int, default=1000, help="Numero massimo di campioni da valutare")
    parser.add_argument("--num_workers", type=int, default=4, help="Numero di CPU core da usare per il multiprocessing")
    parser.add_argument("--hop_docs", type=int, default=3, help="Numero di documenti per hop")
    parser.add_argument("--num_hops", type=int, default=3, help="Numero massimo di hop")
    parser.add_argument("--rep_times", type=int, default=3, help="Volte in cui ripetere le entità nella query")
    
    # Path
    parser.add_argument("--data_dir", type=str, default="DataQA", help="Cartella dei JSON di valutazione")
    parser.add_argument("--graphs_dir", type=str, default="tokens_graphs", help="Cartella dei file pickle")
    parser.add_argument("--results_dir", type=str, default="Results_23", help="Cartella di output per i risultati")

    args = parser.parse_args()

    print(f"Avvio valutazione sui dataset: {args.datasets}")
    print(f"Lambda weights: {args.lambda_weights}")
    print(f"Alpha values: {args.alpha_values}")
    
    # Creazione cartella base dei risultati se non esiste
    os.makedirs(args.results_dir, exist_ok=True)

    # Chiamata alla funzione core
    run_evaluation_grid(
        datasets=args.datasets,
        lambda_weights=args.lambda_weights,
        alpha_values=args.alpha_values,
        tau_values=args.tau_values,
        data_dir=args.data_dir,
        graphs_dir=args.graphs_dir,
        results_dir=args.results_dir,
        max_samples=args.max_samples,
        stopwords=ALL_STOPWORDS,
        num_workers=args.num_workers,
        hop_docs=args.hop_docs,
        rep_times=args.rep_times,
        num_hops=args.num_hops
    )

if __name__ == "__main__":
    main()