import requests
import numpy as np
from tqdm import tqdm
from typing import Dict, List

def precompute_ollama_embeddings(chunk_registry: dict, batch_size: int = 100, model: str = "nomic-embed-text:latest", port: int = 11502):
    """
    Calcola gli embedding per tutti i chunk usando Ollama in batch.
    """
    url = f"http://localhost:{port}/api/embed"
    chunk_ids = list(chunk_registry.keys())
    chunk_texts = list(chunk_registry.values())
    
    embeddings_dict = {}
    
    for i in tqdm(range(0, len(chunk_texts), batch_size), desc="Calcolo Embedding Nomic"):
        batch_ids = chunk_ids[i:i+batch_size]
        batch_texts = chunk_texts[i:i+batch_size]
        
        payload = {"model": model, "input": batch_texts}
        try:
            response = requests.post(url, json=payload)
            if response.status_code == 200:
                embs = response.json().get("embeddings", [])
                for cid, emb in zip(batch_ids, embs):
                    # Salviamo in float32 per risparmiare memoria RAM
                    embeddings_dict[cid] = np.array(emb, dtype=np.float32)
            else:
                print(f"Errore da Ollama al batch {i}: {response.status_code}")
        except Exception as e:
            print(f"Errore di connessione al batch {i}: {e}")
            
    return embeddings_dict

def get_smart_embedding(word, tokenizer, embedding_cache):
    """
    Gestisce sia 'Massachusetts' (diviso in sub-token) che 'New_York' (unito dal phraser).
    Tokenizza la parola/frase e fa la MEDIA degli embedding dei sub-token.
    """
    # Tokenizziamo la parola (che sia singola o composta tipo "new_york")
    token_ids = tokenizer.encode(word, add_special_tokens=False)
    
    vectors = []
    for tid in token_ids:
        # Cerchiamo ogni pezzettino nella cache
        if tid in embedding_cache:
            vectors.append(embedding_cache[tid])
    
    if not vectors:
        return None
        
    # Media dei vettori trovati
    return np.mean(vectors, axis=0)

def _get_ollama_embedding(query: str, model: str = "nomic-embed-text:latest", port: int = 11502) -> np.ndarray:
    url = f"http://localhost:{port}/api/embed"
    response = requests.post(url, json={"model": model, "input": [query]})
    emb = response.json().get("embeddings", [])[0]
    return np.array(emb, dtype=np.float32)

def precompute_sentence_transformers_embeddings(chunk_registry: dict, batch_size: int = 128, model_name: str = "all-MiniLM-L6-v2") -> Dict[str, np.ndarray]:
    """
    Calcola gli embedding per tutti i chunk usando sentence-transformers in locale.
    """
    if SentenceTransformer is None:
        raise ImportError("La libreria 'sentence-transformers' non è installata. Esegui: pip install sentence-transformers")

    print(f"Caricamento del modello '{model_name}' in corso...")
    # Puoi togliere device='cuda' se vuoi che si adatti automaticamente all'hardware disponibile
    model = SentenceTransformer(model_name, device='cuda') 

    chunk_ids = list(chunk_registry.keys())
    chunk_texts = list(chunk_registry.values())
    
    embeddings_dict = {}
    
    print(f"Calcolo degli embedding per {len(chunk_texts)} chunk...")
    embs = model.encode(
        chunk_texts, 
        batch_size=batch_size, 
        show_progress_bar=True, 
        convert_to_numpy=True
    )
    
    for cid, emb in zip(chunk_ids, embs):
        embeddings_dict[cid] = np.array(emb, dtype=np.float32)
            
    return embeddings_dict