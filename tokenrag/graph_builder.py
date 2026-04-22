import json
import pickle
import networkx as nx
import nltk
from tqdm import tqdm
from transformers import AutoTokenizer

# Importiamo le variabili e le funzioni dai nostri altri moduli
from tokenrag.config import ALL_STOPWORDS
from tokenrag.nlp_utils import (
    train_phraser_from_list,
    generate_doc_id,
    get_normalized_sentences,
    is_valid_token
)
# Assumiamo che get_smart_embedding andrà nel modulo embeddings.py
from tokenrag.embeddings import get_smart_embedding

def build_graph(json_path, tokenizer_id="google/gemma-3-27b-it", 
                sentences_per_chunk=6, sentence_overlap=2, max_tokens_per_sent=256, window_size=4):
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    #phraser = train_phraser_from_list(data) 
    phraser = None
    
    G = nx.Graph()
    chunk_registry = {}
    chunk_embeddings = {}
    chunk_tokens_registry = {}

    for doc in tqdm(data, desc="Costruendo Grafo dal Corpus"):
        title = doc['title']
        text = doc['text']
        
        doc_id = generate_doc_id(title, text)

        safe_sentences = get_normalized_sentences(text, tokenizer, max_tokens_per_sent)
        
        stride = sentences_per_chunk - sentence_overlap
        chunks_tuples = []
        if len(safe_sentences) <= sentences_per_chunk:
            chunks_tuples.append((0, safe_sentences))
        else:
            for i in range(0, len(safe_sentences), stride):
                chunk_sents = safe_sentences[i : i + sentences_per_chunk]
                if not chunk_sents: break
                chunks_tuples.append((i // stride, chunk_sents))

        for sub_chunk_idx, chunk_sents in chunks_tuples:
            unique_chunk_id = f"{doc_id}:::{sub_chunk_idx}"
            
            full_chunk_text = f"{title}. " + " ".join(chunk_sents)
            
            # Registriamo il chunk
            chunk_registry[unique_chunk_id] = full_chunk_text

            chunk_nodes = []
            for sent in chunk_sents:
                raw_words = [w.lower().replace(",", "").replace(".","").replace("\'","").replace("\"","") 
                             for w in nltk.word_tokenize(sent)]
                raw_words = [w for w in raw_words if any(char.isalnum() for char in w)]
                
                processed_words = phraser[raw_words] if phraser else raw_words
                
                for word in processed_words:
                    if word in ALL_STOPWORDS or not is_valid_token(word): continue
                    
                    chunk_nodes.append(word)

                    if not G.has_node(word):
                        G.add_node(word, docs={unique_chunk_id})
                    else:
                        G.nodes[word]['docs'].add(unique_chunk_id)
                
                chunk_tokens_registry[unique_chunk_id] = chunk_nodes

            for i in range(len(chunk_nodes)):
                for j in range(i + 1, min(i + window_size + 1, len(chunk_nodes))):
                    t1, t2 = chunk_nodes[i], chunk_nodes[j]
                    if t1 == t2: continue
                    if G.has_node(t1) and G.has_node(t2):
                        if G.has_edge(t1, t2):
                            G[t1][t2]['weight'] += 1
                        else:
                            G.add_edge(t1, t2, weight=1, type='co-occurrence')


    return G, chunk_registry, chunk_embeddings, chunk_tokens_registry, phraser