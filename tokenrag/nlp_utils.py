import re
import hashlib
import spacy
import nltk
from typing import List
from gensim.models.phrases import Phrases, Phraser  # <-- Aggiunto import

from tokenrag.config import ALL_STOPWORDS
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

_PUNCT_RE = re.compile(r"[,.'\"]+")


def split_long_sentence_by_token_limit(text, tokenizer, max_tokens=256):
    """
    Se una frase (stringa) supera il limite di token, la spezza in più stringhe.
    Restituisce una lista di stringhe (frasi o pezzi di frasi).
    """
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    
    # Se è corta, la restituiamo com'è
    if len(token_ids) <= max_tokens:
        return [text]
    
    # Se è lunga, la tagliamo
    split_texts = []
    stride = max_tokens - 20 # Overlap di sicurezza interno
    
    for i in range(0, len(token_ids), stride):
        chunk_ids = token_ids[i : i + max_tokens]
        # Decodifichiamo per tornare stringa
        chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True)
        split_texts.append(chunk_text)
        
    return split_texts

def get_normalized_sentences(text, tokenizer, max_tokens_per_sent=256):
    """
    Divide il testo in frasi con NLTK, ma controlla che nessuna superi il limite.
    """
    raw_sentences = nltk.sent_tokenize(text)
    final_sentences = []
    
    for sent in raw_sentences:
        # Verifica lunghezza e spezza se necessario
        splits = split_long_sentence_by_token_limit(sent, tokenizer, max_tokens_per_sent)
        final_sentences.extend(splits)
    return final_sentences

def train_phraser_from_list(data_list, threshold=10, min_count=5):
    """
    Addestra il rilevatore di bigrammi (es: 'diego', 'maradona' -> 'diego_maradona')
    estraendo il testo direttamente dalla lista di dizionari di MuSiQue.
    """
    sentences_stream = []
    
    # Iteriamo sulla lista caricata dal JSON
    for item in data_list:
                
        text = item.get('text', "")
        
        # Divisione in frasi con NLTK
        sents = nltk.sent_tokenize(text)
        for s in sents:
            # Tokenizzazione semplice: manteniamo solo alfanumerici e convertiamo in minuscolo
            words = [w.lower() for w in nltk.word_tokenize(s) if w.isalnum()]
            if words:
                sentences_stream.append(words)
    
    if not sentences_stream:
        print("Attenzione: Nessun dato trovato per addestrare il Phraser.")
        return None

    bigram_model = Phrases(sentences_stream, min_count=min_count, threshold=threshold)
    
    return Phraser(bigram_model)

def clean_token(token: str) -> str:
    return token.replace(" ", "").replace("▁", "").strip()

def lemmatize_token(token: str) -> str:
    doc = nlp(token)
    return doc[0].lemma_ if doc else token

def is_valid_token(token: str) -> bool:
    if not token: 
        return False
        
    token_lower = token.lower()

    if token_lower in ALL_STOPWORDS:
        return False

    clean_number = token.replace(',', '').replace('.', '')
    
    if re.match(r'^\d+$', clean_number):
        try:
            num_val = int(clean_number)
            
            is_year = 1900 <= num_val <= 2099
            is_large_val = num_val >= 1000
            
            if not (is_year or is_large_val):
                return False
            return True
        except ValueError:
            return False

    if not re.match(r"^[a-zA-Z0-9\-\'_]+$", token):
        return False
    
    if len(token) <= 2:
        if not (token.isupper() and token.isalpha()):
            return False

    return True


def generate_doc_id(title: str, text: str) -> str:
    """Genera un MD5 hash dal contenuto pulito per identificare univocamente il documento."""
    clean_content = "".join(filter(str.isalnum, (title + text))).lower()
    return hashlib.md5(clean_content.encode('utf-8')).hexdigest()


def tokenize_text(text: str, stopwords: set, phraser=None) -> List[str]:
    raw_words = [
        _PUNCT_RE.sub("", w).lower()
        for w in nltk.word_tokenize(text)
    ]
    raw_words = [w for w in raw_words if any(c.isalnum() for c in w)]
    
    if phraser:
        raw_words = phraser[raw_words]
        
    return [w for w in raw_words if w not in stopwords]