from nltk.corpus import stopwords

# --- CONFIGURAZIONE STOPWORDS ---
english_stops = set(stopwords.words('english'))

custom_stops = {
    'therefore', 'however', 'thus', 'moreover', 'meanwhile', 'furthermore', 
    'hence', 'consequently', 'accordingly', 'instead', 'otherwise', 'nonetheless',
    'actually', 'basically', 'probably', 'maybe', 'perhaps', 'simply', 'really',
    'somewhat', 'somehow', 'anyway', 'anyhow', 'although', 'though', 'whereas',
    'regarding', 'concerning', 'including', 'excluding', 'despite', 'inspite',
    
    'said', 'says', 'stated', 'claimed', 'reported', 'according', 'told', 'asked',
    'suggested', 'explained', 'described', 'noted', 'added', 'replied', 'going',
    'want', 'need', 'know', 'think', 'believe', 'seem', 'appear',
    
    'today', 'yesterday', 'tomorrow', 'year', 'years', 'month', 'day', 'time',
    'many', 'much', 'lot', 'plenty', 'several', 'various', 'amount', 'number'
}

ALL_STOPWORDS = english_stops.union(custom_stops)

MAX_TOKENS_PER_SENT = 256
SENTENCES_PER_CHUNK = 6

