"""Ricerca per parole chiave (BM25) sulle schede delle opere, con traduzione della domanda.

BM25 trova solo le parole identiche tra domanda e scheda. Le schede sono in molte lingue
("L'École d'Athènes", "Madonna mit dem langen Hals"), quindi prima della ricerca la domanda
viene tradotta dall'LLM in inglese, francese, tedesco e olandese e tutte le versioni vengono
cercate insieme. Le traduzioni sono salvate in data/processed/traduzioni.json.
"""
import json
import re
import threading
import unicodedata

import pandas as pd
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from rank_bm25 import BM25Okapi

import config

TRANSLATIONS_FILE = config.DATA_PROCESSED / "traduzioni.json"
LINGUE = ["inglese", "francese", "tedesco", "olandese"]

# parole funzionali delle lingue principali del corpus: non distinguono un'opera dall'altra
STOPWORDS = set("""
il lo la i gli le un uno una di a da in con su per tra fra e o ed del dello della dei degli delle al allo alla ai agli
alle dal dallo dalla dai dagli dalle nel nello nella nei negli nelle sul sullo sulla sui sugli sulle che chi cosa come
quale quali dove quando non si ha ho sono era erano essere nella dopo the of and or in on at to for with from by an is
are was were as its his her their this that these those der die das den dem des ein eine einer eines und oder im am
zum zur vom von mit auf aus bei nach fur ist sind war le la les un une des du de et ou au aux en dans sur par pour avec
est sont het een en of van op aan bij met voor naar uit door is zijn wat wie welke
""".split())


def tokenize(text: str) -> list[str]:
    """Minuscole, senza accenti, solo parole di almeno 2 caratteri che non siano stopword."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+", text) if len(t) > 1 and t not in STOPWORDS]


class QueryTranslator:
    """Traduce la domanda con l'LLM locale; le traduzioni già fatte vengono riusate."""

    # traduzione letterale: chiedere "i titoli con cui le opere sono note" porta il modello piccolo a
    # inventare titoli (es. "Il Cristo morto in scorcio" -> "Pietà")
    PROMPT = ("Traduci fedelmente il testo seguente in {lingue}. Rispondi solo con le {n} traduzioni, "
              "una per riga, nell'ordine indicato, senza numeri, etichette o commenti.\n\nTesto: {q}")

    def __init__(self, model: str = config.LLM_MODEL):
        self.model = model
        self.llm = ChatOllama(model=model, base_url=config.OLLAMA_URL, temperature=0, num_predict=200)
        # cache per modello: {modello: {domanda: [traduzioni]}}
        tutte = json.loads(TRANSLATIONS_FILE.read_text(encoding="utf-8")) if TRANSLATIONS_FILE.exists() else {}
        if tutte and all(isinstance(v, list) for v in tutte.values()):   # vecchio formato, solo gemma3:4b
            tutte = {"gemma3:4b": tutte}
        self.all_cache = tutte
        self.cache = tutte.setdefault(model, {})
        self._lock = threading.Lock()

    def __call__(self, query: str) -> list[str]:
        if query in self.cache:
            return self.cache[query]
        prompt = self.PROMPT.format(lingue=", ".join(LINGUE), n=len(LINGUE), q=query)
        out = self.llm.invoke([HumanMessage(prompt)]).content
        lines = [re.sub(r"^\W*(\w+\s*:\s*)?", "", l).strip() for l in out.splitlines()]
        lines = [l for l in lines if l][:len(LINGUE)]
        with self._lock:
            self.cache[query] = lines
            TRANSLATIONS_FILE.write_text(json.dumps(self.all_cache, ensure_ascii=False, indent=1), encoding="utf-8")
        return lines


class BM25Index:
    """Indice BM25 sulle opere: scheda completa + titoli in tutte le lingue disponibili."""

    def __init__(self, corpus: pd.DataFrame | None = None):
        if corpus is None:
            corpus = pd.read_parquet(config.CORPUS_FILE)
        opere = corpus[corpus["tipo_doc"] == "opera"].fillna("")
        self.record_ids = opere["record_id"].tolist()
        self.bm25 = BM25Okapi([tokenize(f"{t} {tt}") for t, tt in zip(opere["testo"], opere["titoli_tutte_lingue"])])

    def search(self, queries: list[str], k: int = config.K_TEXT) -> list[tuple[str, float]]:
        """Cerca insieme la domanda e le sue traduzioni (i token vengono uniti, senza duplicati)."""
        tokens = list(dict.fromkeys(t for q in queries for t in tokenize(q)))
        if not tokens:
            return []
        scores = self.bm25.get_scores(tokens)
        best = scores.argsort()[::-1][:k]
        return [(self.record_ids[i], float(scores[i])) for i in best if scores[i] > 0]
