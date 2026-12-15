# Progetto 5 : RAG multimodale sulla storia dell'arte italiana

Il progetto costruisce un sistema di *Retrieval-Augmented Generation* (RAG) che risponde a domande
sulla storia dell'arte italiana usando le collezioni digitalizzate di **Europeana**: metadati, testi e immagini
delle opere. Le immagini fanno parte del corpus a tutti gli effetti: sono indicizzate con CLIP, quindi una domanda
in italiano può recuperare un'opera anche solo per il suo aspetto, e vengono mostrate a un LLM *vision* locale che
le può descrivere e confrontare. Si può anche fare una domanda partendo da un'immagine.

| Fase | Script | Tecniche |
|---|---|---|
| Raccolta | `1_raccolta_dati.py` | Europeana Search API (paginazione con cursor), Entity API, Wikidata → Wikipedia, download parallelo delle miniature |
| Pre-processing | `2_preprocessing.py` | Campi multilingua, verifica dell'artista con URI di autorità, attribuzione diretta/derivata, deduplicazione |
| Indicizzazione | `3_indicizzazione.py` | Embedding testuali `multilingual-e5-base`, embedding CLIP delle immagini, Chroma |
| RAG | `4_chat.py` | LangChain LCEL, retriever paralleli (e5, CLIP, BM25 sulla domanda tradotta), Reciprocal Rank Fusion, prompt multimodale, Ollama `gemma3:12b` (o `gemma3:4b` su sola CPU) |
| Valutazione | `5_valutazione.py` | Hit@k e MRR (testo, immagini, BM25, fusione ibrida), test immagine→immagine *leave-one-out*, controllo delle citazioni |
| Giudice | `6_giudice.py` | LLM come giudice (`qwen3:14b`, con ragionamento): fedeltà al contesto, pertinenza, citazioni |

---

## Dati
- **Fonte:** [Europeana](https://www.europeana.eu), tramite la
  [Search API](https://europeana.atlassian.net/wiki/spaces/EF/pages/2385739812) e l'Entity API.
  Le biografie degli artisti provengono da Wikipedia in italiano (CC BY-SA), raggiunta tramite il
  collegamento Wikidata dell'entità Europeana.
- **Perché una lista di artisti e non il filtro per paese:** con `theme=art` Europeana restituisce 4,5 milioni di record.
  Il filtro `COUNTRY:italy` (143 mila record) indica il paese dell'istituzione che fornisce il record, non l'origine
  dell'opera: sono soprattutto foto e schede del XIX–XX secolo, con meno di 200 record prima del 1600.
  Il corpus è quindi costruito a partire da **65 artisti italiani**, da Cimabue a de Chirico, cercati in tutte le
  collezioni europee.
- **Filtri della ricerca:** `who:("variante 1" OR "variante 2" …)`, `TYPE:IMAGE`, `media=true`,
  `reusability=open restricted` (licenze aperte e CC non commerciali), al massimo 300 record per artista.
  Il filtro `theme=art` non è usato perché escludeva molte fotografie di opere conservate in archivi fotografici.
- **Verifica dell'artista:** il campo `who` confronta il testo, quindi "Raphael" trova anche Raphael Sadeler
  e "Caravaggio" anche Polidoro da Caravaggio. Si tengono solo i record in cui l'artista compare con un URI di
  autorità (Europeana, Wikidata, GND, VIAF…) oppure con un'etichetta che contiene il suo nome e nessuno dei
  falsi positivi noti (`config.FALSI_POSITIVI`). I record scartati sono elencati in `tables/record_scartati.csv`.
- **Attribuzione:** un'opera è "diretta" se l'artista ne è il creatore e niente indica copia, bottega,
  stampa di traduzione o dubbio; altrimenti è "derivata o incerta" (per esempio un'incisione da Raffaello).

I dati non sono inclusi nel repository: si ricreano con `1_raccolta_dati.py`, che richiede una chiave API gratuita
di Europeana in `5_RAG/api-key.env`:
```
EUROPEANA_API_KEY=la_tua_chiave
```

---

## Struttura
```
5_RAG/
├── codice/
│   ├── config.py            percorsi, artisti, modelli e parametri
│   ├── europeana.py         client per Europeana, Wikipedia e il download delle miniature
│   ├── embeddings.py        wrapper LangChain per e5 e CLIP
│   ├── bm25.py              ricerca per parole chiave e traduzione della domanda
│   ├── rag.py               catena RAG multimodale (classe ArtRAG)
│   ├── grafici.py           stile comune delle figure
│   ├── test_set.json        32 domande di test con gli artisti attesi
│   ├── 1_…6_*.py            le fasi, da eseguire in ordine
│   └── figure_esempi.py     figure con le miniature recuperate, per la relazione
├── figures/ , tables/       figure (PNG) e tabelle (CSV e LaTeX) per la relazione
├── tesina/                  relazione in LaTeX (main.tex, bibl.bib, images/)
└── data/                    esclusa da Git
    ├── raw/                 records.jsonl, agents.jsonl, images/
    └── processed/           corpus.parquet, embeddings/, chroma/, traduzioni.json (per modello),
                             risposte_<modello>.json (risposte con il contesto, lette dal giudice)
```

---

## Esecuzione
Ambiente con Python 3.12 (il Python di sistema 3.14 non è ancora supportato da tutte le librerie)
e torch per sola CPU:
```bash
cd 5_RAG
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```
LLM locale con [Ollama](https://ollama.com):
```bash
ollama serve &            # oppure: sudo systemctl start ollama
ollama pull gemma3:12b    # ~8,2 GB, modello con visione (predefinito, richiede una GPU)
ollama pull gemma3:4b     # ~3,3 GB, alternativa per la sola CPU: RAG_LLM_MODEL=gemma3:4b
ollama pull qwen3:14b     # ~9,3 GB, giudice per 6_giudice.py
```
Le fasi, da `5_RAG/codice/`:
```bash
../.venv/bin/python 1_raccolta_dati.py --dry-run      # conteggi per artista, nessun download
../.venv/bin/python 1_raccolta_dati.py                # ~10 min; riprendibile
../.venv/bin/python 2_preprocessing.py
../.venv/bin/python 3_indicizzazione.py               # ~30-60 min su CPU la prima volta
../.venv/bin/python 4_chat.py                         # sessione interattiva
../.venv/bin/python 4_chat.py -q "Chi dipingeva vedute di Venezia?"
../.venv/bin/python 4_chat.py --image percorso/foto.jpg
../.venv/bin/python 5_valutazione.py --generazione 32 --modello gemma3:12b
../.venv/bin/python 5_valutazione.py --no-retrieval --generazione 32 --modello gemma3:4b
../.venv/bin/python 6_giudice.py gemma3:4b gemma3:12b   # ~10 s per risposta su GPU
```
Avvertenze
- Su una CPU senza GPU dedicata `gemma3:4b` richiede circa 2 minuti per risposta: la maggior parte del tempo
  è la lettura delle immagini da parte del modello. Con una GPU (RTX 5080 esterna, Thunderbolt 4, driver
  NVIDIA open e `ollama-cuda`) `gemma3:4b` risponde in 3 s e `gemma3:12b` in 6 s.
- Con un modello diverso: `RAG_LLM_MODEL=gemma3:4b ../.venv/bin/python 4_chat.py` oppure `--model`.
- Wikidata limita la frequenza delle richieste: se alcune biografie non vengono scaricate,
  basta rieseguire `1_raccolta_dati.py`, che completa solo quelle mancanti.

---

## Risultati

### Corpus
| Misura | Valore |
|---|---|
| Record raccolti / scartati perché l'artista non è confermato | 9.271 / 1.129 |
| Opere nel corpus (tutte con immagine) | 8.140, di 65 artisti, da 96 istituzioni di 25 paesi |
| Frammenti di biografia (Wikipedia) | 698 |
| Opere con descrizione | 32% (le schede sono spesso solo titolo e autore) |
| Attribuzione diretta / derivata o incerta | 70% / 30% |

Il corpus è sbilanciato: il Barocco e il Rinascimento ne coprono la maggior parte, l'Ottocento e il Novecento
hanno poche decine di opere (le opere moderne sono ancora protette dal diritto d'autore) e l'Albertina di Vienna
da sola fornisce il 43% dei record, soprattutto stampe e disegni.

### Retrieval (`tables/valutazione_retrieval_gemma3-4b.csv`, traduzioni di `gemma3:4b`)
| Retrieval | Hit@1 | Hit@5 | MRR@10 | Hit@5 fattuali (20) | Hit@5 visive (12) |
|---|---|---|---|---|---|
| testo (e5) | 0,375 | 0,531 | 0,433 | 0,650 | 0,333 |
| immagini (CLIP) | 0,219 | 0,344 | 0,273 | 0,200 | 0,583 |
| BM25 | 0,312 | 0,594 | 0,430 | 0,700 | 0,417 |
| BM25 + traduzione | **0,469** | 0,625 | **0,530** | **0,700** | 0,500 |
| testo + immagini | 0,375 | 0,625 | 0,459 | 0,650 | 0,583 |
| **ibrido** (testo + immagini + BM25 tradotto) | 0,406 | **0,656** | 0,517 | 0,650 | **0,667** |
| ibrido, BM25 peso 0,5 | 0,438 | 0,594 | 0,504 | 0,600 | 0,583 |
| immagine→immagine (300 opere, stesso artista) | 0,500 | 0,693 | 0,583 | | |

- Le domande fattuali dipendono dal testo, quelle visive dalle immagini.
- BM25 trova le opere nominate per titolo che il retriever semantico perde. La domanda viene prima tradotta
  dall'LLM in inglese, francese, tedesco e olandese, perché i titoli delle schede sono in molte lingue
  (per esempio "Sixtinische Madonna", "The Dead Christ"). La traduzione costa circa 4 s per domanda ed è salvata in cache.
- Il sistema usa la fusione ibrida a pesi uguali, che ha il Hit@5 più alto. Con 32 domande una domanda vale 0,031:
  le differenze tra le configurazioni migliori sono di una o due domande, e le traduzioni del modello da 4B
  non sono perfettamente ripetibili.
- Con la sola immagine di un'opera, CLIP trova un'altra opera dello stesso artista tra le prime 5 nel 69% dei casi.
- Con le traduzioni di `gemma3:12b` (`tables/valutazione_retrieval_gemma3-12b.csv`) BM25 + traduzione sale a
  Hit@5 0,750 e MRR 0,635, e la fusione ibrida a Hit@5 0,750 e MRR 0,549. Il modello più grande traduce
  correttamente "L'École d'Athènes" e "Die Madonna mit dem langen Hals", che il 4B sbagliava.

### Generazione (32 domande, `tables/risposte_<modello>.md`)
| Generatore | Secondi (GPU) | Citazioni valide | Artista nominato | Fedeltà | Pertinenza | Citazioni | Senza aggiunte |
|---|---|---|---|---|---|---|---|
| `gemma3:4b` | 3,2 | 97% | 72% | 2,50 | 3,75 | 3,22 | 3% |
| `gemma3:12b` | 5,6 | 100% | 88% | **3,88** | **4,81** | **4,19** | **44%** |

- Le ultime quattro colonne sono i voti (1–5) del giudice `qwen3:14b` (`tables/giudizio_*.md`), di un'altra
  famiglia di modelli rispetto al generatore e senza sapere quale modello ha scritto la risposta.
- Il giudice è stato confrontato con una verifica manuale di 16 risposte (`tables/giudizio_verifica_manuale.csv`):
  correlazione di Spearman 0,75, voto entro un punto in 12 casi su 16. È in media un punto più severo e
  non è mai più indulgente; senza ragionamento la correlazione scende a 0,61 e segnala come inventate
  anche frasi copiate dalle schede (`tables/giudizio_senza_ragionamento/`).
- Il modello da 4B inventa più spesso dettagli (santi, stili, autori). Il 12B resta più vicino alle schede, ma
  aggiunge a volte conoscenze proprie non presenti nel contesto e cita fonti sbagliate (una biografia al posto della scheda).
- Prima della GPU, `gemma3:4b` su CPU richiedeva in media 115 s per risposta (`tables/risposte_gemma3-4b_cpu.md`).
- La stessa domanda può avere risposte diverse da un'esecuzione all'altra (temperatura 0,2): sulla Scuola di Atene
  `gemma3:4b` su CPU aveva risposto "Scuola di Giorgione", su GPU risponde correttamente Raffaello.
