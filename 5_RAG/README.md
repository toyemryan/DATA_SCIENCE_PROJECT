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
| RAG | `4_chat.py` | LangChain LCEL, retriever paralleli, Reciprocal Rank Fusion, prompt multimodale, Ollama `gemma3:4b` |
| Valutazione | `5_valutazione.py` | Hit@k e MRR (testo, immagini, fusione), test immagine→immagine *leave-one-out*, controllo delle citazioni |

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
│   ├── rag.py               catena RAG multimodale (classe ArtRAG)
│   ├── grafici.py           stile comune delle figure
│   ├── test_set.json        32 domande di test con gli artisti attesi
│   ├── 1_…5_*.py            le cinque fasi, da eseguire in ordine
│   └── figure_esempi.py     figure con le miniature recuperate, per la relazione
├── figures/ , tables/       figure (PNG) e tabelle (CSV e LaTeX) per la relazione
├── tesina/                  relazione in LaTeX (main.tex, bibl.bib, images/)
└── data/                    esclusa da Git
    ├── raw/                 records.jsonl, agents.jsonl, images/
    └── processed/           corpus.parquet, embeddings/, chroma/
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
ollama pull gemma3:4b     # ~3,3 GB, modello con visione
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
../.venv/bin/python 5_valutazione.py --generazione 8
```
Avvertenze
- Su una CPU senza GPU dedicata ogni risposta richiede circa 30–90 secondi: la maggior parte del tempo
  è la lettura delle immagini da parte del modello.
- Con un modello diverso: `RAG_LLM_MODEL=qwen2.5vl:7b ../.venv/bin/python 4_chat.py` oppure `--model`.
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

### Retrieval (`tables/valutazione_retrieval.csv`)
| Domande | Retrieval | Hit@1 | Hit@5 | MRR@10 |
|---|---|---|---|---|
| tutte (32) | testo | 0,375 | 0,531 | 0,433 |
| tutte (32) | immagini | 0,219 | 0,344 | 0,273 |
| tutte (32) | **fusione** | **0,375** | **0,625** | **0,459** |
| fattuali (20) | testo / immagini / fusione | 0,45 / 0,15 / 0,45 | 0,65 / 0,20 / 0,65 | 0,52 / 0,16 / 0,51 |
| visive (12) | testo / immagini / fusione | 0,25 / 0,33 / 0,25 | 0,33 / 0,58 / 0,58 | 0,29 / 0,46 / 0,37 |
| immagine→immagine (300) | CLIP, stesso artista | 0,500 | 0,693 | 0,583 |

- Le domande fattuali dipendono dal testo, quelle visive dalle immagini; la fusione RRF prende il meglio di
  entrambe e ha il Hit@5 complessivo più alto.
- Con la sola immagine di un'opera, CLIP trova un'altra opera dello stesso artista tra le prime 5 nel 69% dei casi.

### Generazione (`tables/risposte_generate.md`, `gemma3:4b` su CPU)
- Circa **120 secondi** per risposta.
- Tutte le risposte di prova citano fonti esistenti.
- Il controllo manuale resta necessario. Quando il retrieval non trova l'opera giusta, il modello da 4 miliardi
  di parametri tende a mescolare le fonti invece di dichiarare che non lo sa.
- Molte opere famose sono nel corpus ma il retriever denso non le trova quando la domanda le nomina, soprattutto se
  il titolo della scheda è in un'altra lingua (la Scuola di Atene c'è come arazzi intitolati "L'École d'Athènes").
  Il primo miglioramento da provare è un retrieval ibrido con BM25.
