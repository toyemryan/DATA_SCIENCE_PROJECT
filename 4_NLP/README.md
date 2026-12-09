# Progetto 4 : Applicazione di tecniche di NLP alla classificazione dei tweet sul cambiamento climatico

Il progetto applica l'intera catena di elaborazione del linguaggio naturale (NLP) a un insieme
di tweet sul cambiamento climatico. Si parte dal testo grezzo così come è stato scaricato da Twitter,
lo si ripara e lo si pulisce, se ne studia il contenuto, lo si normalizza e infine lo si usa per
addestrare due modelli che riconoscono la posizione dell'autore rispetto al cambiamento climatico.

| Fase | Tecniche NLP utilizzate |
|---|---|
| Pre-processing | Riparazione della codifica (ftfy), rimozione dei duplicati, identificazione della lingua (fastText `lid.176` + langid) |
| Analisi descrittiva | Andamento temporale, account più ritwittati, hashtag per classe |
| Normalizzazione | Sostituzione di URL e menzioni, conversione delle emoji in testo, espansione delle contrazioni, tokenizzazione specifica per i tweet |
| Classificazione | fastText supervisionato (modello di riferimento), Word2Vec + rete BiLSTM (modello principale) |
| Confronto | Matrici di confusione, analisi degli errori, esempi qualitativi |

---

## Dati
- **Fonte:** *Twitter Climate Change Sentiment Dataset*, E. Qian, University of Waterloo, 2019
  (https://www.kaggle.com/datasets/edqian/twitter-climate-change-sentiment-dataset).
  La copia presente su GitHub (`edwardcqian/climate_change_sentiment`) è identica byte per byte
  al file Kaggle, si è quindi partiti dal file grezzo eseguendo un pre-processing proprio.
- **Contenuto:** 43.943 tweet in inglese, tre colonne (`sentiment`, `message`, `tweetid`), nessun valore mancante.
- **Periodo:** dal 27/04/2015 al 22/02/2018. Il dataset non contiene date, che sono state ricavate
  dall'identificativo Snowflake di ogni tweet con la formula `(tweetid >> 22) + 1288834974657` (millisecondi).
- **Etichette** (assegnate manualmente da annotatori umani):

| Valore | Classe | Significato | Tweet grezzi |
|---|---|---|---|
| 1 | pro | crede nel cambiamento climatico di origine umana | 22.962 (52,3 %) |
| 2 | news | notizia o link a un articolo | 9.276 (21,1 %) |
| 0 | neutral | né favorevole né contrario | 7.715 (17,6 %) |
| -1 | anti | non crede nel cambiamento climatico di origine umana | 3.990 (9,1 %) |

I dati non sono inclusi nel repository. I file vanno posizionati in `data/raw/`:
- `twitter_sentiment_data.csv` (dataset Kaggle);
- `lid.176.ftz` (modello di riconoscimento della lingua di fastText,
  https://fasttext.cc/docs/en/language-identification.html).

---

## Struttura
```
4-NLP/
├── 1_PRE_PROCESSING/        notebook di pre-processing + figures/
├── 2_NLP_ANALYSIS/          notebook 01-05 + figures/
├── tesina/                  relazione in LaTeX (main.tex, bibl.bib, images/)
└── data/
    ├── raw/                 dati grezzi (esclusi da Git)
    └── processed/           dati intermedi e predizioni (esclusi da Git)
```

| Notebook | Contenuto | File prodotti in `data/processed/` |
|---|---|---|
| pre-processing | Riparazione della codifica, retweet, duplicati, etichetta di maggioranza, lingua | `tweets_clean.parquet`, `tweets_scartati.csv`, `esempi_lingue_straniere.csv` |
| 01_analisi_descrittiva | Classi nel tempo, account più ritwittati, hashtag per classe | |
| 02_normalizzazione | Normalizzazione, tokenizzazione, divisione addestramento/test 80/20 | `tweets_norm.parquet`, `tweets_split.parquet` |
| 03_modelli | Classificatore fastText | `pred_fasttext.csv` |
| 04_word2vec_lstm | Embedding Word2Vec e rete BiLSTM | `pred_lstm.csv` |
| 05_confronto | Confronto dei due modelli sugli stessi tweet di test | `confronto_modelli.csv` |

I notebook vanno eseguiti nell'ordine indicato, perché ognuno legge i file prodotti dal precedente.

---

## 1. Pre-processing
| Passaggio | Righe rimosse | Righe rimanenti |
|---|---|---|
| Dataset grezzo | | 43.943 |
| Tweet vuoto (solo un URL) | 1 | 43.942 |
| Copie dello stesso testo (deduplicazione) | 5.431 | 38.511 |
| Testi con etichette in parità | 53 | 38.458 |
| Tweet non in inglese | 138 | **38.320** |

## 2. Analisi descrittiva
- Picchi mensili a novembre 2016 (elezione di Trump), marzo 2017 (dichiarazioni di Scott Pruitt sulla CO₂)
  e gennaio 2018 (salto improvviso dal 16/01, probabilmente legato alla raccolta dei dati).
- Account più ritwittati: StephenSchlegel, SenSanders, BernieSanders (pro), testate giornalistiche (news),
  SteveSGoddard e realDonaldTrump (anti).
- Sei hashtag su dieci degli *anti* sono politici (#tcot, #maga, #pjnet, #trump, #fakenews).

## 3. Normalizzazione
- URL → `url`, menzioni → `user`, `#` rimosso mantenendo la parola, emoji → descrizione testuale (`demoji`),
  minuscole, contrazioni espanse con espressioni regolari rigorose, `TweetTokenizer(preserve_case=False, reduce_len=True)` di NLTK.
- Nessuna correzione ortografica (TextBlob modifica parole corrette, ad esempio *escalating → excavating*)
  e nessuna rimozione delle stop word, per non perdere le negazioni.
- Il vocabolario passa da 91.765 a 31.105 parole diverse, con una media di 18,4 token per tweet.
- Divisione stratificata 80/20 (`random_state=42`), 30.656 tweet di addestramento e 7.664 di test,
  identica per i due modelli.

## 4. Modelli
**fastText** (modello di riferimento)
`epoch=25, lr=0.5, wordNgrams=2, dim=100, minCount=1, thread=1`.
Le classi minoritarie sono ripetute nell'addestramento (pro ×1, news ×3, neutral ×3, anti ×5).

**Word2Vec + BiLSTM** (modello principale)
- Word2Vec addestrato solo sui tweet di addestramento (`vector_size=100, window=5, min_count=2, sg=1`).
- Architettura: BiLSTM(100, dropout 0,3) → Conv1D(100, 5) → GlobalMaxPooling → Dense(16) → Dense(4, softmax), 2,9 milioni di parametri.

## 5. Risultati
Valutazione sugli stessi 7.664 tweet di test. La misura principale è l'F1 macro, che dà lo stesso peso alle quattro classi.

| Modello | F1 macro | Accuracy | F1 pro | F1 news | F1 neutral | F1 anti |
|---|---|---|---|---|---|---|
| fastText | **0,641** | **0,707** | 0,785 | 0,747 | 0,499 | 0,533 |
| Word2Vec + BiLSTM | 0,635 | 0,684 | 0,754 | 0,726 | 0,512 | 0,547 |

Esito dei due modelli per classe reale

| Classe reale | Tweet di test | Entrambi corretti | Solo fastText corretto | Solo BiLSTM corretto | Entrambi errati |
|---|---|---|---|---|---|
| pro | 3.924 | 2.655 | **614** | 208 | 447 |
| news | 1.542 | 1.067 | 71 | **197** | 207 |
| neutral | 1.446 | 462 | 185 | **194** | 605 |
| anti | 752 | 311 | 52 | **152** | 237 |
| Totale | 7.664 | 4.495 | **922** | 751 | 1.496 |

- fastText ottiene l'accuracy migliore grazie ai *pro*, che sono metà dei tweet, ma riconosce solo il 48 % degli *anti*.
- La rete BiLSTM è più equilibrata tra le classi e riconosce meglio l'ironia degli *anti*, perché legge le parole in ordine.
- I due modelli concordano sul 74 % dei tweet. Il 19,5 % del test è sbagliato da entrambi,
  e in particolare il 42 % dei *neutral*. Le difficoltà derivano tanto dai dati (tweet brevi, ironici, senza contesto)
  quanto dai modelli.

---

## Esecuzione
I notebook sono stati eseguiti su Windows 11 con Python 3.11 in un ambiente virtuale.

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install pandas pyarrow numpy matplotlib ftfy langid fasttext-wheel nltk demoji textblob scikit-learn gensim tensorflow
```

Avvertenze
- Con `fasttext-wheel 0.9.2` e numpy 2 la funzione `model.predict()` genera un errore.
  I notebook usano al suo posto `model.f.predict(testo + '\n', 1, 0.0, 'strict')`.
- Dopo aver modificato una cella intermedia conviene usare *Restart + Run All*, per evitare che i contatori vengano falsati.

## Riferimenti principali
- E. Qian, *Twitter Climate Change Sentiment Dataset*, Kaggle, 2019.
- A. Joulin et al., *Bag of Tricks for Efficient Text Classification*, EACL 2017 (fastText).
- T. Mikolov et al., *Efficient Estimation of Word Representations in Vector Space*, 2013 (Word2Vec).
- S. Hochreiter, J. Schmidhuber, *Long Short-Term Memory*, Neural Computation, 1997.
- R. Speer, *ftfy*, 2019. M. Lui, T. Baldwin, *langid.py*, ACL 2012.

L'elenco completo è nel file `tesina/bibl.bib`.
