# 3 – Chatbot Rasa su cani e gatti (IT + EN)

Chatbot basato su intent, realizzato con **Rasa Open Source 3.6**. Risponde a domande su razze di cani e gatti, in italiano e in inglese, usando come fonte dati le API di API Ninjas ([Dogs](https://api-ninjas.com/api/dogs) e [Cats](https://api-ninjas.com/api/cats)). La descrizione completa del progetto è nella tesina, [tesina/main.pdf](tesina/main.pdf).

## Cosa sa fare
| Funzione | Esempio | Chiamate API |
|---|---|---|
| Info su una razza | "parlami del beagle", "how long does a Persian live?" | 1 (2 se la specie non è nota) |
| Confronto tra due razze (form) | "confronta husky e labrador", "compare the beagle" | 2 |
| Ricerca per caratteristiche | "cani che abbaiano poco", "cats good with kids" | 1–2 |
| Requisiti di cura | "come si cura un husky?", "how do I take care of a Persian?" | 1 (2 se la specie non è nota) |
| Saluti, aiuto, annulla, fuori tema | "ciao", "cosa sai fare?", "lascia stare" | 0 |

## Limiti delle API e come vengono rispettati
- **100 richieste/ora e 3000/mese, condivise** tra `/v1/dogs` e `/v1/cats` (stessa chiave).
- **Massimo 2 chiamate per domanda**, garantite dal codice (`CallBudget` in [codice/actions/api_client.py](codice/actions/api_client.py)).
- **Contatore persistente**: `codice/usage/api_usage.json` registra **solo i timestamp** delle chiamate. Il bot si ferma a 95/ora e 2950/mese, e dopo un HTTP 429 si blocca per un'ora.
- **Nessun caching** dei dati restituiti, perché il piano free non lo consente.

## Setup
Rasa 3.6 richiede Python 3.8–3.10, quindi usa un ambiente separato da quello del resto del progetto:
```bash
cd 3_RASA_CHATBOT/codice
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```
La chiave API va in `3_RASA_CHATBOT/api-key.env` (esclusa da git):
```
API_KEY=la-tua-chiave
```

## Avvio
```bash
cd 3_RASA_CHATBOT/codice
.venv/bin/rasa train                      # addestra il modello (in models/)
.venv/bin/rasa run actions                # terminale 1: action server (chiamate API reali)
.venv/bin/rasa shell                      # terminale 2: chat da terminale
```
Per provare il bot **senza consumare chiamate API**, avvia l'action server con dati finti:
```bash
API_MOCK=1 .venv/bin/rasa run actions
```
I dati finti in `codice/tests/fixtures/razze_finte.json` sono scritti a mano e non sono informazioni reali.

## Test
```bash
cd 3_RASA_CHATBOT/codice
.venv/bin/python -m pytest tests                          # logica: budget, rate limit, cura, form
.venv/bin/rasa data validate                              # coerenza dei dati di training
.venv/bin/rasa test nlu --nlu tests/test_nlu_it.yml --out results/nlu_it
.venv/bin/rasa test nlu --nlu tests/test_nlu_en.yml --out results/nlu_en
API_MOCK=1 USAGE_FILE=/tmp/usage_test.json .venv/bin/rasa run actions &   # action server finto
.venv/bin/rasa test core --stories tests/test_stories.yml --out results/core
.venv/bin/python tests/controlla_razze_training.py        # razze annotate solo in confronti o solo nella cura
.venv/bin/python tests/sonda_razze.py models/cani-gatti.tar.gz results/sonda_errori.json   # 2248 frasi su tutte le razze
```
Nessuno di questi test fa chiamate API reali. `DIETClassifier` e `TEDPolicy` usano `random_seed: 42`, quindi addestramenti ripetuti sugli stessi dati danno gli stessi risultati.

## Struttura
```
codice/
  config.yml, domain.yml, endpoints.yml, credentials.yml
  data/nlu.yml               esempi IT+EN e sinonimi
  data/lookups/              razze di cani e gatti con sinonimi italiani (scritte a mano)
  data/rules.yml, data/stories.yml
  actions/actions.py         custom action e validazione del form di confronto
  actions/api_client.py      client API, budget per domanda, rate limiter
  actions/normalizza.py      unità metriche, scala del grooming dei gatti, profilo comune
  actions/cura.py            regole punteggio -> requisiti di cura
  actions/i18n.py            rilevamento della lingua e testi IT/EN
  actions/razze.py           lettura delle lookup table
  tests/                     pytest, test NLU per lingua, story di test, dati finti
```

## Note sui dati
- Il campo `meowing` dei gatti **non è documentato** dalle API: è presente in circa 3 razze su 4, non si può usare come filtro (HTTP 400) e alcuni valori contrastano con le descrizioni comuni delle razze. Il bot lo tratta come facoltativo.
- Nei gatti la scala di `grooming` è **invertita** (1 = molta cura); il bot la normalizza.
- Le indicazioni di cura sono generali e derivano da punteggi 1–5: non sostituiscono il parere di un veterinario.
