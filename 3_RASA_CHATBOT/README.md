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

## Telegram (bot privato)
Il bot può rispondere anche su Telegram tramite un connettore personalizzato, [codice/canali/telegram_privato.py](codice/canali/telegram_privato.py). Il connettore fa due controlli prima di passare un messaggio a Rasa:
- **secret token**: all'avvio registra il webhook presso Telegram con un segreto casuale, nuovo a ogni avvio. Telegram lo allega a ogni richiesta, e le richieste senza il segreto corretto vengono respinte con 403, così nessuno può fingersi Telegram. La rotta `/set_webhook` del connettore standard è disattivata (404), perché reimposterebbe il webhook senza segreto.
- **utenti ammessi**: inoltra a Rasa solo i messaggi delle chat ammesse; agli altri risponde "Bot privato" e registra nel log il loro ID.

In questo modo nessun estraneo può consumare le chiamate API.

1. Crea il bot con [@BotFather](https://t.me/BotFather) (`/newbot`) e, per impedire che venga aggiunto ai gruppi, usa `/setjoingroups` → *Disable*.
2. Esponi **solo il webhook** con un URL HTTPS pubblico. Con Tailscale Funnel:
   ```bash
   tailscale funnel --bg --set-path /webhooks/telegram http://127.0.0.1:5005/webhooks/telegram
   ```
   L'URL è `https://<macchina>.<tailnet>.ts.net/webhooks/telegram/webhook` e non cambia tra un avvio e l'altro (per spegnerlo vedi sotto). In alternativa si può usare `ngrok http 5005`, il cui URL gratuito però cambia a ogni avvio.
3. Aggiungi in `3_RASA_CHATBOT/api-key.env`:
   ```
   TELEGRAM_TOKEN=token-di-botfather
   TELEGRAM_UTENTI_AMMESSI=123456789,987654321
   TELEGRAM_WEBHOOK_URL=https://<host-pubblico>/webhooks/telegram/webhook
   ```
4. Avvia:
   ```bash
   cd 3_RASA_CHATBOT/codice
   .venv/bin/rasa run actions                                                   # terminale 1
   .venv/bin/rasa run -m models --credentials credentials_telegram.yml --port 5005   # terminale 2
   ```

Con `TELEGRAM_UTENTI_AMMESSI` vuota il bot rifiuta tutti. Per trovare il tuo ID scrivi al bot e copialo dal log del terminale 2 (riga `Messaggio rifiutato dalla chat …`), oppure chiedilo a @userinfobot. Dopo aver modificato la lista, riavvia il terminale 2. L'ID di un gruppo è negativo (es. `-100…`) e ammetterlo vuol dire ammettere tutti i membri del gruppo.

Il limite delle API resta condiviso tra tutti gli utenti ammessi. Le conversazioni sono tenute in memoria e si perdono al riavvio.

### Spegnere il bot e il Funnel
Con `--bg` il Funnel resta attivo anche dopo aver chiuso il terminale e dopo un riavvio del computer: va spento esplicitamente.
1. Ferma Rasa e l'action server con `Ctrl+C` nei due terminali.
2. Togli l'esposizione pubblica e controlla che non sia rimasto nulla:
   ```bash
   tailscale funnel reset     # rimuove la configurazione Funnel di questa macchina
   tailscale funnel status    # deve risultare vuoto
   ```
   `reset` non toglie solo il webhook: Funnel e `tailscale serve` condividono la stessa configurazione, quindi se usi `tailscale serve` per altri servizi controlla con `tailscale serve status` ed eventualmente riattivali.

Se fermi solo Rasa e lasci acceso il Funnel, l'URL resta raggiungibile ma risponde con un errore, perché dietro non c'è più nessun servizio. Telegram intanto conserva i messaggi non consegnati per un massimo di 24 ore e li recapita al riavvio successivo.

## Test
```bash
cd 3_RASA_CHATBOT/codice
.venv/bin/python -m pytest tests                          # logica: budget, rate limit, cura, form, filtro Telegram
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
  credentials_telegram.yml   solo il canale Telegram privato
  canali/telegram_privato.py connettore Telegram con lista di utenti ammessi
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
