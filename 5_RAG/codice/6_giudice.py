"""Fase 6: valutazione delle risposte con un LLM come giudice (LLM-as-a-judge).

Legge data/processed/risposte_<modello>.json, scritto da `5_valutazione.py --generazione`,
e chiede a un modello di un'altra famiglia (predefinito qwen3:14b, solo testo) di giudicare
ogni risposta rispetto al contesto testuale che il generatore ha ricevuto:

    fedeltà      1-5  ogni affermazione è sostenuta dal contesto (5 = nessuna aggiunta)
    pertinenza   1-5  la risposta affronta la domanda
    citazioni    1-5  le fonti citate [n]/[Bn] sostengono davvero ciò che viene affermato
    affermazioni_non_supportate   elenco delle frasi non sostenute dal contesto

Il giudice non sa quale modello ha scritto la risposta. Le descrizioni del contenuto delle
immagini non sono verificabili da un modello solo testo e vengono escluse dal giudizio.

    python 6_giudice.py gemma3:4b gemma3:12b
    python 6_giudice.py gemma3:12b --giudice qwen3:14b
"""
import argparse
import json
import time

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

import config

SYSTEM = """Sei un valutatore rigoroso di sistemi RAG (Retrieval-Augmented Generation) sulla storia dell'arte.
Ricevi una DOMANDA, il CONTESTO dato al sistema (schede di opere numerate [1], [2], ... e frammenti di
biografie [B1], [B2]) e la RISPOSTA del sistema. Valuti solo in base al contesto, non alle tue conoscenze:
un'affermazione vera ma assente dal contesto è comunque NON supportata.

Criteri, ciascuno da 1 (pessimo) a 5 (ottimo):
- fedelta: ogni affermazione della risposta è sostenuta dal contesto. 5 = nessuna affermazione non supportata;
  4 = un dettaglio secondario non supportato; 3 = alcuni dettagli; 2 = errori importanti (autore, opera,
  luogo, data sbagliati o inventati); 1 = risposta in gran parte inventata o in contraddizione con il contesto.
- pertinenza: la risposta affronta la domanda. Se il contesto non contiene la risposta, una risposta che lo
  dichiara chiaramente è pertinente.
- citazioni: le citazioni [n] e [Bn] rimandano a fonti che sostengono davvero l'affermazione a cui sono
  attaccate. Citazioni a fonti sbagliate, attribuzioni scambiate o citazioni non numeriche abbassano il voto.

Il sistema vede anche le immagini delle prime tre opere, che tu non vedi: le descrizioni del contenuto
visivo di quelle immagini (colori, figure, composizione) NON vanno considerate non supportate, a meno che
contraddicano le schede.

In "affermazioni_non_supportate" riporta, brevemente, ogni affermazione non sostenuta dal contesto
(lista vuota se non ce ne sono). In "motivazione" spiega il giudizio in una o due frasi, in italiano."""

SCHEMA = {
    "type": "object",
    "properties": {
        "affermazioni_non_supportate": {"type": "array", "items": {"type": "string"}},
        "motivazione": {"type": "string"},
        "fedelta": {"type": "integer", "minimum": 1, "maximum": 5},
        "pertinenza": {"type": "integer", "minimum": 1, "maximum": 5},
        "citazioni": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["affermazioni_non_supportate", "motivazione", "fedelta", "pertinenza", "citazioni"],
}
CRITERI = ["fedelta", "pertinenza", "citazioni"]


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def judge(llm: ChatOllama, r: dict, fallback: ChatOllama | None = None) -> dict:
    """Giudizio in JSON. Se il ragionamento esaurisce i token e la risposta è vuota o non valida,
    si ripete la richiesta senza ragionamento (fallback) e lo si segnala nella tabella."""
    prompt = (f"DOMANDA: {r['domanda']}\n\nCONTESTO\n{r['contesto']}\n\n"
              f"RISPOSTA DEL SISTEMA\n{r['risposta']}\n\nValuta la risposta.")
    msgs = [SystemMessage(SYSTEM), HumanMessage(prompt)]
    for model, ripiego in ((llm, False), (fallback, True)):
        if model is None:
            continue
        try:
            g = json.loads(model.invoke(msgs).content)
            return {**{k: g[k] for k in SCHEMA["required"]}, "ripiego": ripiego}
        except (json.JSONDecodeError, KeyError):
            continue
    raise RuntimeError(f"giudizio non valido per: {r['domanda']}")


def run(model: str, llm: ChatOllama, giudice: str, fallback: ChatOllama | None = None) -> pd.DataFrame:
    src = config.DATA_PROCESSED / f"risposte_{slug(model)}.json"
    risposte = json.loads(src.read_text(encoding="utf-8"))
    rows, md = [], [f"# Giudizi di {giudice} sulle risposte di {model}\n"]
    for r in risposte:
        start = time.time()
        g = judge(llm, r, fallback)
        rows.append({"domanda": r["domanda"], "tipo": r["tipo"], **{c: g[c] for c in CRITERI},
                     "n_non_supportate": len(g["affermazioni_non_supportate"]),
                     "secondi_giudice": round(time.time() - start, 1), "senza_ragionamento": g["ripiego"]})
        md.append(f"## {r['domanda']}\n\nfedeltà {g['fedelta']}, pertinenza {g['pertinenza']}, "
                  f"citazioni {g['citazioni']}. {g['motivazione']}\n\n**Risposta**\n\n{r['risposta'].strip()}\n\n"
                  "**Affermazioni non supportate**\n\n"
                  + ("\n".join(f"- {a}" for a in g["affermazioni_non_supportate"]) or "- nessuna") + "\n")
        print(f"  F{g['fedelta']} P{g['pertinenza']} C{g['citazioni']} {rows[-1]['secondi_giudice']:5.0f} s"
              f"{' (ripiego)' if g['ripiego'] else ''}  {r['domanda'][:60]}", flush=True)
        pd.DataFrame(rows).to_csv(config.TABLES_DIR / f"giudizio_{slug(model)}.csv", index=False)
    (config.TABLES_DIR / f"giudizio_{slug(model)}.md").write_text("\n".join(md), encoding="utf-8")
    df = pd.DataFrame(rows)
    df.to_csv(config.TABLES_DIR / f"giudizio_{slug(model)}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelli", nargs="+", help="modelli generatori di cui giudicare le risposte")
    ap.add_argument("--giudice", default="qwen3:14b")
    ap.add_argument("--no-reasoning", action="store_true", help="giudice senza ragionamento (più veloce, meno accurato)")
    args = ap.parse_args()
    # reasoning=True: qwen3 ragiona prima di rispondere nel formato JSON richiesto. Senza ragionamento
    # il giudice segnalava come "non supportate" anche frasi copiate alla lettera dalle schede.
    # num_predict limita ragionamento + risposta: senza limite, in qualche caso il ragionamento
    # non terminava (oltre 40 minuti) e la risposta JSON restava vuota.
    opts = dict(model=args.giudice, base_url=config.OLLAMA_URL, temperature=0, num_ctx=16384, format=SCHEMA)
    llm = ChatOllama(**opts, reasoning=not args.no_reasoning, num_predict=6000)
    fallback = None if args.no_reasoning else ChatOllama(**opts, reasoning=False, num_predict=1500)
    sintesi = []
    for model in args.modelli:
        print(f"Risposte di {model}:")
        df = run(model, llm, args.giudice, fallback)
        for tipo in ("tutte", "fattuale", "visiva"):
            d = df if tipo == "tutte" else df[df["tipo"] == tipo]
            sintesi.append({"generatore": model, "domande": f"{tipo} ({len(d)})",
                            **{c: round(d[c].mean(), 2) for c in CRITERI},
                            "risposte senza aggiunte": round((d["n_non_supportate"] == 0).mean(), 3),
                            "ripieghi": int(d["senza_ragionamento"].sum())})
    s = pd.DataFrame(sintesi)
    s.to_csv(config.TABLES_DIR / "giudizio_confronto.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
