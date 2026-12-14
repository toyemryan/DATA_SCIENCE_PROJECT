"""Fase 5: valutazione del retrieval e (facoltativo) della generazione.

Retrieval, sulle domande di test_set.json (rilevante = record di uno degli artisti attesi):
    solo testo (e5) vs solo immagini (CLIP testo→immagine) vs fusione RRF: Hit@1, Hit@5, MRR@10.
Immagine→immagine (leave-one-out): per N opere scelte a caso si cerca con la loro immagine,
    escludendo l'opera stessa; rilevante = altra opera dello stesso artista.
Generazione (--generazione N, richiede Ollama): risposte salvate in tables/risposte_generate.md
    con controlli automatici (citazioni presenti e valide, artista atteso nominato, tempo).

    python 5_valutazione.py                 # solo retrieval
    python 5_valutazione.py --generazione 8
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd

import config
import grafici
from rag import ArtRAG

K = 10


def metrics(ranked_artists: list[list[str]], attesi: list[list[str]]) -> dict:
    hit1, hit5, rr = [], [], []
    for ranks, att in zip(ranked_artists, attesi):
        pos = next((i for i, a in enumerate(ranks[:K]) if a in att), None)
        hit1.append(pos == 0)
        hit5.append(pos is not None and pos < 5)
        rr.append(0.0 if pos is None else 1.0 / (pos + 1))
    return {"Hit@1": float(np.mean(hit1)), "Hit@5": float(np.mean(hit5)), "MRR@10": float(np.mean(rr))}


def eval_text_queries(rag: ArtRAG, tests: list[dict]) -> pd.DataFrame:
    rows = []
    per_mode = {"testo": [], "immagini": [], "fusione": []}
    for t in tests:
        q = t["domanda"]
        testi = rag.testi.similarity_search(q, k=K, filter={"tipo_doc": "opera"})
        imgs = rag.immagini.similarity_search(q, k=K)
        fused = [d for _, _, d in rag.rrf(testi, imgs)][:K]
        for mode, docs in (("testo", testi), ("immagini", imgs), ("fusione", fused)):
            per_mode[mode].append([d.metadata["artista_key"] for d in docs])
    for tipo in ("tutte", "fattuale", "visiva"):
        idx = [i for i, t in enumerate(tests) if tipo == "tutte" or t["tipo"] == tipo]
        for mode, ranks in per_mode.items():
            m = metrics([ranks[i] for i in idx], [tests[i]["attesi"] for i in idx])
            rows.append({"domande": f"{tipo} ({len(idx)})", "retrieval": mode, **m})
    # dettaglio per domanda (utile per l'analisi degli errori nella relazione)
    det = pd.DataFrame([{"domanda": t["domanda"], "tipo": t["tipo"], "attesi": ", ".join(t["attesi"]),
                         **{f"top3 {m}": ", ".join(per_mode[m][i][:3]) for m in per_mode}}
                        for i, t in enumerate(tests)])
    det.to_csv(config.TABLES_DIR / "valutazione_dettaglio_domande.csv", index=False)
    return pd.DataFrame(rows)


def eval_image_queries(rag: ArtRAG, n: int, seed: int = 42) -> dict:
    """Leave-one-out sugli embedding già indicizzati (nessun ricalcolo CLIP)."""
    col = rag.immagini._collection
    got = col.get(include=["embeddings", "metadatas"])
    ids, metas, vecs = got["ids"], got["metadatas"], np.asarray(got["embeddings"])
    # solo artisti con almeno 5 opere, altrimenti non esistono "altre opere" da trovare
    counts = pd.Series([m["artista_key"] for m in metas]).value_counts()
    eligible = [i for i, m in enumerate(metas) if counts[m["artista_key"]] >= 5]
    sample = np.random.default_rng(seed).choice(eligible, size=min(n, len(eligible)), replace=False)
    ranked, attesi = [], []
    for i in sample:
        res = col.query(query_embeddings=[vecs[i].tolist()], n_results=K + 1, include=["metadatas"])
        ranks = [m["artista_key"] for rid, m in zip(res["ids"][0], res["metadatas"][0]) if rid != ids[i]][:K]
        ranked.append(ranks)
        attesi.append([metas[i]["artista_key"]])
    return {"domande": f"immagine→immagine ({len(sample)})", "retrieval": "immagini (CLIP)",
            **metrics(ranked, attesi)}


def check_answer(ans: str, attesi: list[str], n_fonti: int, n_bio: int) -> dict:
    """Citazioni [n] e [Bn] presenti e tutte riferite a fonti esistenti; artista atteso nominato."""
    cit = re.findall(r"\[(B?)(\d+)\]", ans)
    valide = all(1 <= int(n) <= (n_bio if b else n_fonti) for b, n in cit)
    nomi = [v.lower() for a in attesi for v in config.ARTISTS[a]["varianti"] + [config.ARTISTS[a]["nome"]]]
    return {"citazioni": len(cit), "citazioni_valide": bool(cit) and valide,
            "artista_nominato": any(nm in ans.lower() for nm in nomi)}


def eval_generation(rag: ArtRAG, tests: list[dict], n: int) -> pd.DataFrame:
    rows, md = [], ["# Risposte generate\n"]
    for t in tests[:n]:
        start = time.time()
        res = rag.ask(t["domanda"])
        dt = time.time() - start
        ans = res["risposta"]
        rows.append({"domanda": t["domanda"], "secondi": round(dt, 1),
                     **check_answer(ans, t["attesi"], len(res["fonti"]), len(res["bio"]))})
        md.append(f"## {t['domanda']}\n\n*Attesi: {', '.join(t['attesi'])} — {dt:.0f} s*\n\n{ans.strip()}\n\n"
                  + "\n".join(f"- [{i}] {d.metadata['titolo'][:90]} — {d.metadata['artista']} ({d.metadata['link']})"
                              for i, d in enumerate(res["fonti"], 1)) + "\n")
        print(f"  {dt:5.0f} s  {t['domanda'][:60]}")
    (config.TABLES_DIR / "risposte_generate.md").write_text("\n".join(md), encoding="utf-8")
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame):
    d = df[df["domande"].str.startswith("tutte")].set_index("retrieval")[["Hit@1", "Hit@5", "MRR@10"]]
    fig, ax = grafici.plt.subplots(figsize=(6.4, 3))
    x = np.arange(len(d.columns))
    w = 0.26
    for j, (mode, row) in enumerate(d.iterrows()):
        ax.bar(x + (j - 1) * w, row.values, width=w - 0.02, color=grafici.SERIES[j], label=mode)
    ax.set_xticks(x, d.columns)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.set_title("Retrieval: testo, immagini e fusione (tutte le domande)")
    ax.legend(frameon=False, ncols=3, loc="upper left", bbox_to_anchor=(0, -0.12))
    grafici.save(fig, "valutazione_retrieval.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--immagini", type=int, default=300, help="opere per il test immagine→immagine")
    ap.add_argument("--generazione", type=int, default=0, help="domande da far rispondere all'LLM (0 = nessuna)")
    args = ap.parse_args()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    tests = json.loads(config.TEST_SET_FILE.read_text(encoding="utf-8"))
    rag = ArtRAG(load_llm=args.generazione > 0)
    df = eval_text_queries(rag, tests)
    df = pd.concat([df, pd.DataFrame([eval_image_queries(rag, args.immagini)])], ignore_index=True)
    df.to_csv(config.TABLES_DIR / "valutazione_retrieval.csv", index=False)
    pd.options.display.float_format = "{:.3f}".format
    print(df.to_string(index=False))
    plot(df)

    if args.generazione:
        g = eval_generation(rag, tests, args.generazione)
        g.to_csv(config.TABLES_DIR / "valutazione_generazione.csv", index=False)
        print(g.to_string(index=False))
        print(f"Tempo medio: {g['secondi'].mean():.0f} s; citazioni valide: {g['citazioni_valide'].mean():.0%}; "
              f"artista atteso nominato: {g['artista_nominato'].mean():.0%}")


if __name__ == "__main__":
    main()
