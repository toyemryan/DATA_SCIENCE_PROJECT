"""Fase 5: valutazione del retrieval e (facoltativo) della generazione.

Retrieval, sulle domande di test_set.json (rilevante = record di uno degli artisti attesi):
    solo testo (e5) vs solo immagini (CLIP testo→immagine) vs fusione RRF: Hit@1, Hit@5, MRR@10.
Immagine→immagine (leave-one-out): per N opere scelte a caso si cerca con la loro immagine,
    escludendo l'opera stessa; rilevante = altra opera dello stesso artista.
Generazione (--generazione N, richiede Ollama): risposte salvate in tables/risposte_<modello>.md
    con controlli automatici (citazioni presenti e valide, artista atteso nominato, tempo), più
    data/processed/risposte_<modello>.json con il contesto, letto da 6_giudice.py.

Con --modello si cambia l'LLM (traduzione per BM25 e generazione); tutti i file di output hanno
il nome del modello come suffisso (es. tables/valutazione_retrieval_gemma3-12b.csv).

    python 5_valutazione.py                                   # solo retrieval
    python 5_valutazione.py --generazione 32 --modello gemma3:12b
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


MODES = ["testo", "immagini", "bm25", "bm25 + traduzione", "testo + immagini",
         "ibrido (bm25 peso 1)", "ibrido (bm25 peso 0,5)"]


def eval_text_queries(rag: ArtRAG, tests: list[dict], tag: str = "") -> pd.DataFrame:
    rows = []
    per_mode = {m: [] for m in MODES}
    t_trad = []
    for t in tests:
        q = t["domanda"]
        testi = rag.testi.similarity_search(q, k=K, filter={"tipo_doc": "opera"})
        imgs = rag.immagini.similarity_search(q, k=K)
        bm25 = rag.search_bm25(q, k=K, translate=False)
        start = time.time()
        bm25_tr = rag.search_bm25(q, k=K, translate=True)
        t_trad.append(time.time() - start)

        def fuse(*lists, weights=None):
            return [d for _, _, d in rag.rrf(*lists, weights=weights)][:K]

        docs = {"testo": testi, "immagini": imgs, "bm25": bm25, "bm25 + traduzione": bm25_tr,
                "testo + immagini": fuse(testi, imgs),
                "ibrido (bm25 peso 1)": fuse(testi, imgs, bm25_tr),
                "ibrido (bm25 peso 0,5)": fuse(testi, imgs, bm25_tr, weights=[1, 1, 0.5])}
        for mode in MODES:
            per_mode[mode].append([d.metadata["artista_key"] for d in docs[mode]])
    print(f"Traduzione + BM25: {np.mean(t_trad):.1f} s in media per domanda "
          f"(0 s se la traduzione è già in cache)")
    for tipo in ("tutte", "fattuale", "visiva"):
        idx = [i for i, t in enumerate(tests) if tipo == "tutte" or t["tipo"] == tipo]
        for mode, ranks in per_mode.items():
            m = metrics([ranks[i] for i in idx], [tests[i]["attesi"] for i in idx])
            rows.append({"domande": f"{tipo} ({len(idx)})", "retrieval": mode, **m})
    # dettaglio per domanda (utile per l'analisi degli errori nella relazione)
    det = pd.DataFrame([{"domanda": t["domanda"], "tipo": t["tipo"], "attesi": ", ".join(t["attesi"]),
                         **{f"top3 {m}": ", ".join(per_mode[m][i][:3]) for m in per_mode}}
                        for i, t in enumerate(tests)])
    det.to_csv(config.TABLES_DIR / f"valutazione_dettaglio_domande{tag}.csv", index=False)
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


def slug(model: str) -> str:
    return model.replace(":", "-").replace("/", "-")


def eval_generation(rag: ArtRAG, tests: list[dict], n: int, model: str) -> pd.DataFrame:
    rows, md, dump = [], [f"# Risposte generate ({model})\n"], []
    for t in tests[:n]:
        start = time.time()
        res = rag.ask(t["domanda"])
        dt = time.time() - start
        ans = res["risposta"]
        rows.append({"domanda": t["domanda"], "tipo": t["tipo"], "secondi": round(dt, 1),
                     **check_answer(ans, t["attesi"], len(res["fonti"]), len(res["bio"]))})
        dump.append({"domanda": t["domanda"], "tipo": t["tipo"], "attesi": t["attesi"], "secondi": round(dt, 1),
                     "contesto": rag.contesto(res["fonti"], res["bio"]), "risposta": ans,
                     "fonti": [d.metadata["record_id"] for d in res["fonti"]]})
        md.append(f"## {t['domanda']}\n\n*Attesi: {', '.join(t['attesi'])} — {dt:.0f} s*\n\n{ans.strip()}\n\n"
                  + "\n".join(f"- [{i}] {d.metadata['titolo'][:90]} — {d.metadata['artista']} ({d.metadata['link']})"
                              for i, d in enumerate(res["fonti"], 1)) + "\n")
        print(f"  {dt:5.0f} s  {t['domanda'][:60]}")
    (config.TABLES_DIR / f"risposte_{slug(model)}.md").write_text("\n".join(md), encoding="utf-8")
    (config.DATA_PROCESSED / f"risposte_{slug(model)}.json").write_text(
        json.dumps(dump, ensure_ascii=False, indent=1), encoding="utf-8")
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, nome: str = "valutazione_retrieval.png"):
    """Due pannelli (Hit@5 e MRR@10) con una barra per tipo di retrieval, su tutte le domande."""
    d = df[df["domande"].str.startswith("tutte")].set_index("retrieval").reindex(MODES)
    fig, axes = grafici.plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    y = np.arange(len(d))[::-1]
    for ax, col in zip(axes, ["Hit@5", "MRR@10"]):
        ax.barh(y, d[col].values, color=grafici.SERIES[0], height=0.65)
        for yi, v in zip(y, d[col].values):
            ax.text(v + 0.01, yi, f"{v:.2f}".replace(".", ","), va="center", fontsize=7, color=grafici.TEXT_2)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(grafici.plt.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
        ax.set_title(col)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, d.index)
    fig.suptitle("Retrieval su tutte le 32 domande", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout()
    grafici.save(fig, nome)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--immagini", type=int, default=300, help="opere per il test immagine→immagine")
    ap.add_argument("--generazione", type=int, default=0, help="domande da far rispondere all'LLM (0 = nessuna)")
    ap.add_argument("--modello", default=config.LLM_MODEL, help="LLM Ollama per traduzione e risposte")
    ap.add_argument("--no-retrieval", action="store_true", help="salta la valutazione del retrieval")
    args = ap.parse_args()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_" + slug(args.modello)

    tests = json.loads(config.TEST_SET_FILE.read_text(encoding="utf-8"))
    rag = ArtRAG(llm_model=args.modello, load_llm=args.generazione > 0)
    if not args.no_retrieval:
        retrieval(rag, tests, args.immagini, tag)
    if args.generazione:
        g = eval_generation(rag, tests, args.generazione, args.modello)
        g.to_csv(config.TABLES_DIR / f"valutazione_generazione_{slug(args.modello)}.csv", index=False)
        print(g.to_string(index=False))
        print(f"Tempo medio: {g['secondi'].mean():.0f} s; citazioni valide: {g['citazioni_valide'].mean():.0%}; "
              f"artista atteso nominato: {g['artista_nominato'].mean():.0%}")


def retrieval(rag: ArtRAG, tests: list[dict], n_immagini: int, tag: str):
    df = eval_text_queries(rag, tests, tag)
    df = pd.concat([df, pd.DataFrame([eval_image_queries(rag, n_immagini)])], ignore_index=True)
    df.to_csv(config.TABLES_DIR / f"valutazione_retrieval{tag}.csv", index=False)
    pd.options.display.float_format = "{:.3f}".format
    print(df.to_string(index=False))
    plot(df, f"valutazione_retrieval{tag}.png")


if __name__ == "__main__":
    main()
