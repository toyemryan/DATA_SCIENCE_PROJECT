"""Fase 2: pulizia dei record grezzi e costruzione del corpus.

Legge data/raw/{records,agents}.jsonl e le miniature; scrive data/processed/corpus.parquet
(una riga per documento: opere e frammenti di biografia degli artisti) e le statistiche
descrittive in tables/ e figures/.
"""
import hashlib
import json
import os
import re

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
import grafici
from europeana import image_path

LANG_PREF = ["it", "en", "def", "zxx"]
URI = re.compile(r"^(https?://|urn:|#)")
DERIVATA = re.compile(
    r"\b(after|naar|nach|d'apr[eè]s|copia|copy|kopie|copie|school of|scuola|cerchia|circle of|"
    r"workshop|bottega|werkstatt|atelier|follower|seguace|navolger|manner of|maniera|imitator|"
    r"attrib\w*|zugeschrieben|toegeschreven|engrav\w*|incis\w*|stecher|graveur|gestochen|sculps\w*|"
    r"reproduc\w*|riproduz\w*|prent|stich|kupferstich|radierung)\b", re.I)


# --- Funzioni di estrazione dei campi multilingua --------------------------------------
def pick(lang_aware: dict | None, multi=False, max_items=5):
    """Sceglie i valori nella lingua preferita (it > en > def > prima disponibile), scartando le URI."""
    if not lang_aware:
        return [] if multi else ""
    langs = [l for l in LANG_PREF if l in lang_aware] + [l for l in lang_aware if l not in LANG_PREF]
    for l in langs:
        vals = [v.strip() for v in lang_aware[l] if v and not URI.match(v.strip())]
        if vals:
            vals = list(dict.fromkeys(vals))[:max_items]
            return vals if multi else vals[0]
    return [] if multi else ""


def all_langs(lang_aware: dict | None, max_chars=1500) -> str:
    """Descrizione: lingua preferita prima, poi le altre (diverse), fino a max_chars."""
    if not lang_aware:
        return ""
    langs = [l for l in LANG_PREF if l in lang_aware] + [l for l in lang_aware if l not in LANG_PREF]
    parts = []
    for l in langs:
        for v in lang_aware[l]:
            v = v.strip()
            if v and not URI.match(v) and v not in parts:
                parts.append(v)
    return " ".join(parts)[:max_chars]


def artwork_year(r: dict, nascita: int) -> str:
    """Anno dell'opera: il primo anno citato compreso nella vita plausibile dell'artista."""
    texts = list(r.get("year", []))
    texts += [d.get("def", "") for d in r.get("edmTimespanLabel", []) if isinstance(d, dict)]
    texts += r.get("title", []) + r.get("dcCreator", [])
    for t in texts:
        for y in re.findall(r"\b(1[2-9]\d\d)\b", t):
            if nascita + 10 <= int(y) <= nascita + 95:
                return y
    return ""


def _norm_uri(u: str) -> str:
    return u.strip().rstrip("/").replace("https://", "http://")


def _texts(r: dict, fields: list[str]) -> list[str]:
    out = []
    for f in fields:
        v = r.get(f)
        if isinstance(v, dict):                               # *LangAware
            out += [x for vs in v.values() for x in vs]
        elif isinstance(v, list):
            out += [x if isinstance(x, str) else next(iter(x.values()), "") for x in v]
    return [x for x in dict.fromkeys(out) if x and not URI.match(x)]


def verify(r: dict, authority: set[str]) -> tuple[str, str]:
    """Conferma che il record riguardi davvero l'artista cercato.

    Restituisce (ruolo, etichetta): ruolo = 'creatore' | 'altro' | '' (non verificato).
    1. URI di autorità (Europeana, Wikidata, GND, VIAF…) dell'artista tra creatori/contributori;
    2. altrimenti un'etichetta di agente che contiene una variante del nome e nessun falso positivo noto.
    """
    k = r["_artista"]
    creators = {_norm_uri(u) for u in r.get("dcCreator", [])}
    others = {_norm_uri(u) for f in ("dcContributor", "edmAgent") for u in r.get(f, [])}
    pattern = re.compile(r"\b(" + "|".join(re.escape(v) for v in config.ARTISTS[k]["varianti"]) + r")\b", re.I)
    falsi = config.FALSI_POSITIVI.get(k, [])

    def matches(labels):
        return [l for l in labels if pattern.search(l)
                and not any(re.search(r"\b" + re.escape(f) + r"\b", l, re.I) for f in falsi)]

    cre_labels = matches(_texts(r, ["dcCreatorLangAware", "dcCreator"]))
    agent_labels = matches(_texts(r, ["edmAgentLabelLangAware", "edmAgentLabel",
                                      "dcContributorLangAware", "dcContributor"]))
    if creators & authority or cre_labels:
        return "creatore", (cre_labels + agent_labels + [""])[0]
    if others & authority or agent_labels:
        return "altro", (agent_labels + [""])[0]
    return "", ""


def clean_record(r: dict, authority: set[str]) -> dict:
    a = config.ARTISTS[r["_artista"]]
    ruolo, etichetta = verify(r, authority)
    autore = pick(r.get("dcCreatorLangAware")) or next(
        (v for v in r.get("dcCreator", []) if not URI.match(v)), "") or etichetta
    titolo = pick(r.get("dcTitleLangAware")) or (r.get("title") or [""])[0]
    descr = all_langs(r.get("dcDescriptionLangAware"))
    soggetti = pick(r.get("dcSubjectLangAware"), multi=True) + \
        [v for l in ("it", "en") for v in (r.get("edmConceptPrefLabelLangAware") or {}).get(l, [])]
    luoghi = pick(r.get("edmPlaceLabelLangAware"), multi=True, max_items=3)
    tipo = ", ".join(pick(r.get("dcTypeLangAware"), multi=True, max_items=3))
    # diretta = l'artista è il creatore e niente indica copia, bottega, stampa di traduzione o dubbio
    deriv = ruolo != "creatore" or "?" in etichetta or bool(DERIVATA.search(f"{autore} {titolo}"))
    return {
        "verifica": ruolo,
        "doc_id": r["id"], "record_id": r["id"], "tipo_doc": "opera",
        "artista_key": r["_artista"], "artista": a["nome"], "periodo": a["periodo"], "movimento": a["movimento"],
        "titolo": titolo.strip()[:300] or "Senza titolo", "autore": autore.strip()[:200],
        "titoli_tutte_lingue": " | ".join(dict.fromkeys(_texts(r, ["dcTitleLangAware", "title"])))[:1000],
        "anno": artwork_year(r, a["nascita"]), "descrizione": descr,
        "soggetti": "; ".join(dict.fromkeys(soggetti))[:400], "luoghi": "; ".join(luoghi), "tipo": tipo,
        "istituzione": (r.get("dataProvider") or [""])[0], "paese": (r.get("country") or [""])[0],
        "diritti": (r.get("rights") or [""])[0], "link": r.get("guid", "").split("?")[0],
        "attribuzione": "derivata o incerta" if deriv else "diretta",
        "immagine": str(image_path(r["id"])),
    }


def item_text(row) -> str:
    righe = [f"Titolo: {row.titolo}",
             f"Autore: {row.autore or row.artista}",
             f"Artista di riferimento: {row.artista} ({row.movimento}, {row.periodo})"]
    if row.anno:
        righe.append(f"Data: {row.anno}")
    if row.tipo:
        righe.append(f"Tipo: {row.tipo}")
    if row.descrizione:
        righe.append(f"Descrizione: {row.descrizione}")
    if row.soggetti:
        righe.append(f"Soggetti: {row.soggetti}")
    if row.luoghi:
        righe.append(f"Luoghi: {row.luoghi}")
    righe.append(f"Istituzione: {row.istituzione} ({row.paese})")
    return "\n".join(righe)


def artist_docs(agents: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)
    rows = []
    for ag in agents:
        k = ag["_artista"]
        a = config.ARTISTS[k]
        ent = ag.get("entita") or {}
        nascita = (ent.get("dateOfBirth") or [""])[0]
        morte = (ent.get("dateOfDeath") or [""])[0]
        note = pick(ent.get("note"), multi=True, max_items=2)
        intest = f"Artista: {a['nome']} ({nascita} – {morte}). {a['movimento']}, {a['periodo']}. {' '.join(note)}"
        wiki = ag.get("wikipedia") or {}
        chunks = splitter.split_text(wiki["testo"]) if wiki.get("testo") else [""]
        for i, c in enumerate(chunks):
            rows.append({
                "doc_id": f"artista:{k}:{i}", "record_id": "", "tipo_doc": "artista",
                "artista_key": k, "artista": a["nome"], "periodo": a["periodo"], "movimento": a["movimento"],
                "titolo": f"Biografia di {a['nome']}" + (f" ({i + 1}/{len(chunks)})" if len(chunks) > 1 else ""),
                "link": wiki.get("url") or ent.get("id", ""),
                "testo": (intest + "\n" + c).strip(),
            })
    return rows


def to_latex(df: pd.DataFrame, name: str, caption: str):
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLES_DIR / f"{name}.csv")
    cols = "l" + "r" * len(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
             " & ".join([df.index.name or ""] + list(map(str, df.columns))) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append(" & ".join(c.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
                                for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (config.TABLES_DIR / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


def main():
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RECORDS_FILE, encoding="utf-8") as f:
        raw = [json.loads(l) for l in f if l.strip()]
    raw = [r for r in raw if not r.get("_vuoto")]
    with open(config.AGENTS_FILE, encoding="utf-8") as f:
        agents = [json.loads(l) for l in f if l.strip()]
    print(f"Record grezzi: {len(raw)}")

    authority = {}
    for ag in agents:
        ent = ag.get("entita") or {}
        authority[ag["_artista"]] = {_norm_uri(u) for u in [ent.get("id", "")] + ent.get("sameAs", []) if u}

    df = pd.DataFrame([clean_record(r, authority.get(r["_artista"], set())) for r in raw])
    print("Verifica dell'artista:", df["verifica"].replace("", "non verificato").value_counts().to_dict())
    scartati = df[df["verifica"] == ""]
    scartati[["artista_key", "titolo", "autore", "link"]].to_csv(config.TABLES_DIR / "record_scartati.csv",
                                                                 index=False)
    df = df[df["verifica"] != ""]
    print(f"Scartati perché l'artista non è confermato: {len(scartati)} (elenco in tables/record_scartati.csv)")
    n0 = len(df)
    df = df[df["immagine"].map(os.path.exists)]
    print(f"Senza miniatura: {n0 - len(df)}")
    df["img_md5"] = df["immagine"].map(lambda p: hashlib.md5(open(p, "rb").read()).hexdigest())
    n1 = len(df)
    df = df.drop_duplicates(subset=["titolo", "autore", "img_md5"])
    print(f"Duplicati rimossi: {n1 - len(df)}")
    df["testo"] = [item_text(r) for r in df.itertuples()]

    bio = pd.DataFrame(artist_docs(agents))
    corpus = pd.concat([df, bio], ignore_index=True).fillna("")
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(config.CORPUS_FILE, index=False)
    print(f"Corpus: {len(df)} opere + {len(bio)} frammenti di biografia -> {config.CORPUS_FILE}")

    # --- Statistiche descrittive -----------------------------------------------------
    per_periodo = (df.groupby("periodo").agg(artisti=("artista_key", "nunique"), opere=("doc_id", "size"),
                                             con_descrizione=("descrizione", lambda s: int((s != "").sum())),
                                             attribuzione_diretta=("attribuzione", lambda s: int((s == "diretta").sum())))
                   .reindex(config.PERIODS).dropna().astype(int))
    per_periodo.index.name = "Periodo"
    to_latex(per_periodo, "corpus_per_periodo", "Composizione del corpus per periodo")
    per_artista = df.groupby("artista").size().rename("opere").to_frame()
    per_artista.index.name = "Artista"
    to_latex(per_artista.sort_values("opere", ascending=False), "corpus_per_artista", "Opere per artista")
    istituzioni = df["istituzione"].value_counts().head(15).rename("opere").to_frame()
    istituzioni.index.name = "Istituzione"
    to_latex(istituzioni, "corpus_istituzioni", "Le 15 istituzioni che forniscono più record")
    desc_len = df["descrizione"].str.len()
    riepilogo = pd.DataFrame({"valore": {
        "opere": len(df), "artisti": df["artista_key"].nunique(), "frammenti di biografia": len(bio),
        "istituzioni": df["istituzione"].nunique(), "paesi": df["paese"].nunique(),
        "con descrizione": int((desc_len > 0).sum()), "mediana caratteri descrizione": int(desc_len.median()),
        "con anno": int((df["anno"] != "").sum()), "attribuzione diretta": int((df["attribuzione"] == "diretta").sum()),
    }})
    riepilogo.index.name = "Misura"
    to_latex(riepilogo, "corpus_riepilogo", "Riepilogo del corpus")
    print(riepilogo.to_string())
    print(per_periodo.to_string())

    grafici.barh(per_periodo["opere"], "Opere per periodo (in ordine cronologico)", "numero di opere",
                 "corpus_per_periodo.png", sort=False)
    grafici.barh(df.groupby("artista").size(), "Opere per artista", "numero di opere", "corpus_per_artista.png")
    grafici.barh(istituzioni["opere"].rename(lambda s: s[:45]), "Le 15 istituzioni con più record",
                 "numero di opere", "corpus_istituzioni.png")
    fig, ax = grafici.plt.subplots(figsize=(6.4, 3))
    ax.hist(desc_len.clip(upper=1500), bins=40, color=grafici.SERIES[0], edgecolor="white", linewidth=0.5)
    ax.set_title("Lunghezza delle descrizioni (troncata a 1500 caratteri)")
    ax.set_xlabel("caratteri")
    ax.set_ylabel("opere")
    grafici.save(fig, "corpus_lunghezza_descrizioni.png")


if __name__ == "__main__":
    main()
