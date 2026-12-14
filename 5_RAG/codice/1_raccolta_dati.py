"""Fase 1: raccolta di record, entità degli artisti e miniature da Europeana.

Esempi:
    python 1_raccolta_dati.py --dry-run                 # solo conteggi per artista
    python 1_raccolta_dati.py --artists canaletto giotto
    python 1_raccolta_dati.py                           # tutti gli artisti di config.ARTISTS
La raccolta è riprendibile: artisti, entità e immagini già scaricati vengono saltati.
"""
import argparse
import json

import config
from europeana import Europeana, download_thumbnails, wikipedia_bio


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--artists", nargs="*", help="chiavi di config.ARTISTS (predefinito: tutti)")
    ap.add_argument("--cap", type=int, default=config.CAP_PER_ARTIST, help="massimo record per artista")
    ap.add_argument("--dry-run", action="store_true", help="mostra solo i conteggi, non scarica nulla")
    ap.add_argument("--no-images", action="store_true", help="non scaricare le miniature")
    ap.add_argument("--no-wikipedia", action="store_true", help="non scaricare le biografie da Wikipedia")
    args = ap.parse_args()

    keys = args.artists or list(config.ARTISTS)
    unknown = [k for k in keys if k not in config.ARTISTS]
    if unknown:
        ap.error(f"artisti sconosciuti: {unknown}. Disponibili: {', '.join(config.ARTISTS)}")

    api = Europeana()
    config.DATA_RAW.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        tot = 0
        for k in keys:
            n = api.count(api.artist_query(config.ARTISTS[k]["varianti"]))
            tot += min(n, args.cap)
            print(f"{k:24s} {n:6d} risultati  -> {min(n, args.cap)} scaricati")
        print(f"Totale stimato (prima della deduplicazione): {tot}")
        return

    # --- Record -------------------------------------------------------------------
    records = load_jsonl(config.RECORDS_FILE)
    done = {r["_artista"] for r in records}
    seen = {r["id"] for r in records}
    for k in keys:
        if k in done:
            print(f"[record] {k}: già raccolto, salto")
            continue
        a = config.ARTISTS[k]
        new = []
        for it in api.search(api.artist_query(a["varianti"]), args.cap):
            if it["id"] in seen:          # lo stesso record può corrispondere a due artisti
                continue
            seen.add(it["id"])
            it["_artista"] = k
            new.append(it)
        # segnaposto per ricordare che l'artista è stato processato anche se senza risultati
        if not new:
            new = [{"id": f"__vuoto__{k}", "_artista": k, "_vuoto": True}]
        append_jsonl(config.RECORDS_FILE, new)
        print(f"[record] {k}: {sum(not r.get('_vuoto') for r in new)} nuovi")

    # --- Entità degli artisti + biografia da Wikipedia --------------------------------
    agents = load_jsonl(config.AGENTS_FILE)
    have = {a["_artista"] for a in agents}
    for k in keys:
        if k in have:
            continue
        a = config.ARTISTS[k]
        ent = api.find_agent(a["nome"], a["nascita"]) or {}
        row = {"_artista": k, "entita": ent, "wikipedia": None}
        wd = [u for u in ent.get("sameAs", []) if "wikidata.org" in u]
        if wd and not args.no_wikipedia:
            try:
                row["wikipedia"] = wikipedia_bio(wd[0])
            except Exception as e:  # una biografia mancante non deve fermare la raccolta
                print(f"[wikipedia] {k}: {e}")
        append_jsonl(config.AGENTS_FILE, [row])
        print(f"[entità] {k}: {'trovata' if ent else 'NON trovata'}"
              f"{', biografia ' + str(len(row['wikipedia']['testo'])) + ' caratteri' if row['wikipedia'] else ''}")

    # --- Biografie mancanti (es. errori 429 in un'esecuzione precedente) ----------------------
    if not args.no_wikipedia:
        agents = load_jsonl(config.AGENTS_FILE)
        changed = False
        for row in agents:
            wd = [u for u in (row.get("entita") or {}).get("sameAs", []) if "wikidata.org" in u]
            if row["_artista"] in keys and row.get("wikipedia") is None and wd and not row.get("_no_itwiki"):
                try:
                    row["wikipedia"] = wikipedia_bio(wd[0])
                    row["_no_itwiki"] = row["wikipedia"] is None
                    changed = True
                    print(f"[wikipedia] {row['_artista']}: "
                          f"{len(row['wikipedia']['testo']) if row['wikipedia'] else 0} caratteri")
                except Exception as e:
                    print(f"[wikipedia] {row['_artista']}: {e}")
        if changed:
            tmp = config.AGENTS_FILE.with_suffix(".tmp")
            tmp.unlink(missing_ok=True)
            append_jsonl(tmp, agents)
            tmp.replace(config.AGENTS_FILE)

    # --- Miniature ----------------------------------------------------------------------
    if not args.no_images:
        records = [r for r in load_jsonl(config.RECORDS_FILE) if not r.get("_vuoto") and r["_artista"] in keys]
        pairs = [(r["id"], r["edmPreview"][0]) for r in records if r.get("edmPreview")]
        ok = download_thumbnails(pairs)
        print(f"[miniature] {ok}/{len(pairs)} su disco in {config.IMAGES_DIR}")


if __name__ == "__main__":
    main()
