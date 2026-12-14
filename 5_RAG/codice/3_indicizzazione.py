"""Fase 3: calcolo degli embedding e creazione dell'archivio vettoriale Chroma.

Collezioni (in data/processed/chroma/, distanza coseno):
  - testi:    opere + frammenti di biografia, embedding multilingual-e5
  - immagini: una voce per opera, embedding CLIP dell'immagine
Gli embedding sono salvati in data/processed/embeddings/ e riusati: una seconda esecuzione
calcola solo quelli dei documenti nuovi.
"""
import json
import time

import chromadb
import numpy as np
import pandas as pd

import config
from embeddings import ClipEmbeddings, E5Embeddings

META_COLS = ["record_id", "tipo_doc", "artista_key", "artista", "periodo", "movimento", "titolo", "autore",
             "anno", "istituzione", "paese", "diritti", "link", "attribuzione", "immagine"]


def cached_embeddings(name: str, ids: list[str], compute) -> np.ndarray:
    """Riusa gli embedding già calcolati (per id) e calcola solo quelli mancanti."""
    config.EMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vec_f, ids_f = config.EMB_CACHE_DIR / f"{name}.npy", config.EMB_CACHE_DIR / f"{name}_ids.json"
    cache = {}
    if vec_f.exists():
        cache = dict(zip(json.loads(ids_f.read_text()), np.load(vec_f)))
    missing = [i for i in ids if i not in cache]
    if missing:
        t = time.time()
        print(f"[{name}] calcolo {len(missing)} embedding ({len(ids) - len(missing)} in cache)")
        for i, v in zip(missing, compute(missing)):
            cache[i] = np.asarray(v, dtype=np.float32)
        print(f"[{name}] fatto in {time.time() - t:.0f} s")
        np.save(vec_f, np.stack(list(cache.values())))
        ids_f.write_text(json.dumps(list(cache.keys())))
    return np.stack([cache[i] for i in ids])


def build_collection(client, name, ids, vectors, metadatas, documents):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    for s in range(0, len(ids), 2000):
        col.add(ids=ids[s:s + 2000], embeddings=vectors[s:s + 2000].tolist(),
                metadatas=metadatas[s:s + 2000], documents=documents[s:s + 2000])
    return col


def main():
    corpus = pd.read_parquet(config.CORPUS_FILE)
    for c in META_COLS:
        if c not in corpus:
            corpus[c] = ""
    corpus[META_COLS] = corpus[META_COLS].fillna("").astype(str)
    opere = corpus[corpus["tipo_doc"] == "opera"]
    print(f"Corpus: {len(corpus)} documenti, di cui {len(opere)} opere con immagine")

    text_emb = E5Embeddings()
    by_id = dict(zip(corpus["doc_id"], corpus["testo"]))
    t_vec = cached_embeddings("testi", corpus["doc_id"].tolist(),
                              lambda ids: text_emb.embed_documents([by_id[i] for i in ids]))

    clip = ClipEmbeddings()
    img_by_id = dict(zip(opere["record_id"], opere["immagine"]))
    i_vec = cached_embeddings("immagini", opere["record_id"].tolist(),
                              lambda ids: clip.embed_image([img_by_id[i] for i in ids], progress=True))

    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    testi = build_collection(client, "testi", corpus["doc_id"].tolist(), t_vec,
                             corpus[META_COLS].to_dict("records"), corpus["testo"].tolist())
    immagini = build_collection(client, "immagini", opere["record_id"].tolist(), i_vec,
                                opere[META_COLS].to_dict("records"), opere["titolo"].tolist())
    print(f"Chroma: testi={testi.count()} (attesi {len(corpus)}), immagini={immagini.count()} (attesi {len(opere)})")

    # --- Controlli di coerenza ----------------------------------------------------------------
    def show(title, res):
        print(f"\n{title}")
        for m, d in zip(res["metadatas"][0], res["distances"][0]):
            print(f"  {1 - d:.3f}  {m['artista']:28s} | {m['titolo'][:70]}")

    show("[testi] 'Canaletto Venezia'",
         testi.query(query_embeddings=[text_emb.embed_query("Canaletto Venezia")], n_results=5))
    show("[immagini] 'veduta di Venezia con gondole'",
         immagini.query(query_embeddings=[clip.embed_query("veduta di Venezia con gondole")], n_results=5))
    first = opere.iloc[0]
    res = immagini.query(query_embeddings=[i_vec[0].tolist()], n_results=1)
    print(f"\n[immagini] vicino più prossimo di {first['record_id']}: {res['ids'][0][0]} "
          f"-> {'OK' if res['ids'][0][0] == first['record_id'] else 'ERRORE'}")


if __name__ == "__main__":
    main()
