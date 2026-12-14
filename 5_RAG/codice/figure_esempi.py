"""Figure di esempio per la relazione: miniature restituite dal retrieval per immagini.

  - figures/esempio_testo_immagine.png    domanda testuale → immagini (CLIP multilingua)
  - figures/esempio_immagine_immagine.png immagine di un'opera → opere più simili (esclusa sé stessa)
"""
import argparse
import textwrap

import chromadb
from PIL import Image

import config
import grafici
from embeddings import ClipEmbeddings


def montage(items, title, name, query_img=None):
    n = len(items) + (1 if query_img else 0)
    fig, axes = grafici.plt.subplots(1, n, figsize=(2.0 * n, 2.9))
    axes = list(axes)
    if query_img:
        ax = axes.pop(0)
        with Image.open(query_img) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title("immagine di partenza", fontsize=7, color=grafici.TEXT, loc="center", fontweight="bold")
        ax.axis("off")
    for ax, (m, score) in zip(axes, items):
        with Image.open(m["immagine"]) as im:
            ax.imshow(im.convert("RGB"))
        ax.axis("off")
        label = textwrap.shorten(m["titolo"], 38, placeholder="…")
        ax.set_title(f"{m['artista']}\n{textwrap.fill(label, 22)}\nsim. {score:.2f}",
                     fontsize=6.5, color=grafici.TEXT_2, loc="center", fontweight="normal")
    fig.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold", color=grafici.TEXT)
    fig.tight_layout()
    grafici.save(fig, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", default="veduta di Venezia con gondole")
    ap.add_argument("--record", default="/90402/SK_A_2964", help="id del record per l'esempio immagine→immagine")
    args = ap.parse_args()

    col = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection("immagini")
    clip = ClipEmbeddings()

    res = col.query(query_embeddings=[clip.embed_query(args.query)], n_results=5, include=["metadatas", "distances"])
    montage(list(zip(res["metadatas"][0], [1 - d for d in res["distances"][0]])),
            f"Domanda testuale → immagini (CLIP): «{args.query}»", "esempio_testo_immagine.png")

    got = col.get(ids=[args.record], include=["embeddings", "metadatas"])
    res = col.query(query_embeddings=[got["embeddings"][0].tolist()], n_results=6, include=["metadatas", "distances"])
    items = [(m, 1 - d) for rid, m, d in zip(res["ids"][0], res["metadatas"][0], res["distances"][0])
             if rid != args.record][:5]
    q = got["metadatas"][0]
    montage(items, f"Immagine → immagini: {q['artista']}, «{textwrap.shorten(q['titolo'], 50)}»",
            "esempio_immagine_immagine.png", query_img=q["immagine"])
    print("Figure salvate in", config.FIGURES_DIR)


if __name__ == "__main__":
    main()
