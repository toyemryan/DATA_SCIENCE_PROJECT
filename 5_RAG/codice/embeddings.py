"""Wrapper LangChain per i modelli di embedding (testo: multilingual-e5; immagini: CLIP)."""
from functools import cached_property

from langchain_core.embeddings import Embeddings
from PIL import Image
from sentence_transformers import SentenceTransformer

import config


class E5Embeddings(Embeddings):
    """multilingual-e5 richiede i prefissi 'passage: ' e 'query: '."""

    def __init__(self, model_name: str = config.TEXT_EMB_MODEL, batch_size: int = 32):
        self.model = SentenceTransformer(model_name, device="cpu")
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode([f"passage: {t}" for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 100).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", normalize_embeddings=True).tolist()


class ClipEmbeddings(Embeddings):
    """Spazio vettoriale CLIP condiviso: testo multilingua (anche in italiano) e immagini.

    embed_documents / embed_query codificano TESTO con il modello multilingua;
    embed_image codifica immagini con il modello CLIP originale (caricato solo se serve).
    """

    def __init__(self, text_model: str = config.CLIP_TEXT_MODEL, image_model: str = config.CLIP_IMAGE_MODEL):
        self.text_model_name = text_model
        self.image_model_name = image_model

    @cached_property
    def text_model(self):
        return SentenceTransformer(self.text_model_name, device="cpu")

    @cached_property
    def image_model(self):
        return SentenceTransformer(self.image_model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.text_model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.text_model.encode(text, normalize_embeddings=True).tolist()

    def embed_image(self, paths: list[str], batch_size: int = 64, progress: bool = False) -> list[list[float]]:
        out = []
        for i in range(0, len(paths), batch_size):
            imgs = []
            for p in paths[i:i + batch_size]:
                with Image.open(p) as im:
                    imgs.append(im.convert("RGB"))
            out.extend(self.image_model.encode(imgs, normalize_embeddings=True).tolist())
            if progress:
                print(f"\r  immagini {min(i + batch_size, len(paths))}/{len(paths)}", end="", flush=True)
        if progress:
            print()
        return out
