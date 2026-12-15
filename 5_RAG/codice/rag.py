"""Catena RAG multimodale (LangChain LCEL + Chroma + Ollama).

Domanda testuale:
    ┌ retriever testi (e5) su opere ──────────────────────┐
    ├ retriever immagini (CLIP testo→immagine) ───────────┤→ fusione RRF pesata per record
    ├ BM25 su domanda + traduzioni (it, en, fr, de, nl) ──┘     → prompt + immagini → LLM vision
    └ retriever biografie (e5) ───────────────────────────────────→ prompt
Domanda con immagine: ricerca CLIP immagine→immagine → opere simili + biografie → LLM vision.
"""
import base64
import io

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_ollama import ChatOllama
from PIL import Image

import config
from bm25 import BM25Index, QueryTranslator
from embeddings import ClipEmbeddings, E5Embeddings

SYSTEM = """Sei un assistente esperto di storia dell'arte italiana.
Rispondi in italiano usando SOLO le informazioni del contesto: le schede delle opere \
(provenienti da Europeana), le biografie degli artisti e le immagini allegate.
Regole:
- cita le fonti tra parentesi quadre, ad esempio [1] o [B1], subito dopo l'informazione che usi;
- le immagini allegate corrispondono, nell'ordine indicato, alle opere del contesto: puoi descriverle;
- molte schede sono stampe o fotografie tratte da un'opera: se l'attribuzione è "derivata o incerta", dillo;
- se il contesto non basta per rispondere, dichiaralo chiaramente invece di inventare."""


def image_b64(path: str, max_side: int = 512) -> str:
    """Ridimensiona e ricodifica in JPEG: meno token per il modello e formato sempre valido."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def scheda(n, d: Document) -> str:
    m = d.metadata
    return (f"[{n}] {m['titolo']} — {m.get('autore') or m['artista']}"
            f"{', ' + m['anno'] if m.get('anno') else ''}\n"
            f"Attribuzione: {m.get('attribuzione', '')}. Istituzione: {m.get('istituzione', '')}. Link: {m['link']}\n"
            f"{d.page_content}")


class ArtRAG:
    def __init__(self, llm_model: str = config.LLM_MODEL, load_llm: bool = True, translate: bool = True):
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.text_emb = E5Embeddings()
        self.clip = ClipEmbeddings()
        self.testi = Chroma(client=client, collection_name="testi", embedding_function=self.text_emb)
        self.immagini = Chroma(client=client, collection_name="immagini", embedding_function=self.clip)
        self.ret_testi = self.testi.as_retriever(search_kwargs={"k": config.K_TEXT, "filter": {"tipo_doc": "opera"}})
        self.ret_immagini = self.immagini.as_retriever(search_kwargs={"k": config.K_IMAGE})
        self.ret_bio = self.testi.as_retriever(search_kwargs={"k": config.K_BIO, "filter": {"tipo_doc": "artista"}})
        self.bm25 = BM25Index()
        self.translator = QueryTranslator(llm_model) if translate else None
        self.llm = ChatOllama(model=llm_model, base_url=config.OLLAMA_URL, temperature=0.2,
                              num_ctx=config.LLM_NUM_CTX) if load_llm else None

        retrieval = RunnableParallel(
            testi=self.ret_testi, immagini=self.ret_immagini, bm25=RunnableLambda(self.search_bm25),
            bio=self.ret_bio, domanda=RunnablePassthrough(),
        ) | RunnableLambda(self._fuse)
        self.retrieval_chain = retrieval
        if self.llm is not None:
            self.chain = retrieval | RunnablePassthrough.assign(
                risposta=RunnableLambda(self._messages) | self.llm | StrOutputParser())

    # --- Fusione -----------------------------------------------------------------------------
    def _full_doc(self, record_id: str, fallback: Document) -> Document:
        """I risultati per immagine hanno solo il titolo come testo: recupera la scheda completa."""
        got = self.testi.get(ids=[record_id])
        if got["ids"]:
            return Document(page_content=got["documents"][0], metadata=got["metadatas"][0])
        return fallback

    def _full_docs(self, record_ids: list[str]) -> list[Document]:
        if not record_ids:
            return []
        got = self.testi.get(ids=record_ids)
        by_id = {i: Document(page_content=t, metadata=m)
                 for i, t, m in zip(got["ids"], got["documents"], got["metadatas"])}
        return [by_id[i] for i in record_ids if i in by_id]

    def search_bm25(self, domanda: str, k: int = config.K_TEXT, translate: bool | None = None) -> list[Document]:
        """BM25 sulla domanda e, se attiva, sulle sue traduzioni in inglese, francese, tedesco e olandese."""
        use = self.translator is not None if translate is None else translate and self.translator is not None
        queries = [domanda] + (self.translator(domanda) if use else [])
        return self._full_docs([rid for rid, _ in self.bm25.search(queries, k=k)])

    @staticmethod
    def rrf(*ranked_lists: list[Document], k: int = config.RRF_K,
            weights: list[float] | None = None) -> list[tuple[str, float, Document]]:
        """Reciprocal Rank Fusion; con `weights` ogni classifica contribuisce in proporzione al suo peso."""
        weights = weights or [1.0] * len(ranked_lists)
        scores, docs = {}, {}
        for lst, w in zip(ranked_lists, weights):
            for rank, d in enumerate(lst):
                rid = d.metadata["record_id"]
                scores[rid] = scores.get(rid, 0.0) + w / (k + rank + 1)
                docs.setdefault(rid, d)
        return [(rid, s, docs[rid]) for rid, s in sorted(scores.items(), key=lambda x: -x[1])]

    def _fuse(self, x: dict) -> dict:
        w = config.RRF_WEIGHTS
        fused = self.rrf(x["testi"], x["immagini"], x["bm25"],
                         weights=[w["testo"], w["immagini"], w["bm25"]])[:config.K_FUSED]
        return {"domanda": x["domanda"], "immagine_utente": None,
                "fonti": [self._full_doc(rid, d) for rid, _, d in fused], "bio": x["bio"]}

    # --- Prompt multimodale -------------------------------------------------------------------
    @staticmethod
    def contesto(fonti: list[Document], bio: list[Document]) -> str:
        """Parte testuale del contesto: schede [1]..[n] e frammenti di biografia [B1]..[Bn]."""
        testo = "\n\n".join(scheda(i + 1, d) for i, d in enumerate(fonti))
        return testo + "\n\n" + "\n\n".join(f"[B{i + 1}] {d.metadata['titolo']} (fonte: {d.metadata['link']})\n"
                                              f"{d.page_content}" for i, d in enumerate(bio))

    def _messages(self, x: dict) -> list:
        fonti = x["fonti"]
        contesto = self.contesto(fonti, x["bio"])
        con_img = fonti[:config.MAX_IMAGES_LLM]
        parts = []
        if x.get("immagine_utente"):
            parts.append({"type": "text", "text": "Immagine fornita dall'utente:"})
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:image/jpeg;base64,{image_b64(x['immagine_utente'])}"}})
        elenco = ", ".join(f"immagine {i + 1} = opera [{i + 1}]" for i in range(len(con_img)))
        parts.append({"type": "text", "text": f"CONTESTO\n{contesto}\n\nLe immagini che seguono sono quelle delle opere del contesto, in quest'ordine: {elenco}."})
        for d in con_img:
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:image/jpeg;base64,{image_b64(d.metadata['immagine'])}"}})
        parts.append({"type": "text", "text": f"DOMANDA: {x['domanda']}"})
        return [SystemMessage(SYSTEM), HumanMessage(content=parts)]

    # --- API pubblica ---------------------------------------------------------------------------
    def ask(self, domanda: str) -> dict:
        return self.chain.invoke(domanda)

    def ask_image(self, path: str, domanda: str | None = None, exclude_id: str | None = None) -> dict:
        x = self.retrieve_by_image(path, exclude_id=exclude_id)
        x["domanda"] = domanda or ("Che opera potrebbe essere quella nell'immagine fornita? "
                                   "Di quale artista, scuola o periodo potrebbe trattarsi? "
                                   "Confrontala con le opere simili del contesto.")
        x["risposta"] = (RunnableLambda(self._messages) | self.llm | StrOutputParser()).invoke(x)
        return x

    def retrieve(self, domanda: str) -> dict:
        return self.retrieval_chain.invoke(domanda)

    def retrieve_by_image(self, path: str, k: int = config.K_FUSED, exclude_id: str | None = None) -> dict:
        vec = self.clip.embed_image([path])[0]
        hits = [d for d in self.immagini.similarity_search_by_vector(vec, k=k + 1)
                if d.metadata["record_id"] != exclude_id][:k]
        fonti = [self._full_doc(d.metadata["record_id"], d) for d in hits]
        artisti = list(dict.fromkeys(d.metadata["artista_key"] for d in fonti))[:2]
        bio = []
        for a in artisti:
            bio += self.testi.similarity_search("biografia vita opere stile", k=1,
                                                filter={"$and": [{"tipo_doc": "artista"}, {"artista_key": a}]})
        return {"immagine_utente": path, "fonti": fonti, "bio": bio}
