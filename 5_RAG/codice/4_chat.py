"""Fase 4: chat con il RAG multimodale (richiede `ollama serve` attivo).

Esempi:
    python 4_chat.py                                   # sessione interattiva
    python 4_chat.py -q "Chi dipingeva vedute di Venezia?"
    python 4_chat.py --image /percorso/foto.jpg        # domanda a partire da un'immagine
    python 4_chat.py --ui                              # interfaccia web Gradio (pip install gradio)
Comandi nella sessione interattiva:
    :img <percorso> [domanda]   domanda a partire da un'immagine
    :apri <n>                   apre la miniatura della fonte n con il visualizzatore predefinito
    :esci
"""
import argparse
import subprocess
import time

import config


def print_result(res: dict):
    print("\n" + res["risposta"].strip() + "\n")
    print("Fonti:")
    for i, d in enumerate(res["fonti"], 1):
        m = d.metadata
        print(f"  [{i}] {m['titolo'][:80]} — {m.get('autore') or m['artista']} {m.get('anno', '')}")
        print(f"      {m['link']}  |  {m['immagine']}")
    for i, d in enumerate(res["bio"], 1):
        print(f"  [B{i}] {d.metadata['titolo']} — {d.metadata['link']}")


def run_ui(rag):
    try:
        import gradio as gr
    except ImportError:
        raise SystemExit("Gradio non è installato: uv pip install --python ../.venv/bin/python gradio")

    def rispondi(domanda, immagine):
        res = rag.ask_image(immagine, domanda or None) if immagine else rag.ask(domanda)
        fonti = "\n".join(f"[{i}] [{d.metadata['titolo'][:80]}]({d.metadata['link']}) — "
                          f"{d.metadata.get('autore') or d.metadata['artista']}"
                          for i, d in enumerate(res["fonti"], 1))
        galleria = [(d.metadata["immagine"], f"[{i}] {d.metadata['titolo'][:60]}")
                    for i, d in enumerate(res["fonti"], 1)]
        return res["risposta"] + "\n\n**Fonti**\n\n" + fonti, galleria

    gr.Interface(
        fn=rispondi,
        inputs=[gr.Textbox(label="Domanda"), gr.Image(type="filepath", label="Immagine (facoltativa)")],
        outputs=[gr.Markdown(label="Risposta"), gr.Gallery(label="Opere recuperate", columns=5)],
        title="RAG multimodale sull'arte italiana (Europeana)",
    ).launch()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-q", "--question", help="domanda singola (senza sessione interattiva)")
    ap.add_argument("--image", help="percorso di un'immagine da usare come domanda")
    ap.add_argument("--model", default=config.LLM_MODEL, help=f"modello Ollama (predefinito {config.LLM_MODEL})")
    ap.add_argument("--ui", action="store_true", help="avvia l'interfaccia Gradio")
    args = ap.parse_args()

    from rag import ArtRAG
    print("Caricamento dei modelli…")
    rag = ArtRAG(llm_model=args.model)

    if args.ui:
        return run_ui(rag)

    def run(domanda=None, image=None):
        t = time.time()
        res = rag.ask_image(image, domanda) if image else rag.ask(domanda)
        print_result(res)
        print(f"({time.time() - t:.0f} s)")
        return res

    if args.question or args.image:
        run(args.question, args.image)
        return

    last = None
    while True:
        try:
            line = input("\nDomanda> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in (":esci", ":q", "exit"):
            break
        if line.startswith(":apri") and last:
            n = int(line.split()[1])
            subprocess.Popen(["xdg-open", last["fonti"][n - 1].metadata["immagine"]])
        elif line.startswith(":img"):
            _, path, *q = line.split(maxsplit=2)
            last = run(q[0] if q else None, path)
        else:
            last = run(line)


if __name__ == "__main__":
    main()
