"""Sonda: per ogni razza delle lookup table (nomi EN + sinonimi IT) genera 8 frasi
modello (info, cura, confronto; IT ed EN) e controlla l'intent predetto.

Uso (da codice/): .venv/bin/python tests/sonda_razze.py models/cani-gatti.tar.gz results/sonda_errori.json
"""
import asyncio, collections, json, sys, logging
sys.path.insert(0, ".")
logging.disable(logging.WARNING)
from rasa.core.agent import Agent
from actions.razze import _indice

nomi, _ = _indice()
razze = sorted(set(nomi))  # nomi inglesi + sinonimi italiani, minuscoli
MODELLI = {
    "info_razza": ["parlami del {b}", "dimmi qualcosa sul {b}", "tell me about the {b}", "what do you know about the {b}?"],
    "cura_razza": ["come si cura un {b}?", "how do i take care of a {b}?"],
    "confronta_razze": ["confronta {b} e beagle", "compare {b} and persian"],
}
async def main(modello):
    agent = Agent.load(modello)
    errori = collections.defaultdict(list)
    totale = 0
    for b in razze:
        for atteso, frasi in MODELLI.items():
            for f in frasi:
                r = await agent.parse_message(f.format(b=b))
                totale += 1
                if r["intent"]["name"] != atteso:
                    errori[b].append((f.format(b=b), atteso, r["intent"]["name"], round(r["intent"]["confidence"], 2)))
    n = sum(len(v) for v in errori.values())
    print(f"frasi: {totale}, errori: {n} ({n/totale:.1%}), razze con errori: {len(errori)}/{len(razze)}")
    per_tipo = collections.Counter((a, p) for v in errori.values() for _, a, p, _ in v)
    for (a, p), c in per_tipo.most_common():
        print(f"  atteso {a:16s} -> predetto {p:16s} x{c}")
    json.dump(errori, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
asyncio.run(main(sys.argv[1]))
