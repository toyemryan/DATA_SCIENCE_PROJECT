"""Controllo dei dati di training: razze annotate solo in confronti o solo nella cura.

Una razza che compare solo negli esempi di un intent viene associata dal modello
a quell'intent (es. "parlami del dalmata" letto come confronto).
Uso (da codice/): .venv/bin/python tests/controlla_razze_training.py
"""
import re, yaml, collections
d = yaml.safe_load(open("data/nlu.yml"))
uso = collections.defaultdict(set)
for b in d["nlu"]:
    if "intent" in b:
        for riga in b["examples"].splitlines():
            for testo, ent in re.findall(r"\[([^\]]+)\]\((\w+)\)", riga):
                if ent == "razza":
                    uso[testo.lower()].add(b["intent"])
solo = sorted(r for r, i in uso.items() if "confronta_razze" in i and not i & {"info_razza", "cura_razza"})
print("razze solo nei confronti:", solo or "nessuna")
solo_cura = sorted(r for r, i in uso.items() if "cura_razza" in i and not i & {"info_razza", "confronta_razze", "informa"})
print("razze solo nella cura:", solo_cura or "nessuna")
