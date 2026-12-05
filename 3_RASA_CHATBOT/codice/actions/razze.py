"""Lettura delle lookup table scritte a mano (data/lookups/*.yml).

Le stesse liste usate per il training NLU servono alle action per:
- normalizzare un nome (sinonimi IT -> nome inglese, maiuscole);
- conoscere la specie di una razza SENZA chiamare l'API.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

LOOKUP_DIR = Path(__file__).resolve().parents[1] / "data" / "lookups"
FILE_SPECIE = {"cane": "razze_cani.yml", "gatto": "razze_gatti.yml"}

ANIMALE = {
    "cane": "cane", "cani": "cane", "cagnolino": "cane", "cagnolini": "cane",
    "cucciolo": "cane", "dog": "cane", "dogs": "cane", "puppy": "cane", "puppies": "cane",
    "gatto": "gatto", "gatti": "gatto", "micio": "gatto", "mici": "gatto",
    "gattino": "gatto", "gattini": "gatto", "cat": "gatto", "cats": "gatto",
    "kitten": "gatto", "kittens": "gatto", "kitty": "gatto",
}


def _righe(blocco: str):
    for riga in blocco.splitlines():
        riga = riga.strip()
        if riga.startswith("- "):
            yield riga[2:].strip()


@lru_cache(maxsize=1)
def _indice() -> Tuple[Dict[str, str], Dict[str, str]]:
    """(nome_minuscolo -> nome_canonico, nome_canonico -> specie)."""
    nomi: Dict[str, str] = {}
    specie_di: Dict[str, str] = {}
    for specie, file in FILE_SPECIE.items():
        with open(LOOKUP_DIR / file, encoding="utf-8") as f:
            dati = yaml.safe_load(f)
        for voce in dati.get("nlu", []):
            if "lookup" in voce:
                for nome in _righe(voce["examples"]):
                    nomi[nome.lower()] = nome
                    specie_di[nome] = specie
            elif "synonym" in voce:
                canonico = voce["synonym"]
                specie_di.setdefault(canonico, specie)
                nomi.setdefault(canonico.lower(), canonico)
                for alias in _righe(voce["examples"]):
                    nomi[alias.lower()] = canonico
    return nomi, specie_di


_ARTICOLI = re.compile(
    r"^(il|lo|la|l'|i|gli|le|un|uno|una|un'|del|dello|della|dei|degli|delle|"
    r"the|a|an)\s+", re.IGNORECASE,
)


def pulisci(testo: str) -> str:
    t = testo.strip().strip("?!.,;:\"'").strip()
    t = _ARTICOLI.sub("", t)
    return re.sub(r"\s+", " ", t)


def normalizza_razza(testo: Optional[str]) -> Optional[str]:
    """Restituisce il nome canonico (inglese) o il testo ripulito se sconosciuto."""
    if not testo:
        return None
    t = pulisci(testo)
    if not t:
        return None
    nomi, _ = _indice()
    if t.lower() in nomi:
        return nomi[t.lower()]
    # plurale inglese/italiano semplice: "beagles" -> "beagle"
    if t.lower().endswith("s") and t.lower()[:-1] in nomi:
        return nomi[t.lower()[:-1]]
    return " ".join(p[:1].upper() + p[1:] for p in t.split(" "))


def specie_nota(razza: Optional[str]) -> Optional[str]:
    """'cane' | 'gatto' | None (razza non presente nelle lookup table)."""
    if not razza:
        return None
    _, specie_di = _indice()
    return specie_di.get(razza)


def normalizza_animale(testo: Optional[str]) -> Optional[str]:
    if not testo:
        return None
    t = testo.strip().lower()
    if t in ("cane", "gatto"):
        return t
    for parola in re.findall(r"[a-zàèéìòù]+", t):
        if parola in ANIMALE:
            return ANIMALE[parola]
    return None
