"""Conversione dei record API in un profilo omogeneo cani/gatti.

- unità imperiali -> metriche;
- scala del grooming dei gatti invertita (API: 1 = molta cura) -> 5 = molta cura;
- `meowing` (campo non documentato) trattato come facoltativo.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

LB_KG = 0.4536
IN_CM = 2.54

# Caratteristiche riconosciute (valori canonici dell'entità `caratteristica`)
CARATTERISTICHE = [
    "vocalita", "shedding", "energy", "trainability", "playfulness", "children",
    "other_pets", "strangers", "protectiveness", "grooming", "drooling",
    "coat_length", "life", "weight", "height", "health", "intelligence",
    "family", "origin", "size_small", "size_large",
]

# Sinonimi gestiti anche lato action (nel caso l'EntitySynonymMapper non li applichi)
ALIAS_CARATTERISTICA = {
    "barking": "vocalita", "meowing": "vocalita", "vocalità": "vocalita",
    "size": "weight",
}


def norm_caratteristica(valore: Optional[str]) -> Optional[str]:
    if not valore:
        return None
    v = valore.strip().lower()
    v = ALIAS_CARATTERISTICA.get(v, v)
    return v if v in CARATTERISTICHE else None


def _media(*valori: Optional[float]) -> Optional[float]:
    v = [x for x in valori if isinstance(x, (int, float))]
    return sum(v) / len(v) if v else None


def _intervallo(minimo: Optional[float], massimo: Optional[float], fattore: float = 1.0):
    if minimo is None and massimo is None:
        return None
    lo = minimo if minimo is not None else massimo
    hi = massimo if massimo is not None else minimo
    return (round(lo * fattore, 1), round(hi * fattore, 1))


def profilo(record: Dict[str, Any], specie: str) -> Dict[str, Any]:
    """Profilo normalizzato. I punteggi sono 1–5 con significato uniforme."""
    p: Dict[str, Any] = {
        "name": record.get("name"),
        "specie": specie,
        "image": record.get("image_link"),
        "life": _intervallo(record.get("min_life_expectancy"), record.get("max_life_expectancy")),
        "shedding": record.get("shedding"),
        "playfulness": record.get("playfulness"),
    }
    if specie == "cane":
        pesi = [record.get(k) for k in ("min_weight_male", "max_weight_male", "min_weight_female", "max_weight_female")]
        alt = [record.get(k) for k in ("min_height_male", "max_height_male", "min_height_female", "max_height_female")]
        pesi_v = [x for x in pesi if isinstance(x, (int, float))]
        alt_v = [x for x in alt if isinstance(x, (int, float))]
        p.update(
            weight=_intervallo(min(pesi_v), max(pesi_v), LB_KG) if pesi_v else None,
            height=_intervallo(min(alt_v), max(alt_v), IN_CM) if alt_v else None,
            children=record.get("good_with_children"),
            other_pets=record.get("good_with_other_dogs"),
            strangers=record.get("good_with_strangers"),
            grooming=record.get("grooming"),  # già 5 = molta cura
            drooling=record.get("drooling"),
            coat_length=record.get("coat_length"),
            energy=record.get("energy"),
            trainability=record.get("trainability"),
            protectiveness=record.get("protectiveness"),
            vocalita=record.get("barking"),
        )
    else:
        g = record.get("grooming")
        p.update(
            weight=_intervallo(record.get("min_weight"), record.get("max_weight"), LB_KG),
            length=record.get("length"),
            origin=record.get("origin"),
            children=record.get("children_friendly"),
            other_pets=record.get("other_pets_friendly"),
            family=record.get("family_friendly"),
            grooming=(6 - g) if isinstance(g, (int, float)) else None,  # scala invertita
            health=record.get("general_health"),
            intelligence=record.get("intelligence"),
            vocalita=record.get("meowing"),  # non documentato: può mancare
        )
    return p


def peso_medio(p: Dict[str, Any]) -> Optional[float]:
    return _media(*p["weight"]) if p.get("weight") else None


# Campi confrontabili
CAMPI_CANE = ["life", "weight", "height", "energy", "playfulness", "trainability",
              "children", "other_pets", "strangers", "protectiveness", "vocalita",
              "shedding", "grooming", "drooling"]
CAMPI_GATTO = ["life", "weight", "playfulness", "family", "children", "other_pets",
               "intelligence", "health", "vocalita", "shedding", "grooming"]
CAMPI_CANE_GATTO = ["life", "weight", "shedding", "playfulness", "children", "grooming", "vocalita"]


def campi_confronto(specie_a: str, specie_b: str) -> List[str]:
    if specie_a != specie_b:
        return CAMPI_CANE_GATTO
    return CAMPI_CANE if specie_a == "cane" else CAMPI_GATTO
