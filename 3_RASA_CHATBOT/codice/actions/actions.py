"""Custom action del chatbot su cani e gatti.

Ogni domanda dell'utente attiva UNA sola custom action, che crea il proprio
`CallBudget(max_calls=2)`: il limite di 2 chiamate API per domanda è quindi
garantito dal codice. Nessun dato restituito dalle API viene salvato.
"""
from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Text, Tuple

from rasa_sdk import Action, FormValidationAction, Tracker
from rasa_sdk.events import ActiveLoop, EventType, SlotSet, UserUtteranceReverted
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.types import DomainDict

from .api_client import ApiClient, ApiError, BudgetExceeded, CallBudget, RateLimitReached
from .cura import testo_cura
from .i18n import etichetta, rileva_lingua, t
from .normalizza import campi_confronto, norm_caratteristica, profilo
from .razze import normalizza_animale, normalizza_razza, pulisci, specie_nota

logger = logging.getLogger(__name__)

SLOT_CONFRONTO = ["razza_1", "razza_2", "specie_1", "specie_2"]
MAX_ELENCO = 20

_client: Optional[ApiClient] = None


def client() -> ApiClient:
    """Client condiviso (creato alla prima richiesta, così i test possono sostituirlo)."""
    global _client
    if _client is None:
        _client = ApiClient()
    return _client


# --------------------------------------------------------------------------
# Utilità
# --------------------------------------------------------------------------
def lingua_di(tracker: Tracker) -> str:
    return rileva_lingua(tracker.latest_message.get("text"), tracker.get_slot("lingua"))


def intent_di(tracker: Tracker) -> Optional[str]:
    return (tracker.latest_message.get("intent") or {}).get("name")


def entita(tracker: Tracker, nome: str) -> List[str]:
    """Valori dell'entità nell'ultimo messaggio, in ordine di posizione."""
    ents = [e for e in tracker.latest_message.get("entities", []) if e.get("entity") == nome]
    ents.sort(key=lambda e: e.get("start", 0))
    return [str(e["value"]) for e in ents if e.get("value") is not None]


def razze_messaggio(tracker: Tracker) -> List[str]:
    visti: List[str] = []
    for v in entita(tracker, "razza"):
        n = normalizza_razza(v)
        if n and n not in visti:
            visti.append(n)
    return visti


def animale_messaggio(tracker: Tracker) -> Optional[str]:
    for v in entita(tracker, "animale"):
        a = normalizza_animale(v)
        if a:
            return a
    return None


def caratteristiche_messaggio(tracker: Tracker) -> List[str]:
    out: List[str] = []
    for v in entita(tracker, "caratteristica"):
        c = norm_caratteristica(v)
        if c and c not in out:
            out.append(c)
    return out


LIVELLI = {
    "basso": "basso", "low": "basso", "poco": "basso", "medio": "medio",
    "medium": "medio", "alto": "alto", "high": "alto", "molto": "alto",
}


def livelli_messaggio(tracker: Tracker) -> List[str]:
    return [LIVELLI[v.lower()] for v in entita(tracker, "livello") if v.lower() in LIVELLI]


def fmt_numero(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else f"{x:.1f}"


def fmt_valore(lingua: str, campo: str, valore: Any) -> str:
    if valore is None:
        return t(lingua, "nd")
    if campo in ("life", "weight", "height"):
        a, b = valore
        unita = {"life": "anni" if lingua == "it" else "years", "weight": "kg", "height": "cm"}[campo]
        if a == b:
            return f"{fmt_numero(a)} {unita}"
        return f"{fmt_numero(a)}–{fmt_numero(b)} {unita}"
    if isinstance(valore, (int, float)):
        return t(lingua, "scala", val=fmt_numero(valore))
    return str(valore)


def etichetta_campo(lingua: str, campo: str, specie: Optional[str]) -> str:
    if campo == "vocalita" and specie in ("cane", "gatto"):
        if lingua == "it":
            return "Abbaio" if specie == "cane" else "Miagolio"
        return "Barking" if specie == "cane" else "Meowing"
    return etichetta(lingua, campo)


def nome_specie(lingua: str, specie: str, plurale: bool = False) -> str:
    return t(lingua, ("plur_" if plurale else "specie_") + specie)


def scegli_record(risultati: List[Dict[str, Any]], nome: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """(record scelto, nomi candidati). Corrispondenza esatta > risultato unico."""
    if not risultati:
        return None, []
    for r in risultati:
        if r.get("name", "").lower() == nome.lower():
            return r, []
    if len(risultati) == 1:
        return risultati[0], []
    return None, [r["name"] for r in risultati]


def messaggio_errore(lingua: str, e: Exception) -> str:
    if isinstance(e, RateLimitReached):
        if e.motivo == "mese":
            return t(lingua, "limite_mese")
        minuti = max(1, int(((e.riprova_alle or time.time() + 3600) - time.time()) // 60) + 1)
        return t(lingua, "limite_429" if e.motivo == "429" else "limite_ora", minuti=minuti)
    logger.warning("Errore API: %s", e)
    return t(lingua, "errore_api")


ERRORI_API = (RateLimitReached, ApiError, BudgetExceeded)


def cerca_per_nome(
    razza: str, specie: Optional[str], budget: CallBudget
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Cerca una razza. Con specie ignota prova cani e poi gatti (max 2 chiamate)."""
    if specie:
        return specie, client().cerca(specie, {"name": razza}, budget)
    risultati = client().cerca("cane", {"name": razza}, budget)
    if risultati:
        return "cane", risultati
    risultati = client().cerca("gatto", {"name": razza}, budget)
    return ("gatto" if risultati else None), risultati


def elenco_numerato(nomi: List[str]) -> str:
    return "\n".join(f"{i}. {n}" for i, n in enumerate(nomi, 1))


# --------------------------------------------------------------------------
# Risposte su una razza (info e cura)
# --------------------------------------------------------------------------
def scheda(p: Dict[str, Any], lingua: str) -> str:
    righe = [t(lingua, "scheda_titolo", nome=p["name"], specie=nome_specie(lingua, p["specie"]))]
    campi = ["origin", "life", "weight", "height"] + (
        ["energy", "playfulness", "trainability", "children", "other_pets", "vocalita", "shedding", "grooming"]
        if p["specie"] == "cane"
        else ["family", "playfulness", "children", "other_pets", "intelligence", "health", "vocalita", "shedding", "grooming"]
    )
    for c in campi:
        if c not in p:
            continue
        if p[c] is None and c in ("origin", "height"):
            continue
        righe.append(f"• {etichetta_campo(lingua, c, p['specie'])}: {fmt_valore(lingua, c, p[c])}")
    if p.get("image"):
        righe.append(t(lingua, "immagine", url=p["image"]))
    return "\n".join(righe)


def risposta_razza(p: Dict[str, Any], lingua: str, modo: str, caratteristica: Optional[str]) -> str:
    if modo == "cura":
        testo = testo_cura(p, lingua, caratteristica)
        if testo:
            return testo
        if caratteristica:
            return t(lingua, "dato_nd", car=etichetta_campo(lingua, caratteristica, p["specie"]), razza=p["name"])
        return scheda(p, lingua)
    if not caratteristica:
        return scheda(p, lingua)
    campo = {"size_small": "weight", "size_large": "weight"}.get(caratteristica, caratteristica)
    if campo not in p:
        return t(lingua, "car_non_specie", car=etichetta(lingua, campo), specie=nome_specie(lingua, p["specie"], True))
    if p[campo] is None:
        return t(lingua, "dato_nd", car=etichetta_campo(lingua, campo, p["specie"]), razza=p["name"])
    return f"{p['name']} – {etichetta_campo(lingua, campo, p['specie'])}: {fmt_valore(lingua, campo, p[campo])}"


class _AzioneRazza(Action, ABC):
    """Base comune per info_razza e cura_razza (1 chiamata, 2 se specie ignota)."""

    modo = "info"

    @abstractmethod
    def name(self) -> Text:
        ...

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict) -> List[EventType]:
        lingua = lingua_di(tracker)
        eventi: List[EventType] = [SlotSet("lingua", lingua)]
        razze = razze_messaggio(tracker)
        if not razze:
            dispatcher.utter_message(text=t(lingua, "chiedi_razza"))
            return eventi
        razza = razze[0]
        car = (caratteristiche_messaggio(tracker) or [None])[0]
        specie = animale_messaggio(tracker) or specie_nota(razza)
        budget = CallBudget()
        try:
            specie, risultati = cerca_per_nome(razza, specie, budget)
        except ERRORI_API as e:
            dispatcher.utter_message(text=messaggio_errore(lingua, e))
            return eventi
        record, candidati = scegli_record(risultati, razza)
        if record:
            dispatcher.utter_message(text=risposta_razza(profilo(record, specie), lingua, self.modo, car))
            return eventi + [SlotSet("razze_candidate", None)]
        if candidati:
            candidati = candidati[:MAX_ELENCO]
            dispatcher.utter_message(text=t(lingua, "piu_risultati", razza=razza, lista=elenco_numerato(candidati)))
            return eventi + [
                SlotSet("razze_candidate", candidati),
                SlotSet("specie_candidate", specie),
                SlotSet("richiesta_pendente", self.modo),
                SlotSet("caratteristica_pendente", car),
            ]
        dove = t(lingua, "tra_cani" if specie == "cane" else "tra_gatti") if specie else ""
        dispatcher.utter_message(text=t(lingua, "non_trovata", razza=razza, dove=dove))
        return eventi


class ActionInfoRazza(_AzioneRazza):
    modo = "info"

    def name(self) -> Text:
        return "action_info_razza"


class ActionCuraRazza(_AzioneRazza):
    modo = "cura"

    def name(self) -> Text:
        return "action_cura_razza"


ORDINALI = {
    "primo": 1, "prima": 1, "first": 1, "1st": 1,
    "secondo": 2, "seconda": 2, "second": 2, "2nd": 2,
    "terzo": 3, "terza": 3, "third": 3, "3rd": 3,
    "quarto": 4, "quarta": 4, "fourth": 4, "4th": 4,
    "quinto": 5, "quinta": 5, "fifth": 5, "5th": 5,
    "sesto": 6, "sesta": 6, "sixth": 6, "6th": 6,
    "settimo": 7, "settima": 7, "seventh": 7, "7th": 7,
    "ottavo": 8, "ottava": 8, "eighth": 8, "8th": 8,
    "nono": 9, "nona": 9, "ninth": 9, "9th": 9,
    "decimo": 10, "decima": 10, "tenth": 10, "10th": 10,
}


def interpreta_scelta(testo: str, entita_razze: List[str], candidati: List[str]) -> Optional[str]:
    parole = re.findall(r"[a-zà-ù0-9]+", testo.lower())
    if any(p in ("ultimo", "ultima", "last") for p in parole):
        return candidati[-1]
    for p in parole:
        if p in ORDINALI and ORDINALI[p] <= len(candidati):
            return candidati[ORDINALI[p] - 1]
        if p.isdigit() and 1 <= int(p) <= len(candidati):
            return candidati[int(p) - 1]
    for nome in entita_razze + [pulisci(testo)]:
        n = nome.lower()
        if not n:
            continue
        esatti = [c for c in candidati if c.lower() == n]
        if esatti:
            return esatti[0]
        parziali = [c for c in candidati if n in c.lower()]
        if len(parziali) == 1:
            return parziali[0]
    return None


class ActionScegliOpzione(Action):
    """L'utente sceglie tra le razze elencate: nuova domanda, 1 chiamata."""

    def name(self) -> Text:
        return "action_scegli_opzione"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict) -> List[EventType]:
        lingua = lingua_di(tracker)
        eventi: List[EventType] = [SlotSet("lingua", lingua)]
        candidati = tracker.get_slot("razze_candidate") or []
        if not candidati:
            dispatcher.utter_message(text=t(lingua, "nessuna_scelta"))
            return eventi
        scelta = interpreta_scelta(tracker.latest_message.get("text") or "", razze_messaggio(tracker), candidati)
        if not scelta:
            dispatcher.utter_message(text=t(lingua, "scelta_non_valida"))
            return eventi
        specie = tracker.get_slot("specie_candidate") or specie_nota(scelta)
        modo = tracker.get_slot("richiesta_pendente") or "info"
        car = tracker.get_slot("caratteristica_pendente")
        pulizia = [SlotSet(s, None) for s in ("razze_candidate", "specie_candidate", "richiesta_pendente", "caratteristica_pendente")]
        budget = CallBudget()
        try:
            specie, risultati = cerca_per_nome(scelta, specie, budget)
        except ERRORI_API as e:
            dispatcher.utter_message(text=messaggio_errore(lingua, e))
            return eventi
        record, _ = scegli_record(risultati, scelta)
        if record is None and risultati:
            record = risultati[0]  # il nome arriva dalla lista dell'API: il primo è quello giusto
        if record is None:
            dispatcher.utter_message(text=t(lingua, "non_trovata", razza=scelta, dove=""))
            return eventi + pulizia
        dispatcher.utter_message(text=risposta_razza(profilo(record, specie), lingua, modo, car))
        return eventi + pulizia


# --------------------------------------------------------------------------
# Confronto (chiusura del form)
# --------------------------------------------------------------------------
class ActionConfrontaRazze(Action):
    """Esattamente 2 chiamate, una per razza. Azzera gli slot del form."""

    def name(self) -> Text:
        return "action_confronta_razze"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict) -> List[EventType]:
        lingua = tracker.get_slot("lingua") or "it"
        reset = [SlotSet(s, None) for s in SLOT_CONFRONTO]
        razze = [tracker.get_slot("razza_1"), tracker.get_slot("razza_2")]
        specie = [
            tracker.get_slot("specie_1") or specie_nota(razze[0]),
            tracker.get_slot("specie_2") or specie_nota(razze[1]),
        ]
        if not all(razze) or not all(specie):
            dispatcher.utter_message(text=t(lingua, "chiedi_razza"))
            return reset
        budget = CallBudget()
        profili = []
        try:
            for razza, sp in zip(razze, specie):
                risultati = client().cerca(sp, {"name": razza}, budget)
                record, candidati = scegli_record(risultati, razza)
                if candidati:
                    dispatcher.utter_message(text=t(lingua, "piu_risultati_confronto", razza=razza, lista=", ".join(candidati[:10])))
                    return reset
                if record is None:
                    dove = t(lingua, "tra_cani" if sp == "cane" else "tra_gatti")
                    dispatcher.utter_message(text=t(lingua, "non_trovata", razza=razza, dove=dove))
                    return reset
                profili.append(profilo(record, sp))
        except ERRORI_API as e:
            dispatcher.utter_message(text=messaggio_errore(lingua, e))
            return reset
        dispatcher.utter_message(text=testo_confronto(profili[0], profili[1], lingua))
        return reset


def testo_confronto(a: Dict[str, Any], b: Dict[str, Any], lingua: str) -> str:
    misto = a["specie"] != b["specie"]
    righe = [t(lingua, "confronto_titolo", a=f"{a['name']} ({nome_specie(lingua, a['specie'])})",
               b=f"{b['name']} ({nome_specie(lingua, b['specie'])})")]
    for campo in campi_confronto(a["specie"], b["specie"]):
        if misto and campo == "vocalita":
            label = "Vocalità (abbaio vs miagolio)" if lingua == "it" else "Vocality (barking vs meowing)"
        else:
            label = etichetta_campo(lingua, campo, a["specie"])
        righe.append(f"• {label}: {fmt_valore(lingua, campo, a.get(campo))} | {fmt_valore(lingua, campo, b.get(campo))}")
    if misto:
        righe.append(t(lingua, "nota_vocalita"))
    return "\n".join(righe)


# --------------------------------------------------------------------------
# Ricerca per caratteristiche
# --------------------------------------------------------------------------
PARAMETRI_SCALA = {
    "cane": {"vocalita": "barking", "shedding": "shedding", "energy": "energy",
             "protectiveness": "protectiveness", "trainability": "trainability"},
    "gatto": {"shedding": "shedding", "family": "family_friendly", "playfulness": "playfulness",
              "grooming": "grooming", "other_pets": "other_pets_friendly", "children": "children_friendly"},
}
# Filtri a intervallo (sempre 1 chiamata). Pesi in libbre, altezze in pollici (unità API).
PARAMETRI_INTERVALLO = {
    "cane": {
        ("weight", "basso"): {"max_weight": 25}, ("weight", "medio"): {"min_weight": 25, "max_weight": 60},
        ("weight", "alto"): {"min_weight": 60},
        ("height", "basso"): {"max_height": 15}, ("height", "medio"): {"min_height": 15, "max_height": 24},
        ("height", "alto"): {"min_height": 24},
        ("life", "basso"): {"max_life_expectancy": 10}, ("life", "medio"): {"min_life_expectancy": 10, "max_life_expectancy": 14},
        ("life", "alto"): {"min_life_expectancy": 14},
    },
    "gatto": {
        ("weight", "basso"): {"max_weight": 8}, ("weight", "medio"): {"min_weight": 8, "max_weight": 12},
        ("weight", "alto"): {"min_weight": 12},
        ("life", "basso"): {"max_life_expectancy": 12}, ("life", "medio"): {"min_life_expectancy": 12, "max_life_expectancy": 16},
        ("life", "alto"): {"min_life_expectancy": 16},
    },
}
VALORI_LIVELLO = {"basso": [1, 2], "medio": [3], "alto": [4, 5]}


def ricercabili(lingua: str, specie: str) -> str:
    campi = list(PARAMETRI_SCALA[specie]) + sorted({c for c, _ in PARAMETRI_INTERVALLO[specie]})
    return ", ".join(etichetta_campo(lingua, c, specie).lower() for c in campi)


def piano_ricerca(specie: str, richieste: List[Tuple[str, str]]):
    """Traduce le caratteristiche in chiamate API.

    Restituisce (parametri_fissi, espansione, filtri_locali, non_supportate).
    `espansione` = (parametro, [valori]) -> una chiamata per valore (max 2).
    Le altre caratteristiche con più valori si filtrano in memoria sulla
    risposta corrente (nessun dato viene conservato).
    """
    fissi: Dict[str, Any] = {}
    espansione: Optional[Tuple[str, List[int]]] = None
    locali: List[Tuple[str, List[int]]] = []
    non_supportate: List[str] = []
    for car, liv in richieste:
        if car in ("size_small", "size_large"):
            car, liv = "weight", ("basso" if car == "size_small" else "alto")
        if (car, liv) in PARAMETRI_INTERVALLO[specie]:
            fissi.update(PARAMETRI_INTERVALLO[specie][(car, liv)])
            continue
        param = PARAMETRI_SCALA[specie].get(car)
        if not param:
            non_supportate.append(car)
            continue
        valori = list(VALORI_LIVELLO[liv])
        if specie == "gatto" and car == "grooming":
            valori = sorted(6 - v for v in valori)  # scala API invertita per i gatti
        if len(valori) == 1:
            fissi[param] = valori[0]
        elif espansione is None:
            espansione = (param, valori)
        else:
            locali.append((param, valori))
    return fissi, espansione, locali, non_supportate


class ActionCercaRazze(Action):
    def name(self) -> Text:
        return "action_cerca_razze"

    def run(self, dispatcher: CollectingDispatcher, tracker: Tracker, domain: DomainDict) -> List[EventType]:
        lingua = lingua_di(tracker)
        eventi: List[EventType] = [SlotSet("lingua", lingua)]
        specie = animale_messaggio(tracker)
        if not specie:
            dispatcher.utter_message(text=t(lingua, "chiedi_specie_ricerca"))
            return eventi
        caratteristiche = caratteristiche_messaggio(tracker)
        if not caratteristiche:
            dispatcher.utter_message(text=t(lingua, "chiedi_caratteristica"))
            return eventi
        livelli = livelli_messaggio(tracker)
        if len(livelli) == len(caratteristiche):
            richieste = list(zip(caratteristiche, livelli))
        else:
            richieste = [(c, livelli[0] if livelli else "alto") for c in caratteristiche]

        if specie == "gatto" and any(c == "vocalita" for c, _ in richieste):
            dispatcher.utter_message(text=t(lingua, "meowing_non_ricercabile", lista=ricercabili(lingua, specie)))
            return eventi
        fissi, espansione, locali, non_supportate = piano_ricerca(specie, richieste)
        if non_supportate:
            car = etichetta_campo(lingua, non_supportate[0], specie).lower()
            dispatcher.utter_message(text=t(lingua, "car_non_ricercabile", specie=nome_specie(lingua, specie, True),
                                            car=car, lista=ricercabili(lingua, specie)))
            return eventi

        budget = CallBudget()
        risultati: Dict[str, Dict[str, Any]] = {}
        troncati = False  # una chiamata piena (20) può nascondere altri risultati
        try:
            chiamate = [dict(fissi, **{espansione[0]: v}) for v in espansione[1]] if espansione else [fissi]
            for params in chiamate:
                pagina = client().cerca(specie, params, budget)
                troncati = troncati or len(pagina) >= 20
                for r in pagina:
                    risultati.setdefault(r["name"], r)
        except ERRORI_API as e:
            dispatcher.utter_message(text=messaggio_errore(lingua, e))
            return eventi
        nomi = sorted(n for n, r in risultati.items() if all(r.get(p) in vals for p, vals in locali))

        descr = ", ".join(descrizione_richiesta(lingua, c, l, specie) for c, l in richieste)
        if not nomi:
            dispatcher.utter_message(text=t(lingua, "nessun_risultato", specie=nome_specie(lingua, specie, True)))
            return eventi
        chiave = "risultati_ricerca_parziali" if troncati else "risultati_ricerca"
        testo = t(lingua, chiave, n=len(nomi), specie=nome_specie(lingua, specie, True),
                  descr=descr, lista="\n".join(f"• {n}" for n in nomi[:MAX_ELENCO]))
        if len(nomi) > MAX_ELENCO:
            testo += "\n" + t(lingua, "altri_risultati", n=len(nomi) - MAX_ELENCO)
        dispatcher.utter_message(text=testo)
        return eventi


def descrizione_richiesta(lingua: str, car: str, liv: str, specie: str) -> str:
    if car == "size_small":
        return t(lingua, "taglia_piccola")
    if car == "size_large":
        return t(lingua, "taglia_grande")
    return f"{t(lingua, 'livello_' + liv)} {etichetta_campo(lingua, car, specie).lower()}"


# --------------------------------------------------------------------------
# Azioni senza chiamate API
# --------------------------------------------------------------------------
def turni_utente(tracker: Tracker) -> int:
    return sum(1 for e in tracker.events if e.get("event") == "user")


class ActionSaluta(Action):
    def name(self) -> Text:
        return "action_saluta"

    def run(self, dispatcher, tracker, domain):
        lingua = lingua_di(tracker)
        testo = (tracker.latest_message.get("text") or "").strip().lower().strip("!. ")
        # "ciao" è sia saluto sia congedo: dopo almeno un altro turno è un congedo.
        if testo in ("ciao", "ciao ciao") and turni_utente(tracker) > 1:
            dispatcher.utter_message(text=t(lingua, "congedo"))
        else:
            dispatcher.utter_message(text=t(lingua, "saluto"))
        return [SlotSet("lingua", lingua)]


class _AzioneTesto(Action, ABC):
    chiave = ""

    @abstractmethod
    def name(self) -> Text:
        ...

    def run(self, dispatcher, tracker, domain):
        lingua = lingua_di(tracker)
        dispatcher.utter_message(text=t(lingua, self.chiave))
        return [SlotSet("lingua", lingua)]


class ActionCongedo(_AzioneTesto):
    chiave = "congedo"

    def name(self) -> Text:
        return "action_congedo"


class ActionRingrazia(_AzioneTesto):
    chiave = "ringrazia"

    def name(self) -> Text:
        return "action_ringrazia"


class ActionAiuto(_AzioneTesto):
    chiave = "aiuto"

    def name(self) -> Text:
        return "action_aiuto"


class ActionFallback(Action):
    """Messaggio non capito o fuori tema. Non chiama mai l'API e non tocca il form.

    Ha due usi:
    - dalle regole, per gli intent nlu_fallback e fuori_tema: poi la regola
      prosegue (action_listen, oppure di nuovo il form);
    - come fallback di dialogo della RulePolicy (core_fallback_action_name),
      quando nessuna regola o story prevede cosa fare, per esempio un
      messaggio che il form non sa interpretare. In questo caso nessuna regola
      la segue: se non annullasse il messaggio dell'utente, la policy la
      riprevederebbe dallo stesso stato fino al circuit breaker (10 azioni).
      Come action_default_fallback di Rasa, annulla quindi il messaggio con
      UserUtteranceReverted e il bot torna in ascolto; se c'è un form attivo,
      ripete la sua domanda.
    """

    INTENT_DA_REGOLE = ("nlu_fallback", "fuori_tema")

    def name(self) -> Text:
        return "action_fallback"

    def run(self, dispatcher, tracker, domain):
        lingua = lingua_di(tracker)
        if intent_di(tracker) == "fuori_tema":
            dispatcher.utter_message(text=t(lingua, "fuori_tema"))
            return [SlotSet("lingua", lingua)]
        if intent_di(tracker) in self.INTENT_DA_REGOLE:
            self._non_capito(dispatcher, tracker, lingua)
            return [SlotSet("lingua", lingua)]

        # fallback di dialogo
        richiesto = tracker.get_slot("requested_slot")
        if tracker.active_loop_name and richiesto:
            dispatcher.utter_message(text=t(lingua, "non_capito"))
            dispatcher.utter_message(response=f"utter_ask_{richiesto}")
        else:
            self._non_capito(dispatcher, tracker, lingua)
        # SlotSet dopo il revert: UserUtteranceReverted annulla anche gli
        # eventi precedenti dello stesso turno
        return [UserUtteranceReverted(), SlotSet("lingua", lingua)]

    @staticmethod
    def _non_capito(dispatcher, tracker, lingua):
        razze = razze_messaggio(tracker)
        if razze:
            r = razze[0]
            dispatcher.utter_message(
                text=t(lingua, "non_capito_razza", razza=r),
                buttons=[
                    {"title": t(lingua, "btn_info"), "payload": f'/info_razza{{"razza": "{r}"}}'},
                    {"title": t(lingua, "btn_cura"), "payload": f'/cura_razza{{"razza": "{r}"}}'},
                ],
            )
        else:
            dispatcher.utter_message(text=t(lingua, "non_capito"))


class ActionAnnulla(Action):
    def name(self) -> Text:
        return "action_annulla"

    def run(self, dispatcher, tracker, domain):
        lingua = lingua_di(tracker)
        # Il form è stato chiuso in questo turno da action_deactivate_loop?
        form_chiuso = False
        for e in reversed(tracker.events):
            if e.get("event") == "user":
                break
            if e.get("event") == "active_loop" and e.get("name") is None:
                form_chiuso = True
        dispatcher.utter_message(text=t(lingua, "annullato" if form_chiuso else "niente_da_annullare"))
        return [SlotSet("lingua", lingua)] + [SlotSet(s, None) for s in SLOT_CONFRONTO + ["requested_slot"]]


# --------------------------------------------------------------------------
# Form di confronto
# --------------------------------------------------------------------------
INTENT_FORM = ("confronta_razze", "informa")


class ValidateFormConfronto(FormValidationAction):
    """Estrae e valida gli slot di `form_confronto` senza chiamare l'API.

    Nota: se questa azione restituisce un SlotSet (anche solo `lingua`) Rasa
    considera il turno gestito dal form. Per lasciare che le rules di `aiuto`,
    `annulla`, ecc. intervengano, quando il messaggio non è una risposta al form
    non restituiamo nessun evento.
    """

    def name(self) -> Text:
        return "validate_form_confronto"

    async def required_slots(self, domain_slots, dispatcher, tracker, domain) -> List[Text]:
        slots = ["razza_1", "razza_2"]
        for i in (1, 2):
            razza = tracker.get_slot(f"razza_{i}")
            if razza and specie_nota(razza) is None:
                slots.append(f"specie_{i}")
        return slots

    # --- utilità ------------------------------------------------------
    @staticmethod
    def _nuove_razze(tracker: Tracker) -> List[str]:
        gia = {tracker.get_slot("razza_1"), tracker.get_slot("razza_2")} - {None}
        razze = [r for r in razze_messaggio(tracker) if r not in gia]
        richiesto = tracker.get_slot("requested_slot")
        testo = tracker.latest_message.get("text") or ""
        if (not razze_messaggio(tracker) and intent_di(tracker) == "informa"
                and richiesto in ("razza_1", "razza_2") and not testo.startswith("/")):
            # razza fuori dalle lookup table non riconosciuta come entità:
            # usiamo il testo se è breve e non è solo un nome di animale.
            pulito = pulisci(testo)
            if pulito and len(pulito.split()) <= 4 and not normalizza_animale(pulito):
                n = normalizza_razza(pulito)
                if n not in gia:
                    razze = [n]
        return razze

    def _estrai_razza(self, i: int, dispatcher, tracker) -> Dict[Text, Any]:
        slot = f"razza_{i}"
        if tracker.get_slot(slot) or intent_di(tracker) not in INTENT_FORM:
            return {}
        lingua = lingua_di(tracker)
        nuove = self._nuove_razze(tracker)
        if i == 2 and not tracker.get_slot("razza_1") and nuove:
            nuove = nuove[1:]  # la prima nuova razza va in razza_1
        if not nuove:
            # stessa razza ripetuta: errore e nuova domanda (SlotSet a None evita il rifiuto del form)
            r1 = tracker.get_slot("razza_1")
            testo = tracker.latest_message.get("text") or ""
            ripetuta = r1 in razze_messaggio(tracker) or normalizza_razza(pulisci(testo)) == r1
            if i == 2 and tracker.get_slot("requested_slot") == "razza_2" and r1 and ripetuta:
                dispatcher.utter_message(text=t(lingua, "razza_doppia", razza=r1))
                return {slot: None, "lingua": lingua}
            return {}
        razza = nuove[0]
        out: Dict[Text, Any] = {slot: razza, "lingua": lingua}
        animale = animale_messaggio(tracker)
        if specie_nota(razza) is None and animale:
            out[f"specie_{i}"] = animale
        return out

    def _estrai_specie(self, i: int, tracker) -> Dict[Text, Any]:
        slot = f"specie_{i}"
        if tracker.get_slot(slot) or tracker.get_slot("requested_slot") != slot:
            return {}
        specie = animale_messaggio(tracker) or normalizza_animale(tracker.latest_message.get("text"))
        if not specie:
            return {}
        return {slot: specie, "lingua": lingua_di(tracker)}

    # --- metodi chiamati da rasa_sdk ---------------------------------
    async def extract_razza_1(self, dispatcher, tracker, domain):
        return self._estrai_razza(1, dispatcher, tracker)

    async def extract_razza_2(self, dispatcher, tracker, domain):
        return self._estrai_razza(2, dispatcher, tracker)

    async def extract_specie_1(self, dispatcher, tracker, domain):
        return self._estrai_specie(1, tracker)

    async def extract_specie_2(self, dispatcher, tracker, domain):
        return self._estrai_specie(2, tracker)
