"""Test di validate_form_confronto e delle action principali, senza rete (API_MOCK)."""
import asyncio

import pytest
from rasa_sdk import Tracker
from rasa_sdk.executor import CollectingDispatcher

from actions import actions as A
from actions.api_client import ApiClient, RateLimiter


@pytest.fixture(autouse=True)
def client_finto(tmp_path, monkeypatch):
    lim = RateLimiter(path=tmp_path / "usage.json")
    monkeypatch.setattr(A, "_client", ApiClient(api_key="x", limiter=lim, mock=True))
    yield lim


def tracker(testo, intent, entita=(), slot=None):
    slots = {"lingua": "it", "razza_1": None, "razza_2": None, "specie_1": None, "specie_2": None,
             "requested_slot": None, "razze_candidate": None, "specie_candidate": None,
             "richiesta_pendente": None, "caratteristica_pendente": None}
    slots.update(slot or {})
    ents, pos = [], 0
    for nome, valore in entita:
        ents.append({"entity": nome, "value": valore, "start": pos})
        pos += 10
    msg = {"text": testo, "intent": {"name": intent, "confidence": 0.9}, "entities": ents}
    return Tracker("test", slots, msg, [{"event": "user", "text": testo}], False, None,
                   {"name": "form_confronto"}, "action_listen")


def estrai(t):
    v = A.ValidateFormConfronto()
    d = CollectingDispatcher()
    eventi = asyncio.run(v.get_extraction_events(d, t, {"forms": {"form_confronto": {"required_slots": ["razza_1", "razza_2"]}}}))
    return {e["name"]: e["value"] for e in eventi}, d.messages


def test_due_razze_in_un_messaggio():
    slot, _ = estrai(tracker("confronta husky e labrador", "confronta_razze",
                             [("razza", "husky"), ("razza", "labrador")]))
    assert slot["razza_1"] == "Siberian Husky" and slot["razza_2"] == "Labrador Retriever"


def test_una_sola_razza():
    slot, _ = estrai(tracker("confronta il beagle", "confronta_razze", [("razza", "beagle")]))
    assert slot == {"razza_1": "Beagle", "lingua": "it"}


def test_seconda_razza_risposta_breve_in_inglese():
    slot, _ = estrai(tracker("the persian", "informa", [("razza", "persian")],
                             {"razza_1": "Beagle", "requested_slot": "razza_2"}))
    assert slot["razza_2"] == "Persian" and slot["lingua"] == "en"


def test_razza_ripetuta_rifiutata():
    slot, msgs = estrai(tracker("beagle", "informa", [("razza", "beagle")],
                                {"razza_1": "Beagle", "requested_slot": "razza_2"}))
    assert slot.get("razza_2") is None and "razza_2" in slot
    assert "diversa" in msgs[0]["text"]


def test_razza_sconosciuta_dal_testo():
    slot, _ = estrai(tracker("Kooikerhondje", "informa", [], {"razza_1": "Beagle", "requested_slot": "razza_2"}))
    assert slot["razza_2"] == "Kooikerhondje"


def test_required_slots_dinamici():
    v = A.ValidateFormConfronto()
    d = CollectingDispatcher()
    t = tracker("x", "informa", slot={"razza_1": "Beagle", "razza_2": "Kooikerhondje"})
    assert asyncio.run(v.required_slots([], d, t, {})) == ["razza_1", "razza_2", "specie_2"]
    t = tracker("x", "informa", slot={"razza_1": "Beagle", "razza_2": "Persian"})
    assert asyncio.run(v.required_slots([], d, t, {})) == ["razza_1", "razza_2"]


def test_specie_dalla_risposta():
    slot, _ = estrai(tracker("è un gatto", "informa", [("animale", "gatto")],
                             {"razza_1": "Beagle", "razza_2": "Kooikerhondje", "requested_slot": "specie_2"}))
    assert slot["specie_2"] == "gatto"


def test_messaggio_non_pertinente_nessun_evento():
    # aiuto durante il form: nessun SlotSet, così Rasa lascia agire le rules
    slot, _ = estrai(tracker("cosa sai fare?", "aiuto", [], {"razza_1": "Beagle", "requested_slot": "razza_2"}))
    assert slot == {}


def run(azione, t):
    d = CollectingDispatcher()
    eventi = azione.run(d, t, {})
    return eventi, d.messages


def test_confronto_azzera_slot_e_usa_2_chiamate(monkeypatch):
    chiamate = []
    originale = A._client.cerca
    monkeypatch.setattr(A._client, "cerca", lambda *a, **k: chiamate.append(a) or originale(*a, **k))
    eventi, msgs = run(A.ActionConfrontaRazze(), tracker("", "informa", slot={"razza_1": "Beagle", "razza_2": "Persian"}))
    assert len(chiamate) == 2
    assert "Beagle" in msgs[0]["text"] and "Miagolio" not in msgs[0]["text"]
    assert "abbaio vs miagolio" in msgs[0]["text"]
    assert {e["name"]: e["value"] for e in eventi} == {s: None for s in A.SLOT_CONFRONTO}


def test_info_con_piu_risultati_e_scelta():
    eventi, msgs = run(A.ActionInfoRazza(), tracker("parlami del retriever", "info_razza", [("razza", "retriever")]))
    slot = {e["name"]: e["value"] for e in eventi}
    assert len(slot["razze_candidate"]) == 4
    secondo = slot["razze_candidate"][1]
    eventi, msgs = run(A.ActionScegliOpzione(), tracker("il secondo", "scegli_opzione", slot=slot))
    assert msgs[0]["text"].startswith(f"🐾 {secondo}")
    assert {e["name"]: e["value"] for e in eventi}["razze_candidate"] is None


def test_meowing_assente_in_info():
    _, msgs = run(A.ActionInfoRazza(), tracker("quanto miagola un abissino", "info_razza",
                                               [("razza", "abissino"), ("caratteristica", "vocalita")]))
    assert "non è disponibile" in msgs[0]["text"]


def test_ricerca_poco_fa_2_chiamate_e_unisce():
    eventi, msgs = run(A.ActionCercaRazze(), tracker("cani che abbaiano poco", "cerca_razze",
                                                     [("animale", "cane"), ("caratteristica", "vocalita"), ("livello", "basso")]))
    testo = msgs[0]["text"]
    assert "Basenji" in testo and "Chesapeake Bay Retriever" in testo and "Beagle" not in testo


def test_ricerca_meowing_non_disponibile():
    _, msgs = run(A.ActionCercaRazze(), tracker("gatti che miagolano poco", "cerca_razze",
                                                [("animale", "gatto"), ("caratteristica", "vocalita"), ("livello", "basso")]))
    assert "non permette" in msgs[0]["text"]


def test_fallback_con_razza_mostra_pulsanti_e_non_chiama(client_finto):
    _, msgs = run(A.ActionFallback(), tracker("beagle boh", "nlu_fallback", [("razza", "beagle")]))
    assert len(msgs[0]["buttons"]) == 2
    assert '/info_razza{"razza": "Beagle"}' == msgs[0]["buttons"][0]["payload"]
    assert client_finto.conteggi() == {"ora": 0, "mese": 0}


def test_saluto_ciao_finale_diventa_congedo():
    t = tracker("ciao", "saluto")
    t.events = [{"event": "user", "text": "parlami del beagle"}, {"event": "user", "text": "ciao"}]
    _, msgs = run(A.ActionSaluta(), t)
    assert "a presto" in msgs[0]["text"]


# --- action_fallback come fallback di dialogo (core_fallback_action_name) ----

def fallback(t):
    d = CollectingDispatcher()
    eventi = A.ActionFallback().run(d, t, {})
    return [e["event"] for e in eventi], d.messages


def test_fallback_di_dialogo_nel_form_annulla_il_messaggio_e_ripete_la_domanda():
    # caso del circuit breaker: il form chiede la specie e l'utente risponde altro
    eventi, msgs = fallback(tracker("e il persiano?", "informa", [("razza", "persiano")],
                                    {"razza_1": "Spynx", "requested_slot": "specie_1"}))
    assert eventi[0] == "rewind"                      # UserUtteranceReverted, prima dello SlotSet
    assert eventi[1:] == ["slot"]
    assert msgs[-1]["response"] == "utter_ask_specie_1"


def test_fallback_di_dialogo_fuori_dal_form_annulla_il_messaggio():
    t = tracker("boh il beagle", "info_razza", [("razza", "beagle")])
    t.active_loop = {}
    eventi, msgs = fallback(t)
    assert eventi[0] == "rewind"
    assert msgs[0]["buttons"]                         # suggerisce info / cura sulla razza


@pytest.mark.parametrize("intent", ["nlu_fallback", "fuori_tema"])
def test_fallback_da_regola_non_annulla_il_messaggio(intent):
    # qui la regola prosegue da sola (action_listen o di nuovo il form)
    eventi, _ = fallback(tracker("asdf", intent, slot={"requested_slot": "razza_2"}))
    assert "rewind" not in eventi
