"""Requisiti di cura: mappatura a regole dai punteggi API (1–5) a indicazioni
generali e qualitative. La tabella è scritta a mano e non contiene dati API.

Fasce: 1–2 = basso, 3 = medio, 4–5 = alto. Il profilo arriva già normalizzato
da `normalizza.profilo` (grooming dei gatti invertito: 5 = molta cura).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from .i18n import t
from .normalizza import peso_medio

BASSO, MEDIO, ALTO = "basso", "medio", "alto"
ORDINE_IMPEGNO = {ALTO: 0, MEDIO: 1, BASSO: 2}
MAX_VOCI_A_FASCE = 6


def fascia(valore: Optional[float]) -> Optional[str]:
    if not isinstance(valore, (int, float)):
        return None
    if valore <= 2:
        return BASSO
    if valore >= 4:
        return ALTO
    return MEDIO


# chiave regola -> (campo del profilo, specie ammesse, inverti_impegno, testi[lingua][fascia])
# inverti_impegno=True: punteggio alto = MENO impegno (es. facilità di addestramento).
REGOLE: Dict[str, Tuple[str, Tuple[str, ...], bool, Dict[str, Dict[str, str]]]] = {
    "energy": ("energy", ("cane",), False, {
        "it": {BASSO: "🏃 Attività fisica: bastano passeggiate tranquille (circa 30 minuti al giorno).",
               MEDIO: "🏃 Attività fisica: serve circa un'ora di movimento al giorno tra passeggiate e gioco.",
               ALTO: "🏃 Attività fisica: molto energico, servono 1–2 ore al giorno di attività intensa (corsa, sport cinofili)."},
        "en": {BASSO: "🏃 Exercise: calm walks are enough (about 30 minutes a day).",
               MEDIO: "🏃 Exercise: about one hour a day of walks and play.",
               ALTO: "🏃 Exercise: very energetic, needs 1–2 hours a day of intense activity (running, dog sports)."},
    }),
    "playfulness_gatto": ("playfulness", ("gatto",), False, {
        "it": {BASSO: "🧶 Gioco e attività: gatto tranquillo, bastano brevi sessioni di gioco.",
               MEDIO: "🧶 Gioco e attività: qualche sessione di gioco al giorno e un tiragraffi.",
               ALTO: "🧶 Gioco e attività: molto attivo, servono giochi interattivi quotidiani, tiragraffi e percorsi in verticale."},
        "en": {BASSO: "🧶 Play and activity: a calm cat, short play sessions are enough.",
               MEDIO: "🧶 Play and activity: a few play sessions a day and a scratching post.",
               ALTO: "🧶 Play and activity: very active, needs daily interactive play, scratching posts and climbing spaces."},
    }),
    "grooming": ("grooming", ("cane", "gatto"), False, {
        "it": {BASSO: "🪮 Toelettatura: poco impegnativa, una spazzolata a settimana è sufficiente.",
               MEDIO: "🪮 Toelettatura: spazzolatura 2–3 volte a settimana.",
               ALTO: "🪮 Toelettatura: impegnativa, spazzolatura quotidiana e toelettatore periodico."},
        "en": {BASSO: "🪮 Grooming: low maintenance, brushing once a week is enough.",
               MEDIO: "🪮 Grooming: brushing 2–3 times a week.",
               ALTO: "🪮 Grooming: demanding, daily brushing and regular visits to a groomer."},
    }),
    "shedding": ("shedding", ("cane", "gatto"), False, {
        "it": {BASSO: "🧹 Perdita di pelo: scarsa, più gestibile anche per chi è sensibile al pelo.",
               MEDIO: "🧹 Perdita di pelo: moderata, aspirapolvere regolare soprattutto durante la muta.",
               ALTO: "🧹 Perdita di pelo: abbondante, pulizia frequente della casa; sconsigliato a chi soffre di allergie."},
        "en": {BASSO: "🧹 Shedding: low, easier for people sensitive to pet hair.",
               MEDIO: "🧹 Shedding: moderate, regular vacuuming especially during moulting.",
               ALTO: "🧹 Shedding: heavy, frequent house cleaning; not recommended for allergy sufferers."},
    }),
    "coat_length": ("coat_length", ("cane",), False, {
        "it": {BASSO: "🐕 Mantello: pelo corto, facile da mantenere pulito.",
               MEDIO: "🐕 Mantello: pelo di media lunghezza, controllare nodi dopo le passeggiate.",
               ALTO: "🐕 Mantello: pelo lungo da districare regolarmente per evitare nodi."},
        "en": {BASSO: "🐕 Coat: short, easy to keep clean.",
               MEDIO: "🐕 Coat: medium length, check for tangles after walks.",
               ALTO: "🐕 Coat: long, needs regular detangling to avoid mats."},
    }),
    "drooling": ("drooling", ("cane",), False, {
        "it": {BASSO: "💧 Bava: quasi assente.",
               MEDIO: "💧 Bava: occasionale, soprattutto dopo aver bevuto o mangiato.",
               ALTO: "💧 Bava: abbondante, tieni un panno a portata di mano e pulisci spesso muso e pavimenti."},
        "en": {BASSO: "💧 Drooling: almost none.",
               MEDIO: "💧 Drooling: occasional, mostly after eating or drinking.",
               ALTO: "💧 Drooling: heavy, keep a towel handy and clean muzzle and floors often."},
    }),
    "trainability": ("trainability", ("cane",), True, {
        "it": {BASSO: "🎓 Addestramento: impegnativo, serve molta costanza; consigliato un corso con un educatore cinofilo.",
               MEDIO: "🎓 Addestramento: richiede costanza e rinforzi positivi.",
               ALTO: "🎓 Addestramento: impara facilmente, bastano sessioni brevi e regolari."},
        "en": {BASSO: "🎓 Training: challenging, needs a lot of consistency; a class with a professional trainer is recommended.",
               MEDIO: "🎓 Training: needs consistency and positive reinforcement.",
               ALTO: "🎓 Training: learns easily, short regular sessions are enough."},
    }),
    "playfulness_cane": ("playfulness", ("cane",), False, {
        "it": {BASSO: "🎾 Gioco: poco interessato al gioco, preferisce la tranquillità.",
               MEDIO: "🎾 Gioco: qualche momento di gioco ogni giorno.",
               ALTO: "🎾 Gioco: molto giocherellone, servono giochi e attenzioni quotidiane."},
        "en": {BASSO: "🎾 Play: not very interested in play, prefers calm.",
               MEDIO: "🎾 Play: some play time every day.",
               ALTO: "🎾 Play: very playful, needs toys and attention every day."},
    }),
    "vocalita": ("vocalita", ("cane", "gatto"), False, {
        "it": {BASSO: "🔇 Rumorosità: tendenzialmente silenzioso, adatto anche al condominio.",
               MEDIO: "🔉 Rumorosità: vocalità nella media.",
               ALTO: "🔊 Rumorosità: molto vocale, valuta il contesto (vicini, condominio) e abitualo a stare tranquillo."},
        "en": {BASSO: "🔇 Noise: usually quiet, fine for apartments.",
               MEDIO: "🔉 Noise: average vocality.",
               ALTO: "🔊 Noise: very vocal, consider your neighbours and teach calm behaviour."},
    }),
    "health": ("health", ("gatto",), True, {
        "it": {BASSO: "🩺 Salute: razza più delicata, controlli veterinari frequenti consigliati.",
               MEDIO: "🩺 Salute: nella media, almeno un controllo veterinario all'anno.",
               ALTO: "🩺 Salute: generalmente robusto, controllo veterinario annuale."},
        "en": {BASSO: "🩺 Health: more delicate breed, frequent vet check-ups recommended.",
               MEDIO: "🩺 Health: average, at least one vet check-up a year.",
               ALTO: "🩺 Health: generally robust, yearly vet check-up."},
    }),
}

# caratteristica richiesta dall'utente -> regola
CARATTERISTICA_REGOLA = {
    "energy": {"cane": "energy", "gatto": "playfulness_gatto"},
    "playfulness": {"cane": "playfulness_cane", "gatto": "playfulness_gatto"},
    "grooming": {"cane": "grooming", "gatto": "grooming"},
    "shedding": {"cane": "shedding", "gatto": "shedding"},
    "coat_length": {"cane": "coat_length"},
    "drooling": {"cane": "drooling"},
    "trainability": {"cane": "trainability"},
    "vocalita": {"cane": "vocalita", "gatto": "vocalita"},
    "health": {"gatto": "health"},
    "weight": {"cane": "_taglia", "gatto": "_taglia"},
    "height": {"cane": "_taglia", "gatto": "_taglia"},
    "size_small": {"cane": "_taglia", "gatto": "_taglia"},
    "size_large": {"cane": "_taglia", "gatto": "_taglia"},
    "life": {"cane": "_vita", "gatto": "_vita"},
}


def _voce_taglia(p: Dict[str, Any], lingua: str) -> Optional[str]:
    kg = peso_medio(p)
    if kg is None:
        return None
    if p["specie"] == "cane":
        if kg < 10:
            return ("📏 Spazio: taglia piccola, adatto anche all'appartamento."
                    if lingua == "it" else "📏 Space: small size, fine for apartments.")
        if kg <= 25:
            return ("📏 Spazio: taglia media, sta bene in appartamento se esce spesso."
                    if lingua == "it" else "📏 Space: medium size, fine in an apartment if walked often.")
        return ("📏 Spazio: taglia grande, servono spazio (meglio un giardino) e accessori robusti."
                if lingua == "it" else "📏 Space: large size, needs room (ideally a garden) and sturdy gear.")
    if kg >= 6:
        return ("📏 Spazio: gatto grande, scegli lettiera, trasportino e tiragraffi di taglia grande."
                if lingua == "it" else "📏 Space: large cat, choose a big litter box, carrier and scratching post.")
    return ("📏 Spazio: taglia standard, si adatta bene all'appartamento."
            if lingua == "it" else "📏 Space: standard size, adapts well to apartment life.")


def _voce_vita(p: Dict[str, Any], lingua: str) -> Optional[str]:
    if not p.get("life"):
        return None
    a, b = (int(x) if float(x).is_integer() else x for x in p["life"])
    return (f"⏳ Impegno a lungo termine: vive in media {a}–{b} anni."
            if lingua == "it" else f"⏳ Long-term commitment: lives on average {a}–{b} years.")


def _voci_a_fasce(p: Dict[str, Any], lingua: str) -> List[Tuple[int, str]]:
    voci = []
    for chiave, (campo, specie_ok, inverti, testi) in REGOLE.items():
        if p["specie"] not in specie_ok:
            continue
        f = fascia(p.get(campo))
        if f is None:  # es. `meowing` assente
            continue
        impegno = f
        if inverti:
            impegno = {ALTO: BASSO, BASSO: ALTO, MEDIO: MEDIO}[f]
        voci.append((ORDINE_IMPEGNO[impegno], testi[lingua][f]))
    voci.sort(key=lambda x: x[0])  # sort stabile: a parità resta l'ordine della tabella
    return voci


def requisiti_cura(p: Dict[str, Any], lingua: str = "it", caratteristica: Optional[str] = None) -> List[str]:
    """Voci di cura per un profilo normalizzato. Lista vuota se il dato manca."""
    lingua = lingua if lingua in ("it", "en") else "it"
    if caratteristica:
        regola = CARATTERISTICA_REGOLA.get(caratteristica, {}).get(p["specie"])
        if regola == "_taglia":
            v = _voce_taglia(p, lingua)
            return [v] if v else []
        if regola == "_vita":
            v = _voce_vita(p, lingua)
            return [v] if v else []
        if regola is None:
            return []
        campo, _, _, testi = REGOLE[regola]
        f = fascia(p.get(campo))
        return [testi[lingua][f]] if f else []

    voci = [testo for _, testo in _voci_a_fasce(p, lingua)][:MAX_VOCI_A_FASCE]
    for extra in (_voce_taglia(p, lingua), _voce_vita(p, lingua)):
        if extra:
            voci.append(extra)
    return voci


def testo_cura(p: Dict[str, Any], lingua: str = "it", caratteristica: Optional[str] = None) -> Optional[str]:
    """Testo completo con titolo e disclaimer. None se non ci sono voci."""
    voci = requisiti_cura(p, lingua, caratteristica)
    if not voci:
        return None
    righe = [t(lingua, "cura_titolo", nome=p["name"])] + [f"• {v}" for v in voci]
    righe.append(t(lingua, "disclaimer"))
    return "\n".join(righe)
