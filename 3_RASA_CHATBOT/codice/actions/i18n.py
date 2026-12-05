"""Rilevamento della lingua (IT/EN) e testi delle custom action."""
from __future__ import annotations

import re
from typing import Optional

PAROLE_IT = {
    "ciao", "buongiorno", "buonasera", "salve", "grazie", "il", "lo", "la", "gli",
    "le", "un", "una", "di", "del", "della", "dei", "che", "come", "cosa", "quanto",
    "quanta", "quali", "quale", "sono", "è", "e", "con", "per", "parlami", "dimmi",
    "confronta", "cani", "cane", "gatto", "gatti", "razza", "razze", "vive", "pesa",
    "poco", "molto", "adatti", "adatto", "bambini", "cura", "curare", "aiuto",
    "secondo", "primo", "terzo", "annulla", "lascia", "stare", "presto", "arrivederci",
    "vorrei", "sapere", "mi", "ti", "non", "più", "meglio", "oppure", "o", "tra",
    "fra", "perde", "pelo", "abbaia", "miagola", "si", "ha", "bisogno", "serve",
    "quanti", "anni", "facili", "addestrare", "giocherelloni", "affettuosi", "sì",
}
PAROLE_EN = {
    "hi", "hello", "hey", "thanks", "thank", "you", "the", "an", "of", "and",
    "what", "how", "much", "many", "which", "is", "are", "with", "for", "tell", "me",
    "about", "compare", "dog", "dogs", "cat", "cats", "breed", "breeds", "live",
    "weigh", "little", "lot", "good", "kids", "children", "care", "take", "help",
    "second", "first", "third", "cancel", "never", "mind", "bye", "goodbye", "see",
    "later", "want", "know", "do", "does", "not", "more", "better", "or", "between",
    "shed", "bark", "meow", "need", "needs", "years", "easy", "train", "playful",
    "affectionate", "can", "should", "i", "my", "show", "find", "versus", "vs",
}


def rileva_lingua(testo: Optional[str], precedente: Optional[str] = None) -> str:
    """'it' | 'en'. Se il messaggio è ambiguo mantiene la lingua precedente."""
    default = precedente if precedente in ("it", "en") else "it"
    if not testo or testo.startswith("/"):
        return default
    parole = re.findall(r"[a-zàèéìòù']+", testo.lower())
    it = sum(1 for p in parole if p in PAROLE_IT)
    en = sum(1 for p in parole if p in PAROLE_EN)
    if it > en:
        return "it"
    if en > it:
        return "en"
    return default


ETICHETTE = {
    "it": {
        "life": "Aspettativa di vita", "weight": "Peso", "height": "Altezza",
        "energy": "Energia", "playfulness": "Giocosità", "trainability": "Facilità di addestramento",
        "children": "Con i bambini", "other_pets": "Con altri animali", "strangers": "Con gli estranei",
        "protectiveness": "Protettività", "vocalita": "Vocalità", "shedding": "Perdita di pelo",
        "grooming": "Cura del pelo richiesta", "drooling": "Bava", "coat_length": "Lunghezza del pelo",
        "family": "Affettuosità", "intelligence": "Intelligenza", "health": "Salute generale",
        "origin": "Origine",
    },
    "en": {
        "life": "Life expectancy", "weight": "Weight", "height": "Height",
        "energy": "Energy", "playfulness": "Playfulness", "trainability": "Trainability",
        "children": "Good with children", "other_pets": "Good with other pets", "strangers": "Good with strangers",
        "protectiveness": "Protectiveness", "vocalita": "Vocality", "shedding": "Shedding",
        "grooming": "Grooming needs", "drooling": "Drooling", "coat_length": "Coat length",
        "family": "Affection", "intelligence": "Intelligence", "health": "General health",
        "origin": "Origin",
    },
}

T = {
    "it": {
        "saluto": "Ciao! 🐶🐱 Sono un chatbot su razze di cani e gatti. Puoi chiedermi informazioni su una razza, confrontarne due, cercare razze per caratteristiche o sapere come prendersene cura.",
        "congedo": "Ciao, a presto! 🐾",
        "ringrazia": "Di nulla! Vuoi sapere altro?",
        "aiuto": ("Ecco cosa posso fare:\n"
                  "• informazioni su una razza: \"parlami del beagle\", \"quanto vive un persiano?\"\n"
                  "• confronto tra due razze: \"confronta husky e labrador\"\n"
                  "• ricerca per caratteristiche: \"cani che abbaiano poco\", \"gatti adatti ai bambini\"\n"
                  "• requisiti di cura: \"come si cura un husky?\"\n"
                  "Puoi scrivermi in italiano o in inglese."),
        "fuori_tema": "Posso aiutarti solo su razze di cani e gatti. Prova per esempio con: \"parlami del beagle\", \"confronta husky e labrador\" o \"come si cura un persiano?\"",
        "non_capito": "Non ho capito bene, puoi riformulare? Scrivi \"aiuto\" per vedere cosa so fare.",
        "non_capito_razza": "Non ho capito bene. Vuoi informazioni sul {razza} o sapere come prendertene cura?",
        "btn_info": "Informazioni", "btn_cura": "Come curarlo",
        "annullato": "Ok, confronto annullato.",
        "niente_da_annullare": "Non c'è niente da annullare. Chiedimi pure qualcosa su cani e gatti!",
        "chiedi_razza": "Di quale razza vuoi sapere? Per esempio: \"parlami del beagle\".",
        "non_trovata": "Non ho trovato la razza \"{razza}\"{dove}. Prova a scrivere il nome in un altro modo (i nomi delle razze sono in inglese, es. \"German Shepherd\").",
        "tra_cani": " tra i cani", "tra_gatti": " tra i gatti",
        "piu_risultati": "Ho trovato più razze per \"{razza}\":\n{lista}\nQuale intendi? (es. \"il secondo\" o il nome)",
        "piu_risultati_confronto": "Per \"{razza}\" ho trovato più razze: {lista}. Ripeti il confronto indicando il nome preciso.",
        "scelta_non_valida": "Non ho capito quale razza scegli. Indica il numero (es. \"il secondo\") o il nome.",
        "nessuna_scelta": "Non ho una lista di razze tra cui scegliere. Chiedimi pure di una razza!",
        "limite_ora": "Ho raggiunto il limite orario di richieste alle API. Riprova tra circa {minuti} minuti.",
        "limite_mese": "Ho raggiunto il limite mensile di richieste alle API. Riprova il mese prossimo.",
        "limite_429": "Il servizio dati ha segnalato troppe richieste. Riprova tra circa {minuti} minuti.",
        "errore_api": "Non riesco a contattare il servizio dati in questo momento. Riprova più tardi.",
        "dato_nd": "Il dato \"{car}\" non è disponibile per {razza}.",
        "car_non_specie": "Il dato \"{car}\" non è disponibile per i {specie}.",
        "scala": "{val}/5",
        "scheda_titolo": "🐾 {nome} ({specie})",
        "specie_cane": "cane", "specie_gatto": "gatto", "plur_cane": "cani", "plur_gatto": "gatti",
        "immagine": "Immagine: {url}",
        "confronto_titolo": "Confronto: {a} vs {b}",
        "nota_vocalita": "Nota: la vocalità mette a confronto abbaio e miagolio; le scale sono simili ma non equivalenti, l'abbaio di solito disturba di più.",
        "nd": "n.d.",
        "chiedi_specie_ricerca": "Vuoi cercare tra i cani o tra i gatti? Per esempio: \"cani che abbaiano poco\".",
        "chiedi_caratteristica": "Quale caratteristica cerchi? Per esempio: \"cani che abbaiano poco\" o \"gatti adatti ai bambini\".",
        "car_non_ricercabile": "Non posso cercare {specie} per \"{car}\". Caratteristiche ricercabili: {lista}.",
        "meowing_non_ricercabile": "Purtroppo il servizio dati non permette di cercare i gatti in base a quanto miagolano. Caratteristiche ricercabili: {lista}.",
        "risultati_ricerca": "Ecco {n} {specie} {descr}:\n{lista}",
        "risultati_ricerca_parziali": "Ecco i primi {n} {specie} {descr} (il servizio dati restituisce al massimo 20 risultati per richiesta, potrebbero essercene altri):\n{lista}",
        "altri_risultati": "…e altre {n}.",
        "nessun_risultato": "Non ho trovato {specie} con queste caratteristiche.",
        "livello_basso": "con livello basso di", "livello_medio": "con livello medio di", "livello_alto": "con livello alto di",
        "taglia_piccola": "di taglia piccola", "taglia_grande": "di taglia grande",
        "cura_titolo": "Come prendersi cura di un {nome}:",
        "disclaimer": "ℹ️ Indicazioni generali basate su punteggi 1–5: per alimentazione, vaccini e salute consulta un veterinario.",
        "razza_doppia": "Hai già indicato {razza}: scegli una razza diversa.",
    },
    "en": {
        "saluto": "Hi! 🐶🐱 I'm a chatbot about dog and cat breeds. You can ask me about a breed, compare two breeds, search breeds by traits or learn how to take care of them.",
        "congedo": "Bye, see you soon! 🐾",
        "ringrazia": "You're welcome! Anything else?",
        "aiuto": ("Here is what I can do:\n"
                  "• breed info: \"tell me about the beagle\", \"how long does a Persian live?\"\n"
                  "• compare two breeds: \"compare husky and labrador\"\n"
                  "• search by traits: \"dogs that bark little\", \"cats good with kids\"\n"
                  "• care needs: \"how do I take care of a husky?\"\n"
                  "You can write in English or Italian."),
        "fuori_tema": "I can only help with dog and cat breeds. Try for example: \"tell me about the beagle\", \"compare husky and labrador\" or \"how do I take care of a Persian?\"",
        "non_capito": "Sorry, I didn't get that. Could you rephrase? Type \"help\" to see what I can do.",
        "non_capito_razza": "I'm not sure what you mean. Do you want info about the {razza} or how to take care of it?",
        "btn_info": "Breed info", "btn_cura": "Care needs",
        "annullato": "Ok, comparison cancelled.",
        "niente_da_annullare": "There's nothing to cancel. Ask me anything about dogs and cats!",
        "chiedi_razza": "Which breed do you want to know about? For example: \"tell me about the beagle\".",
        "non_trovata": "I couldn't find the breed \"{razza}\"{dove}. Try spelling it differently (breed names are in English, e.g. \"German Shepherd\").",
        "tra_cani": " among dogs", "tra_gatti": " among cats",
        "piu_risultati": "I found several breeds for \"{razza}\":\n{lista}\nWhich one do you mean? (e.g. \"the second\" or the name)",
        "piu_risultati_confronto": "For \"{razza}\" I found several breeds: {lista}. Please repeat the comparison with the exact name.",
        "scelta_non_valida": "I didn't get which breed you chose. Give me the number (e.g. \"the second\") or the name.",
        "nessuna_scelta": "I don't have a list of breeds to choose from. Ask me about a breed!",
        "limite_ora": "I've reached the hourly API request limit. Please try again in about {minuti} minutes.",
        "limite_mese": "I've reached the monthly API request limit. Please try again next month.",
        "limite_429": "The data service reported too many requests. Please try again in about {minuti} minutes.",
        "errore_api": "I can't reach the data service right now. Please try again later.",
        "dato_nd": "\"{car}\" is not available for the {razza}.",
        "car_non_specie": "\"{car}\" is not available for {specie}.",
        "scala": "{val}/5",
        "scheda_titolo": "🐾 {nome} ({specie})",
        "specie_cane": "dog", "specie_gatto": "cat", "plur_cane": "dogs", "plur_gatto": "cats",
        "immagine": "Image: {url}",
        "confronto_titolo": "Comparison: {a} vs {b}",
        "nota_vocalita": "Note: vocality compares barking and meowing; the scales are similar but not equivalent, barking is usually more disruptive.",
        "nd": "n/a",
        "chiedi_specie_ricerca": "Do you want to search among dogs or cats? For example: \"dogs that bark little\".",
        "chiedi_caratteristica": "Which trait are you looking for? For example: \"dogs that bark little\" or \"cats good with kids\".",
        "car_non_ricercabile": "I can't search {specie} by \"{car}\". Searchable traits: {lista}.",
        "meowing_non_ricercabile": "Unfortunately the data service doesn't allow searching cats by how much they meow. Searchable traits: {lista}.",
        "risultati_ricerca": "Here are {n} {specie} {descr}:\n{lista}",
        "risultati_ricerca_parziali": "Here are the first {n} {specie} {descr} (the data service returns at most 20 results per request, there may be more):\n{lista}",
        "altri_risultati": "…and {n} more.",
        "nessun_risultato": "I couldn't find {specie} with these traits.",
        "livello_basso": "rated low for", "livello_medio": "rated medium for", "livello_alto": "rated high for",
        "taglia_piccola": "of small size", "taglia_grande": "of large size",
        "cura_titolo": "How to take care of a {nome}:",
        "disclaimer": "ℹ️ General guidance based on 1–5 scores: for diet, vaccines and health ask a vet.",
        "razza_doppia": "You already chose {razza}: pick a different breed.",
    },
}


def t(lingua: str, chiave: str, **kwargs) -> str:
    testo = T.get(lingua, T["it"]).get(chiave) or T["it"][chiave]
    return testo.format(**kwargs) if kwargs else testo


def etichetta(lingua: str, campo: str) -> str:
    return ETICHETTE.get(lingua, ETICHETTE["it"]).get(campo, campo)
