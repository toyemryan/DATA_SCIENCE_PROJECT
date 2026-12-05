import pytest

from actions.cura import BASSO, MEDIO, ALTO, fascia, requisiti_cura
from actions.cura import testo_cura as componi_testo
from actions.i18n import T
from actions.normalizza import profilo

CANE = {
    "name": "Cane Prova", "energy": 5, "grooming": 1, "shedding": 3, "coat_length": 1,
    "drooling": 1, "trainability": 2, "playfulness": 4, "barking": 5,
    "min_life_expectancy": 12, "max_life_expectancy": 14,
    "min_weight_male": 45, "max_weight_male": 60, "min_weight_female": 35, "max_weight_female": 50,
}
GATTO = {
    "name": "Gatto Prova", "grooming": 1, "shedding": 5, "playfulness": 2, "general_health": 4,
    "meowing": 5, "min_weight": 7, "max_weight": 12, "min_life_expectancy": 12, "max_life_expectancy": 15,
}


@pytest.mark.parametrize("v,attesa", [(1, BASSO), (2, BASSO), (3, MEDIO), (4, ALTO), (5, ALTO), (None, None)])
def test_fasce_ai_bordi(v, attesa):
    assert fascia(v) == attesa


def test_grooming_gatto_invertito():
    p = profilo(GATTO, "gatto")
    assert p["grooming"] == 5  # API 1 = molta cura -> 5
    voce = requisiti_cura(p, "it", "grooming")[0]
    assert "impegnativa" in voce


def test_meowing_assente_nessuna_voce_ne_errori():
    senza = {k: v for k, v in GATTO.items() if k != "meowing"}
    p = profilo(senza, "gatto")
    assert p["vocalita"] is None
    voci = requisiti_cura(p, "it")
    assert not any("Rumorosità" in v for v in voci)
    assert requisiti_cura(p, "it", "vocalita") == []


def test_meowing_presente_genera_voce():
    voci = requisiti_cura(profilo(GATTO, "gatto"), "it")
    assert any("molto vocale" in v for v in voci)


def test_voci_specie_assenti_non_compaiono():
    voci_gatto = requisiti_cura(profilo(GATTO, "gatto"), "it")
    assert not any(v.startswith(("🎓", "💧", "🐕")) for v in voci_gatto)
    voci_cane = requisiti_cura(profilo(CANE, "cane"), "it")
    assert not any(v.startswith("🩺") for v in voci_cane)
    assert requisiti_cura(profilo(GATTO, "gatto"), "it", "trainability") == []


def test_ordine_per_impegno_e_numero_voci():
    voci = requisiti_cura(profilo(CANE, "cane"), "it")
    assert 5 <= len(voci) <= 8
    # energia 5 (alto) prima del grooming 1 (basso)
    assert voci.index(next(v for v in voci if v.startswith("🏃"))) < voci.index(next(v for v in voci if v.startswith("🪮")))
    # addestrabilità 2 = impegno ALTO
    assert "impegnativo" in next(v for v in voci if v.startswith("🎓"))


def test_disclaimer_sempre_presente():
    for lingua in ("it", "en"):
        for rec, sp in ((CANE, "cane"), (GATTO, "gatto")):
            assert componi_testo(profilo(rec, sp), lingua).endswith(T[lingua]["disclaimer"])
        assert componi_testo(profilo(CANE, "cane"), lingua, "energy").endswith(T[lingua]["disclaimer"])


def test_testi_in_entrambe_le_lingue():
    for rec, sp in ((CANE, "cane"), (GATTO, "gatto")):
        it = requisiti_cura(profilo(rec, sp), "it")
        en = requisiti_cura(profilo(rec, sp), "en")
        assert len(it) == len(en) and it != en


def test_testi_it_en_hanno_le_stesse_chiavi():
    assert set(T["it"]) == set(T["en"])


def test_singola_caratteristica():
    p = profilo(CANE, "cane")
    assert len(requisiti_cura(p, "it", "energy")) == 1
    assert "1–2 ore" in requisiti_cura(p, "it", "energy")[0]
    assert "12–14" in requisiti_cura(p, "it", "life")[0]
