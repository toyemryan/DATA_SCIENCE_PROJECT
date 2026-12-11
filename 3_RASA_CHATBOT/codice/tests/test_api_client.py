"""Test del client API: nessuna chiamata reale (requests mockato, USAGE_FILE temporaneo)."""
import json
from unittest.mock import MagicMock

import pytest

from actions.api_client import (
    ApiClient, ApiError, BudgetExceeded, CallBudget, RateLimiter, RateLimitReached,
)


class Orologio:
    def __init__(self, t=1_765_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


def risposta(status=200, dati=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = dati if dati is not None else [{"name": "Beagle", "barking": 5}]
    r.text = json.dumps(dati)
    return r


@pytest.fixture
def orologio():
    return Orologio()


@pytest.fixture
def limiter(tmp_path, orologio):
    return RateLimiter(path=tmp_path / "usage.json", orologio=orologio)


@pytest.fixture
def sessione():
    s = MagicMock()
    s.get.return_value = risposta()
    return s


@pytest.fixture
def client(limiter, sessione):
    return ApiClient(api_key="chiave-finta", limiter=limiter, session=sessione, mock=False)


def test_terza_chiamata_nello_stesso_turno_bloccata(client, sessione):
    budget = CallBudget()
    client.cerca("cane", {"name": "beagle"}, budget)
    client.cerca("gatto", {"name": "persian"}, budget)
    with pytest.raises(BudgetExceeded):
        client.cerca("cane", {"name": "husky"}, budget)
    assert sessione.get.call_count == 2  # la terza richiesta non parte


def test_cani_e_gatti_condividono_il_contatore(client, limiter):
    client.cerca("cane", {"name": "beagle"}, CallBudget())
    client.cerca("gatto", {"name": "persian"}, CallBudget())
    assert limiter.conteggi() == {"ora": 2, "mese": 2}
    endpoint = [c["endpoint"] for c in json.loads(limiter.path.read_text())["chiamate"]]
    assert endpoint == ["dogs", "cats"]


def test_soglia_oraria(tmp_path, orologio, sessione):
    lim = RateLimiter(path=tmp_path / "u.json", limite_ora=3, orologio=orologio)
    c = ApiClient(api_key="x", limiter=lim, session=sessione, mock=False)
    for _ in range(3):
        c.cerca("cane", {"name": "a"}, CallBudget())
    with pytest.raises(RateLimitReached) as e:
        c.cerca("gatto", {"name": "b"}, CallBudget())
    assert e.value.motivo == "ora"
    assert sessione.get.call_count == 3
    orologio.t += 3601  # passata un'ora: si può richiamare
    c.cerca("gatto", {"name": "b"}, CallBudget())
    assert sessione.get.call_count == 4


def test_soglia_mensile(tmp_path, orologio, sessione):
    lim = RateLimiter(path=tmp_path / "u.json", limite_ora=100, limite_mese=2, orologio=orologio)
    c = ApiClient(api_key="x", limiter=lim, session=sessione, mock=False)
    c.cerca("cane", {"name": "a"}, CallBudget())
    orologio.t += 7200
    c.cerca("cane", {"name": "a"}, CallBudget())
    orologio.t += 7200
    with pytest.raises(RateLimitReached) as e:
        c.cerca("cane", {"name": "a"}, CallBudget())
    assert e.value.motivo == "mese"
    assert sessione.get.call_count == 2


def test_429_blocca_per_un_ora(client, sessione, orologio):
    sessione.get.return_value = risposta(status=429, dati={"error": "too many"})
    with pytest.raises(RateLimitReached):
        client.cerca("cane", {"name": "a"}, CallBudget())
    sessione.get.return_value = risposta()
    orologio.t += 1800
    with pytest.raises(RateLimitReached) as e:
        client.cerca("cane", {"name": "a"}, CallBudget())
    assert e.value.motivo == "429"
    assert sessione.get.call_count == 1  # durante il blocco nessuna richiesta
    orologio.t += 1801
    client.cerca("cane", {"name": "a"}, CallBudget())
    assert sessione.get.call_count == 2


def test_su_disco_solo_timestamp(client, limiter):
    client.cerca("cane", {"name": "beagle"}, CallBudget())
    dati = json.loads(limiter.path.read_text())
    assert set(dati) == {"chiamate", "bloccato_fino_a"}
    assert all(set(c) == {"t", "endpoint"} for c in dati["chiamate"])
    assert "Beagle" not in limiter.path.read_text()  # nessun dato API salvato


def test_errore_http(client, sessione):
    sessione.get.return_value = risposta(status=400, dati={"error": "Invalid parameters."})
    with pytest.raises(ApiError):
        client.cerca("gatto", {"meowing": 5}, CallBudget())


def test_mock_non_tocca_il_contatore(limiter):
    c = ApiClient(api_key="x", limiter=limiter, mock=True)
    budget = CallBudget()
    ris = c.cerca("cane", {"name": "retriever"}, budget)
    assert len(ris) == 4
    assert limiter.conteggi() == {"ora": 0, "mese": 0}
    c.cerca("cane", {"barking": 1}, budget)
    with pytest.raises(BudgetExceeded):  # anche in mock il budget vale
        c.cerca("cane", {"barking": 2}, budget)
