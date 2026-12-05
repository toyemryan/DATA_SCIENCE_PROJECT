"""Client per le API Ninjas /v1/dogs e /v1/cats.

Regole:
- NESSUN caching: le risposte servono solo per la risposta corrente e poi
  vengono scartate (il piano free delle API non permette il caching).
- Al massimo 2 chiamate per domanda, garantite da `CallBudget`.
- Limite condiviso tra le due API (stessa chiave): 100/ora e 3000/mese.
  `RateLimiter` usa soglie di sicurezza (95 e 2950) e salva su disco SOLO
  i timestamp delle chiamate, mai i dati restituiti.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.api-ninjas.com/v1/{endpoint}"
ENDPOINT = {"cane": "dogs", "gatto": "cats"}

CODICE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_USAGE_FILE = CODICE_DIR / "usage" / "api_usage.json"
DEFAULT_ENV_FILE = CODICE_DIR.parent / "api-key.env"
FIXTURES_FILE = CODICE_DIR / "tests" / "fixtures" / "razze_finte.json"

LIMITE_ORA = 95  # limite reale 100/ora, condiviso cani + gatti
LIMITE_MESE = 2950  # limite reale 3000/mese, condiviso cani + gatti
MAX_CHIAMATE_PER_DOMANDA = 2


class BudgetExceeded(Exception):
    """Una domanda ha tentato più chiamate di quelle consentite."""


class RateLimitReached(Exception):
    """Limite orario/mensile raggiunto (o HTTP 429 ricevuto)."""

    def __init__(self, motivo: str, riprova_alle: Optional[float] = None):
        super().__init__(motivo)
        self.motivo = motivo  # "ora" | "mese" | "429"
        self.riprova_alle = riprova_alle


class ApiError(Exception):
    """Errore HTTP o di rete diverso dal rate limit."""


class CallBudget:
    """Budget di chiamate per una singola domanda dell'utente."""

    def __init__(self, max_calls: int = MAX_CHIAMATE_PER_DOMANDA):
        self.max_calls = max_calls
        self.used = 0

    @property
    def rimanenti(self) -> int:
        return self.max_calls - self.used

    def consume(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(
                f"superato il budget di {self.max_calls} chiamate per domanda"
            )
        self.used += 1


class RateLimiter:
    """Contatore persistente e condiviso tra /dogs e /cats.

    Il file contiene solo: lista di {"t": timestamp, "endpoint": "dogs"|"cats"}
    e un eventuale "bloccato_fino_a" (dopo un HTTP 429).
    """

    def __init__(
        self,
        path: Optional[Path] = None,
        limite_ora: int = LIMITE_ORA,
        limite_mese: int = LIMITE_MESE,
        orologio: Callable[[], float] = time.time,
    ):
        self.path = Path(path or os.environ.get("USAGE_FILE") or DEFAULT_USAGE_FILE)
        self.limite_ora = limite_ora
        self.limite_mese = limite_mese
        self.orologio = orologio

    # --- persistenza -----------------------------------------------------
    def _carica(self) -> Dict[str, Any]:
        try:
            with open(self.path, encoding="utf-8") as f:
                dati = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            dati = {}
        dati.setdefault("chiamate", [])
        dati.setdefault("bloccato_fino_a", None)
        return dati

    def _salva(self, dati: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dati, f, indent=1)
        os.replace(tmp, self.path)

    @staticmethod
    def _stesso_mese(t1: float, t2: float) -> bool:
        a, b = datetime.fromtimestamp(t1), datetime.fromtimestamp(t2)
        return (a.year, a.month) == (b.year, b.month)

    def _pulisci(self, dati: Dict[str, Any], adesso: float) -> None:
        # Teniamo solo le chiamate del mese corrente (servono per il conteggio).
        dati["chiamate"] = [
            c for c in dati["chiamate"] if self._stesso_mese(c["t"], adesso)
        ]
        if dati["bloccato_fino_a"] and dati["bloccato_fino_a"] <= adesso:
            dati["bloccato_fino_a"] = None

    # --- API pubblica ----------------------------------------------------
    def conteggi(self) -> Dict[str, int]:
        adesso = self.orologio()
        dati = self._carica()
        self._pulisci(dati, adesso)
        ora = sum(1 for c in dati["chiamate"] if adesso - c["t"] < 3600)
        return {"ora": ora, "mese": len(dati["chiamate"])}

    def verifica(self) -> None:
        """Solleva RateLimitReached se non si può chiamare adesso."""
        adesso = self.orologio()
        dati = self._carica()
        self._pulisci(dati, adesso)
        if dati["bloccato_fino_a"]:
            raise RateLimitReached("429", dati["bloccato_fino_a"])
        chiamate_ora = [c["t"] for c in dati["chiamate"] if adesso - c["t"] < 3600]
        if len(chiamate_ora) >= self.limite_ora:
            raise RateLimitReached("ora", min(chiamate_ora) + 3600)
        if len(dati["chiamate"]) >= self.limite_mese:
            raise RateLimitReached("mese")

    def registra(self, endpoint: str) -> None:
        adesso = self.orologio()
        dati = self._carica()
        self._pulisci(dati, adesso)
        dati["chiamate"].append({"t": adesso, "endpoint": endpoint})
        self._salva(dati)

    def blocca_per_un_ora(self) -> None:
        adesso = self.orologio()
        dati = self._carica()
        self._pulisci(dati, adesso)
        dati["bloccato_fino_a"] = adesso + 3600
        self._salva(dati)


def carica_api_key() -> Optional[str]:
    if os.environ.get("API_KEY"):
        return os.environ["API_KEY"]
    try:
        from dotenv import dotenv_values

        return dotenv_values(DEFAULT_ENV_FILE).get("API_KEY")
    except ImportError:  # pragma: no cover
        return None


def _filtra_finti(record: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Emula i filtri delle API sui record finti (solo per API_MOCK=1)."""

    def ok(r: Dict[str, Any]) -> bool:
        for k, v in params.items():
            if k == "name":
                if str(v).lower() not in r["name"].lower():
                    return False
            elif k.startswith("min_") or k.startswith("max_"):
                campo = k[4:]
                valori = [r[c] for c in r if c.startswith(("min_", "max_")) and campo in c]
                if not valori:
                    return False
                if k.startswith("min_") and max(valori) < float(v):
                    return False
                if k.startswith("max_") and min(valori) > float(v):
                    return False
            elif r.get(k) != v:
                return False
        return True

    return [r for r in record if ok(r)][:20]


class ApiClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        limiter: Optional[RateLimiter] = None,
        session: Optional[requests.Session] = None,
        mock: Optional[bool] = None,
        timeout: float = 10.0,
    ):
        self.mock = os.environ.get("API_MOCK") == "1" if mock is None else mock
        self.api_key = api_key if api_key is not None else carica_api_key()
        self.limiter = limiter or RateLimiter()
        self.session = session or requests.Session()
        self.timeout = timeout

    def cerca(self, specie: str, params: Dict[str, Any], budget: CallBudget) -> List[Dict[str, Any]]:
        """Una chiamata a /v1/dogs o /v1/cats. Consuma 1 unità di budget."""
        endpoint = ENDPOINT[specie]
        budget.consume()  # prima di tutto: mai più di 2 chiamate per domanda

        if self.mock:
            with open(FIXTURES_FILE, encoding="utf-8") as f:
                finti = json.load(f)[endpoint]
            logger.info("API MOCK %s %s (budget %d/%d)", endpoint, params, budget.used, budget.max_calls)
            return _filtra_finti(finti, params)

        self.limiter.verifica()
        if not self.api_key:
            raise ApiError("API_KEY mancante (file api-key.env)")
        # Registriamo PRIMA della richiesta: anche una richiesta fallita
        # potrebbe essere conteggiata dal provider (stima prudente).
        self.limiter.registra(endpoint)
        logger.info(
            "API CALL %s %s (budget %d/%d, uso %s)",
            endpoint, params, budget.used, budget.max_calls, self.limiter.conteggi(),
        )
        try:
            r = self.session.get(
                BASE_URL.format(endpoint=endpoint),
                params=params,
                headers={"X-Api-Key": self.api_key},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            raise ApiError(f"errore di rete: {e}") from e
        if r.status_code == 429:
            self.limiter.blocca_per_un_ora()
            raise RateLimitReached("429", time.time() + 3600)
        if r.status_code != 200:
            raise ApiError(f"HTTP {r.status_code}: {r.text[:200]}")
        dati = r.json()
        if not isinstance(dati, list):
            raise ApiError(f"risposta inattesa: {str(dati)[:200]}")
        return dati
