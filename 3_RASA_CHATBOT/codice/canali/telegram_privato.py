"""Connettore Telegram che accetta messaggi solo da Telegram e solo da chat autorizzate.

Il token del bot, gli ID ammessi e l'URL del webhook si leggono dalle variabili
d'ambiente o, se mancano, da `3_RASA_CHATBOT/api-key.env` (escluso da git):

    TELEGRAM_TOKEN=...
    TELEGRAM_UTENTI_AMMESSI=123456789,987654321
    TELEGRAM_WEBHOOK_URL=https://<host-pubblico>/webhooks/telegram/webhook

Due controlli:
1. secret token: all'avvio il connettore registra il webhook con un segreto
   casuale (rigenerato a ogni avvio). Telegram lo rimanda nell'header
   X-Telegram-Bot-Api-Secret-Token di ogni richiesta; quelle senza segreto
   corretto vengono respinte con 403 prima di essere lette.
2. lista degli ammessi: i messaggi di chat non presenti in
   TELEGRAM_UTENTI_AMMESSI non arrivano a Rasa. Con la lista vuota il bot
   rifiuta tutti e scrive nel log l'ID di chi scrive.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import os
import secrets
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Set, Text

from rasa.core.channels.channel import UserMessage
from rasa.core.channels.telegram import TelegramInput, TelegramOutput
from rasa.shared.exceptions import RasaException
from sanic import response
from sanic.request import Request
from sanic.response import HTTPResponse

logger = logging.getLogger(__name__)

FILE_ENV = Path(__file__).resolve().parents[2] / "api-key.env"
RISPOSTA_RIFIUTO = "Bot privato. / Private bot."
# Telegram invia /start quando un utente apre la chat con il bot (e il connettore
# di Rasa lo invia anche dopo /restart). "start" non è un intent del dominio,
# quindi Rasa lo farebbe classificare al modello, che lo legge come "annulla"
# ("Non c'è niente da annullare"): lo traduciamo nell'intent di saluto.
COMANDI = {"/start": "/saluto"}
HEADER_SEGRETO = "X-Telegram-Bot-Api-Secret-Token"


def _variabile(nome: str) -> Optional[str]:
    if os.environ.get(nome):
        return os.environ[nome]
    try:
        from dotenv import dotenv_values
    except ImportError:  # pragma: no cover
        return None
    return dotenv_values(FILE_ENV).get(nome) or None


def leggi_ammessi(valore: Optional[str]) -> Set[str]:
    """'123, 456,' -> {'123', '456'}; stringa vuota o None -> insieme vuoto."""
    return {parte.strip() for parte in (valore or "").split(",") if parte.strip()}


class TelegramPrivato(TelegramInput):
    @classmethod
    def name(cls) -> Text:
        # stesso prefisso URL del connettore standard: /webhooks/telegram/webhook
        return "telegram"

    @classmethod
    def from_credentials(cls, credentials: Optional[Dict[Text, Any]]) -> "TelegramPrivato":
        credentials = credentials or {}
        token = credentials.get("access_token") or _variabile("TELEGRAM_TOKEN")
        webhook = credentials.get("webhook_url") or _variabile("TELEGRAM_WEBHOOK_URL")
        if not token:
            raise ValueError("TELEGRAM_TOKEN mancante (api-key.env o variabile d'ambiente).")
        if not webhook:
            raise ValueError(
                "TELEGRAM_WEBHOOK_URL mancante: serve l'URL HTTPS pubblico, "
                "es. https://<host>/webhooks/telegram/webhook"
            )
        if not webhook.rstrip("/").endswith("/webhook"):
            # altrimenti Telegram invia gli update alla rotta di controllo (solo GET):
            # riceve 405 e nel log di Rasa non compare nulla
            raise ValueError(
                f"TELEGRAM_WEBHOOK_URL deve finire con /webhooks/telegram/webhook (ora: {webhook})"
            )
        ammessi = leggi_ammessi(_variabile("TELEGRAM_UTENTI_AMMESSI"))
        if not ammessi:
            logger.warning("TELEGRAM_UTENTI_AMMESSI è vuota: il bot rifiuterà tutti i messaggi.")
        return cls(token, credentials.get("verify"), webhook, ammessi=ammessi)

    def __init__(
        self,
        *args: Any,
        ammessi: Optional[Set[str]] = None,
        segreto: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.ammessi: Set[str] = ammessi or set()
        # caratteri ammessi da Telegram: A-Z a-z 0-9 _ -  (token_urlsafe li rispetta)
        self.segreto: str = segreto or secrets.token_urlsafe(32)

    # --- controllo 1: la richiesta viene davvero da Telegram? -----------------
    def controlla_richiesta(self, request: Request) -> Optional[HTTPResponse]:
        """None se la richiesta può proseguire, altrimenti la risposta di rifiuto."""
        percorso = request.path.rstrip("/")
        if percorso.endswith("/set_webhook"):
            # la rotta standard reimposterebbe il webhook senza segreto:
            # chiunque la raggiungesse potrebbe disattivare il bot
            return response.text("not found", status=404)
        if percorso.endswith("/webhook") and request.method == "POST":
            ricevuto = request.headers.get(HEADER_SEGRETO, "")
            if not hmac.compare_digest(ricevuto.encode(), self.segreto.encode()):
                logger.warning("Richiesta al webhook senza secret token valido, respinta.")
                return response.text("forbidden", status=403)
        return None

    # --- controllo 2: la chat è tra quelle ammesse? ---------------------------
    def filtra(
        self, on_new_message: Callable[[UserMessage], Awaitable[Any]]
    ) -> Callable[[UserMessage], Awaitable[Any]]:
        """Avvolge on_new_message: i messaggi di chat non ammesse non arrivano a Rasa."""

        async def filtrato(msg: UserMessage) -> Any:
            if str(msg.sender_id) in self.ammessi:
                testo = (msg.text or "").strip()
                if testo in COMANDI:
                    msg.text = COMANDI[testo]
                return await on_new_message(msg)
            logger.warning("Messaggio rifiutato dalla chat %s", msg.sender_id)
            await msg.output_channel.send_text_message(msg.sender_id, RISPOSTA_RIFIUTO)
            return None

        return filtrato

    def blueprint(self, on_new_message: Callable[[UserMessage], Awaitable[Any]]):
        bp = super().blueprint(self.filtra(on_new_message))

        @bp.middleware("request")
        async def verifica_segreto(request: Request) -> Optional[HTTPResponse]:
            return self.controlla_richiesta(request)

        return bp

    # --- avvio: registra il webhook con il segreto ----------------------------
    async def _configura_webhook(self) -> None:
        # aiogram 2.15 non conosce secret_token: si chiama setWebhook direttamente
        bot = TelegramOutput(self.access_token)
        try:
            await bot.request(
                "setWebhook",
                {"url": self.webhook_url, "secret_token": self.segreto},
            )
            if not self.verify:
                # il connettore standard confronta lo username del bot con `verify`:
                # se non è in credentials.yml lo si chiede a Telegram
                self.verify = (await bot.get_me()).username
        finally:
            await bot.close()

    def get_output_channel(self) -> TelegramOutput:
        try:
            asyncio.run(self._configura_webhook())
        except Exception as errore:
            raise RasaException(f"Impossibile impostare il webhook Telegram: {errore}") from errore
        return TelegramOutput(self.access_token)
