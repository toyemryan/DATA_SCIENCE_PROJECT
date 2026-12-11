"""Filtro degli utenti ammessi nel connettore Telegram (nessuna chiamata di rete)."""

import asyncio

import pytest

from canali.telegram_privato import RISPOSTA_RIFIUTO, TelegramPrivato, leggi_ammessi


class CanaleFinto:
    def __init__(self):
        self.inviati = []

    async def send_text_message(self, destinatario, testo):
        self.inviati.append((destinatario, testo))


class Messaggio:
    def __init__(self, sender_id, text="ciao"):
        self.sender_id = sender_id
        self.text = text
        self.output_channel = CanaleFinto()


def esegui(canale, msg):
    ricevuti = []

    async def on_new_message(m):
        ricevuti.append(m)

    asyncio.run(canale.filtra(on_new_message)(msg))
    return ricevuti


def connettore(ammessi):
    return TelegramPrivato("token-finto", "bot_finto", "https://esempio/webhook", ammessi=ammessi)


def test_utente_ammesso_passa():
    msg = Messaggio(123456789)  # Telegram passa chat.id come intero
    assert esegui(connettore({"123456789"}), msg) == [msg]
    assert msg.output_channel.inviati == []


def test_utente_non_ammesso_respinto():
    msg = Messaggio(555)
    assert esegui(connettore({"123456789"}), msg) == []
    assert msg.output_channel.inviati == [(555, RISPOSTA_RIFIUTO)]


def test_lista_vuota_respinge_tutti():
    msg = Messaggio(123456789)
    assert esegui(connettore(set()), msg) == []


@pytest.mark.parametrize(
    "valore, atteso",
    [("", set()), (None, set()), ("123", {"123"}), (" 1, 2 ,, -1003 ", {"1", "2", "-1003"})],
)
def test_leggi_ammessi(valore, atteso):
    assert leggi_ammessi(valore) == atteso


def test_from_credentials_legge_le_variabili(monkeypatch, tmp_path):
    env = tmp_path / "vuoto.env"
    env.write_text("")
    monkeypatch.setattr("canali.telegram_privato.FILE_ENV", env)
    monkeypatch.setenv("TELEGRAM_TOKEN", "token-finto")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_URL", "https://esempio/webhooks/telegram/webhook")
    monkeypatch.setenv("TELEGRAM_UTENTI_AMMESSI", "11,22")
    canale = TelegramPrivato.from_credentials(None)
    assert canale.access_token == "token-finto"
    assert canale.ammessi == {"11", "22"}


def test_from_credentials_senza_webhook_errore(monkeypatch, tmp_path):
    env = tmp_path / "vuoto.env"
    env.write_text("")
    monkeypatch.setattr("canali.telegram_privato.FILE_ENV", env)
    monkeypatch.setenv("TELEGRAM_TOKEN", "token-finto")
    monkeypatch.delenv("TELEGRAM_WEBHOOK_URL", raising=False)
    with pytest.raises(ValueError, match="TELEGRAM_WEBHOOK_URL"):
        TelegramPrivato.from_credentials(None)


# --- secret token ------------------------------------------------------------

class RichiestaFinta:
    def __init__(self, path, method="POST", headers=None):
        self.path = path
        self.method = method
        self.headers = headers or {}


@pytest.mark.parametrize(
    "richiesta, stato",
    [
        (RichiestaFinta("/webhooks/telegram/webhook"), 403),
        (RichiestaFinta("/webhooks/telegram/webhook", headers={"X-Telegram-Bot-Api-Secret-Token": "sbagliato"}), 403),
        (RichiestaFinta("/webhooks/telegram/webhook", headers={"X-Telegram-Bot-Api-Secret-Token": "segreto-giusto"}), None),
        (RichiestaFinta("/webhooks/telegram/set_webhook", method="GET"), 404),
        (RichiestaFinta("/webhooks/telegram/", method="GET"), None),
    ],
)
def test_controlla_richiesta(richiesta, stato):
    canale = TelegramPrivato("t", "bot_finto", "https://esempio/webhook", segreto="segreto-giusto")
    esito = canale.controlla_richiesta(richiesta)
    assert (esito.status if esito else None) == stato


def test_segreto_casuale_diverso_a_ogni_avvio():
    a = TelegramPrivato("t", "b", "https://esempio/webhook").segreto
    b = TelegramPrivato("t", "b", "https://esempio/webhook").segreto
    assert a != b and len(a) >= 32


def test_webhook_registrato_con_segreto(monkeypatch):
    chiamate = []

    class BotFinto:
        def __init__(self, token):
            pass

        async def request(self, metodo, dati):
            chiamate.append((metodo, dati))
            return True

        async def get_me(self):
            class Me:
                username = "bot_finto"
            return Me()

        async def close(self):
            chiamate.append(("close", None))

    monkeypatch.setattr("canali.telegram_privato.TelegramOutput", BotFinto)
    canale = TelegramPrivato("t", None, "https://esempio/webhook", segreto="s3")
    canale.get_output_channel()
    assert chiamate[0] == ("setWebhook", {"url": "https://esempio/webhook", "secret_token": "s3"})
    assert chiamate[-1][0] == "close"
    assert canale.verify == "bot_finto"


# --- integrazione: server Sanic reale con il blueprint del connettore ---------

def test_webhook_http_end_to_end(monkeypatch):
    import aiohttp
    from sanic import Sanic

    inviati, ricevuti = [], []

    class UscitaFinta:
        async def get_me(self):
            class Me:
                username = "bot_finto"
            return Me()

        async def send_text_message(self, destinatario, testo, **kwargs):
            inviati.append((destinatario, testo))

    canale = TelegramPrivato("t", "bot_finto", "https://esempio/webhook",
                             ammessi={"111"}, segreto="segreto-giusto")
    monkeypatch.setattr(canale, "get_output_channel", lambda: UscitaFinta())

    async def on_new_message(msg):
        ricevuti.append((msg.sender_id, msg.text))

    def update(chat_id, testo):
        return {"update_id": 1, "message": {"message_id": 1, "date": 0,
                "chat": {"id": chat_id, "type": "private"}, "text": testo}}

    async def scenario():
        app = Sanic("test_telegram_privato")
        app.blueprint(canale.blueprint(on_new_message), url_prefix="/webhooks/telegram")
        import socket
        with socket.socket() as sock:  # Sanic tratta port=0 come "porta predefinita"
            sock.bind(("127.0.0.1", 0))
            porta = sock.getsockname()[1]
        server = await app.create_server(host="127.0.0.1", port=porta, return_asyncio_server=True)
        await server.startup()
        base = f"http://127.0.0.1:{porta}/webhooks/telegram"
        giusto = {"X-Telegram-Bot-Api-Secret-Token": "segreto-giusto"}
        stati = {}
        try:
            async with aiohttp.ClientSession() as s:
                for nome, url, kw in [
                    ("senza_segreto", "/webhook", {"json": update(111, "ciao")}),
                    ("segreto_errato", "/webhook", {"json": update(111, "ciao"),
                     "headers": {"X-Telegram-Bot-Api-Secret-Token": "no"}}),
                    ("ammesso", "/webhook", {"json": update(111, "ciao"), "headers": giusto}),
                    ("non_ammesso", "/webhook", {"json": update(222, "ciao"), "headers": giusto}),
                ]:
                    async with s.post(base + url, **kw) as r:
                        stati[nome] = r.status
                async with s.get(base + "/set_webhook") as r:
                    stati["set_webhook"] = r.status
                async with s.get(base + "/") as r:
                    stati["salute"] = r.status
        finally:
            server.close()
            await server.wait_closed()
        return stati

    stati = asyncio.run(scenario())
    assert stati == {"senza_segreto": 403, "segreto_errato": 403, "ammesso": 200,
                     "non_ammesso": 200, "set_webhook": 404, "salute": 200}
    # UserMessage converte il sender_id in stringa
    assert ricevuti == [("111", "ciao")]                # solo il messaggio ammesso arriva a Rasa
    assert inviati == [("222", RISPOSTA_RIFIUTO)]       # il non ammesso riceve il rifiuto


def test_from_credentials_url_senza_webhook_finale(monkeypatch, tmp_path):
    env = tmp_path / "vuoto.env"
    env.write_text("")
    monkeypatch.setattr("canali.telegram_privato.FILE_ENV", env)
    monkeypatch.setenv("TELEGRAM_TOKEN", "token-finto")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_URL", "https://esempio.ts.net/webhooks/telegram")
    with pytest.raises(ValueError, match="deve finire con"):
        TelegramPrivato.from_credentials(None)


def test_start_tradotto_in_saluto():
    # "/start" verrebbe classificato come annulla: diventa l'intent di saluto
    msg = Messaggio(111, "/start")
    ricevuti = esegui(connettore({"111"}), msg)
    assert [m.text for m in ricevuti] == ["/saluto"]


def test_altri_testi_non_modificati():
    msg = Messaggio(111, "/start di nuovo")
    assert [m.text for m in esegui(connettore({"111"}), msg)] == ["/start di nuovo"]


def test_start_di_utente_non_ammesso_respinto():
    msg = Messaggio(222, "/start")
    assert esegui(connettore({"111"}), msg) == []
    assert msg.output_channel.inviati == [(222, RISPOSTA_RIFIUTO)]
