"""Client minimale per le API di Europeana (Search, Entity, miniature) e per Wikipedia."""
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

import config

SEARCH_URL = "https://api.europeana.eu/record/v2/search.json"
ENTITY_SEARCH_URL = "https://api.europeana.eu/entity/search"
WIKIDATA_URL = "https://www.wikidata.org/w/api.php"
WIKIPEDIA_URL = "https://it.wikipedia.org/w/api.php"


class Europeana:
    def __init__(self, key: str | None = None, rps: float = config.REQUESTS_PER_SECOND):
        self.key = key or config.europeana_key()
        self.min_interval = 1.0 / rps
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers["User-Agent"] = config.USER_AGENT

    # --- HTTP con limitazione di frequenza e nuovi tentativi -------------------------
    def _get(self, url: str, params: dict, retries: int = 5) -> dict:
        for attempt in range(retries):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.session.get(url, params={**params, "wskey": self.key}, timeout=60)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt * (5 if r.status_code == 429 else 1))
                continue
            raise RuntimeError(f"Errore Europeana {r.status_code}: {r.text[:300]}")
        raise RuntimeError(f"Troppi tentativi falliti per {url}")

    def _scrub(self, obj):
        """Rimuove la chiave API che Europeana inserisce in alcuni campi (guid, link)."""
        return json.loads(json.dumps(obj).replace(self.key, "REDACTED"))

    # --- Search API ---------------------------------------------------------------
    @staticmethod
    def artist_query(varianti: list[str]) -> str:
        return "who:(" + " OR ".join(f'"{v}"' for v in varianti) + ")"

    def search_params(self, query: str) -> dict:
        return {"query": query, "reusability": "open restricted", "media": "true",
                "qf": "TYPE:IMAGE", "profile": "rich", "rows": 100}

    def count(self, query: str) -> int:
        params = {**self.search_params(query), "rows": 0, "profile": "minimal"}
        return self._get(SEARCH_URL, params)["totalResults"]

    def search(self, query: str, cap: int):
        """Restituisce fino a `cap` record seguendo la paginazione con cursor."""
        params = {**self.search_params(query), "cursor": "*"}
        n = 0
        while n < cap:
            params["rows"] = min(100, cap - n)
            data = self._get(SEARCH_URL, params)
            items = data.get("items", [])
            for it in items:
                it.pop("link", None)
                yield self._scrub(it)
            n += len(items)
            cursor = data.get("nextCursor")
            if not items or not cursor:
                break
            params["cursor"] = cursor

    # --- Entity API -----------------------------------------------------------------
    def find_agent(self, nome: str, nascita: int) -> dict | None:
        """Cerca l'entità Agent con anno di nascita compatibile (± 5 anni)."""
        data = self._get(ENTITY_SEARCH_URL, {"query": nome, "type": "agent", "pageSize": 20})
        for item in data.get("items", []):
            for d in item.get("dateOfBirth", []):
                m = re.match(r"-?(\d{3,4})", d)
                if m and abs(int(m.group(1)) - nascita) <= 5:
                    return self._scrub(item)
        return None


# --- Wikipedia (biografie in italiano, tramite il collegamento Wikidata dell'entità) --
_wiki_session = requests.Session()
_wiki_session.headers["User-Agent"] = config.USER_AGENT


def _wiki_get(url: str, params: dict, retries: int = 6) -> dict:
    """GET verso Wikidata/Wikipedia: 1 richiesta al secondo, attesa su 429 rispettando Retry-After."""
    for attempt in range(retries):
        time.sleep(1.0)
        r = _wiki_session.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 503):
            wait = int(r.headers.get("Retry-After", 0) or 0) or 10 * 2 ** attempt
            time.sleep(min(wait, 300))
            continue
        r.raise_for_status()
    raise RuntimeError(f"Wikipedia/Wikidata: troppi tentativi falliti ({url})")


def wikipedia_bio(wikidata_uri: str, max_chars: int = config.WIKIPEDIA_MAX_CHARS) -> dict | None:
    qid = wikidata_uri.rstrip("/").split("/")[-1]
    data = _wiki_get(WIKIDATA_URL, {"action": "wbgetentities", "ids": qid, "props": "sitelinks",
                                    "sitefilter": "itwiki", "format": "json"})
    links = data.get("entities", {}).get(qid, {}).get("sitelinks", {})
    if "itwiki" not in links:
        return None
    title = links["itwiki"]["title"]
    data = _wiki_get(WIKIPEDIA_URL, {"action": "query", "prop": "extracts", "explaintext": 1,
                                     "titles": title, "format": "json", "redirects": 1})
    pages = data["query"]["pages"]
    text = next(iter(pages.values())).get("extract", "")
    # taglia le sezioni finali senza contenuto narrativo
    text = re.split(r"\n== (Opere|Note|Bibliografia|Voci correlate|Altri progetti|Collegamenti esterni) ==",
                    text)[0]
    return {"titolo": title, "url": f"https://it.wikipedia.org/wiki/{title.replace(' ', '_')}",
            "testo": text[:max_chars].strip()}


# --- Miniature ----------------------------------------------------------------------
def safe_id(record_id: str) -> str:
    """'/90402/SK_A_3385' -> nome di file sicuro e univoco."""
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", record_id.strip("/"))[:80]
    return f"{clean}_{hashlib.md5(record_id.encode()).hexdigest()[:8]}"


def image_path(record_id: str) -> Path:
    return config.IMAGES_DIR / f"{safe_id(record_id)}.jpg"


def _download_one(session: requests.Session, record_id: str, url: str) -> bool:
    dest = image_path(record_id)
    if dest.exists():
        return True
    for attempt in range(3):
        try:
            r = session.get(url, timeout=60)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image/"):
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return True
            if r.status_code == 404:
                return False
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    return False


def download_thumbnails(pairs: list[tuple[str, str]], workers: int = config.DOWNLOAD_WORKERS) -> int:
    """pairs: (record_id, url di edmPreview). Salta i file già presenti; restituisce quanti sono su disco."""
    config.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = config.USER_AGENT
    ok = 0
    with ThreadPoolExecutor(workers) as ex:
        futures = [ex.submit(_download_one, session, rid, url) for rid, url in pairs]
        for f in tqdm(as_completed(futures), total=len(futures), desc="miniature"):
            ok += f.result()
    return ok
