"""Semantic Scholar and arXiv HTTP clients with retry and rate limiting.

Tests inject ``httpx.MockTransport`` plus fake ``sleep``/``clock``, so nothing here
requires network access or real waiting in the test suite.
"""

import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx

log = logging.getLogger(__name__)

S2_BASE = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "corpusId,title,abstract,externalIds"
ARXIV_URL = "https://export.arxiv.org/api/query"
_ATOM = {"a": "http://www.w3.org/2005/Atom"}
_ARXIV_PREFIX = re.compile(r"^https?://arxiv\.org/abs/")
_ARXIV_VERSION = re.compile(r"v\d+$")


def _canonical_hit(record: dict, source: str) -> dict | None:
    corpus_id = record.get("corpusId")
    if corpus_id is None:
        return None
    corpus_id = str(corpus_id)
    external_ids = record.get("externalIds") or {}
    arxiv_id = external_ids.get("ArXiv")
    if arxiv_id:
        arxiv_id = _ARXIV_VERSION.sub("", str(arxiv_id))
    return {
        "work_id": f"s2:{corpus_id}",
        "corpus_id": corpus_id,
        "title": record.get("title") or "",
        "abstract": record.get("abstract"),
        "doi": external_ids.get("DOI"),
        "arxiv_id": arxiv_id,
        "is_paper": True,
        "via": [source],
        "score": None,
    }


def _iso_date(record: dict) -> str | None:
    """S2's publicationDate, or the year as 1 January; None when neither is known."""
    published = record.get("publicationDate")
    if published:
        return str(published)[:10]
    year = record.get("year")
    return f"{year}-01-01" if year else None


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        # HTTP-date form.
        from email.utils import parsedate_to_datetime

        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None


class _BaseClient:
    def __init__(
        self,
        client: httpx.Client | None = None,
        min_interval: float = 1.0,
        max_retries: int = 3,
        sleep=time.sleep,
        clock=time.monotonic,
        timeout: float = 30.0,
        cache_dir: str | Path | None = None,
    ):
        self.client = client or httpx.Client(timeout=timeout)
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.sleep = sleep
        self.clock = clock
        # Response cache: successful responses only, keyed by the request. The
        # non-KG arm fills it and the KG arm replays it (roadmap 5.4.4).
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self.cache_hits = 0
        self.cache_misses = 0
        self.failed_requests = 0
        # shortcut: spacing is per instance and not thread-safe; share one client per process, add a lock if queries run in parallel
        self._last_send: float | None = None

    @property
    def cache_stats(self) -> dict:
        return {"hits": self.cache_hits, "misses": self.cache_misses,
                "failed": self.failed_requests}

    def _cache_path(self, method: str, url: str, params, body) -> Path | None:
        if self._cache_dir is None:
            return None
        key = repr((method, url, sorted((params or {}).items()), json.dumps(body, sort_keys=True, default=str)))
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self._cache_dir / digest[:2] / f"{digest}.json"

    def _read_cache(self, path: Path) -> httpx.Response | None:
        try:
            data = json.loads(path.read_text())
            return httpx.Response(status_code=data["status"], content=data["content"].encode("utf-8"))
        except (OSError, ValueError, KeyError):
            return None

    def _write_cache(self, path: Path, response: httpx.Response) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"status": response.status_code, "content": response.text}))
        tmp.replace(path)

    def _request(self, method: str, url: str, *, params=None, json=None) -> httpx.Response | None:
        cache_path = self._cache_path(method, url, params, json)
        if cache_path is not None:
            cached = self._read_cache(cache_path)
            if cached is not None:
                self.cache_hits += 1
                return cached
            self.cache_misses += 1
        for attempt in range(self.max_retries + 1):
            if self._last_send is not None and attempt == 0:
                wait = self.min_interval - (self.clock() - self._last_send)
                if wait > 0:
                    self.sleep(wait)
            self._last_send = self.clock()
            try:
                response = self.client.request(method, url, params=params, json=json)
            except httpx.TransportError as exc:
                response = None
                if attempt < self.max_retries:
                    self.sleep(max(2.0**attempt, self.min_interval))
                else:
                    log.warning("%s %s failed after retries: %s", method, url, exc)
                continue
            if response.status_code in (401, 403):
                # A bad key would otherwise turn every call into a silent empty result.
                raise RuntimeError(f"{method} {url} returned {response.status_code}: check the API key")
            if response.status_code < 500 and response.status_code != 429:
                if cache_path is not None and response.status_code == 200:
                    self._write_cache(cache_path, response)
                return response
            if attempt < self.max_retries:
                delay = _retry_after(response)
                # A retry is a request too, so it never goes out sooner than min_interval.
                self.sleep(max(delay if delay is not None else 2.0**attempt, self.min_interval))
            else:
                log.warning("%s %s returned %s after retries", method, url, response.status_code)
        self.failed_requests += 1
        return None


class S2Client(_BaseClient):
    def __init__(self, api_key: str | None = None, client: httpx.Client | None = None, **kwargs):
        # S2 allows 1 request/s across all endpoints, counted on arrival; 10% margin absorbs network jitter.
        kwargs.setdefault("min_interval", 1.1)
        super().__init__(client=client, **kwargs)
        if api_key:
            self.client.headers["x-api-key"] = api_key

    def search(self, keywords: str, limit: int = 20) -> list[dict]:
        response = self._request(
            "GET",
            f"{S2_BASE}/paper/search",
            params={"query": keywords.replace("-", " "), "limit": limit, "fields": S2_FIELDS},
        )
        if response is None or response.status_code != 200:
            return []
        return [hit for p in response.json().get("data", []) if (hit := _canonical_hit(p, "s2_search"))]

    def batch(self, ids: list[str], fields: str = S2_FIELDS) -> list[dict | None]:
        results: list[dict | None] = []
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            response = self._request(
                "POST",
                f"{S2_BASE}/paper/batch",
                params={"fields": fields},
                json={"ids": chunk},
            )
            if response is None or response.status_code != 200:
                results.extend([None] * len(chunk))
                continue
            payload = response.json()
            results.extend(
                _canonical_hit(p, "s2_batch") if p and p.get("corpusId") is not None else None
                for p in payload
            )
        return results

    def dates(self, ids: list[str]) -> dict[str, str | None]:
        """Publication dates (ISO) for the ids S2 knows, keyed by corpus id.

        Papers S2 does not return are absent from the dict; a returned paper with no
        date maps to None. Used by the pipeline's date filter (roadmap 4.2).
        """
        out: dict[str, str | None] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            response = self._request(
                "POST",
                f"{S2_BASE}/paper/batch",
                params={"fields": "corpusId,year,publicationDate"},
                json={"ids": [f"CorpusId:{cid}" for cid in chunk]},
            )
            if response is None or response.status_code != 200:
                continue
            for record in response.json():
                if record and record.get("corpusId") is not None:
                    out[str(record["corpusId"])] = _iso_date(record)
        return out

    def match_title(self, title: str) -> dict | None:
        response = self._request(
            "GET",
            f"{S2_BASE}/paper/search/match",
            params={"query": title, "fields": S2_FIELDS},
        )
        if response is None or response.status_code == 404:
            return None
        if response.status_code != 200:
            log.warning("S2 title match returned %s", response.status_code)
            return None
        data = response.json().get("data") or []
        return _canonical_hit(data[0], "s2_match") if data else None


class ArxivClient(_BaseClient):
    def __init__(self, client: httpx.Client | None = None, **kwargs):
        kwargs.setdefault("min_interval", 3.0)
        super().__init__(client=client, **kwargs)

    def abstracts(self, ids: list[str], batch_size: int = 10) -> dict[str, str]:
        out: dict[str, str] = {}
        for start in range(0, len(ids), batch_size):
            chunk = ids[start : start + batch_size]
            response = self._request(
                "GET",
                ARXIV_URL,
                params={"id_list": ",".join(chunk), "max_results": len(chunk)},
            )
            if response is None or response.status_code != 200:
                continue
            try:
                feed = ET.fromstring(response.text)
            except ET.ParseError as exc:
                log.warning("arXiv returned invalid XML: %s", exc)
                continue
            for entry in feed.findall("a:entry", _ATOM):
                title = (entry.findtext("a:title", "", _ATOM) or "").strip()
                if title == "Error":
                    log.warning("arXiv Error entry: %s", entry.findtext("a:summary", "", _ATOM))
                    continue
                raw_id = entry.findtext("a:id", "", _ATOM) or ""
                aid = _ARXIV_VERSION.sub("", _ARXIV_PREFIX.sub("", raw_id.strip()))
                if not aid:
                    continue
                summary = entry.findtext("a:summary", "", _ATOM) or ""
                out[aid] = " ".join(summary.split())
        return out
