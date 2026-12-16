"""Offline tests for the Semantic Scholar and arXiv clients (httpx.MockTransport)."""

import json
import logging

import httpx
import pytest

from litreview.kg.apis import ArxivClient, S2Client


def client(handler, cls=S2Client, **kwargs):
    """Client with a MockTransport and zero-duration sleeps, recording requests and sleeps."""
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    http = httpx.Client(transport=httpx.MockTransport(wrapped))
    kwargs.setdefault("sleep", sleeps.append)
    kwargs.setdefault("clock", lambda: 0.0)
    kwargs.setdefault("min_interval", 0.0)
    obj = cls(client=http, **kwargs)
    obj._test_requests = requests
    obj._test_sleeps = sleeps
    return obj


def paper(corpus_id=123, title="RAG: Methods", abstract="We present...", doi="10.1000/X", arxiv="2101.00001v2"):
    return {
        "paperId": "abc",
        "corpusId": corpus_id,
        "title": title,
        "abstract": abstract,
        "externalIds": {"DOI": doi, "ArXiv": arxiv},
        "authors": [{"name": "A. Author"}],
        "openAccessPdf": {"url": "https://example.org/x.pdf"},
    }


def test_s2_search_normalizes_and_ignores_extra_keys():
    s2 = client(lambda req: httpx.Response(200, json={"total": 1, "data": [paper()]}), api_key="secret")

    hits = s2.search("retrieval-augmented generation", limit=5)

    assert len(hits) == 1
    assert hits[0] == {
        "work_id": "s2:123",
        "corpus_id": "123",
        "title": "RAG: Methods",
        "abstract": "We present...",
        "doi": "10.1000/X",
        "arxiv_id": "2101.00001",
        "is_paper": True,
        "via": ["s2_search"],
        "score": None,
    }
    req = s2._test_requests[0]
    assert req.url.params["query"] == "retrieval augmented generation"
    assert req.url.params["limit"] == "5"
    assert req.url.params["fields"] == "corpusId,title,abstract,externalIds"
    assert req.headers["x-api-key"] == "secret"


def test_s2_batch_chunks_at_500_preserves_null_alignment():
    ids = [f"DOI:10.0000/{i}" for i in range(501)]

    def handler(req):
        body = json.loads(req.content)
        assert set(body) == {"ids"}
        assert len(body["ids"]) <= 500
        assert "fields=" in str(req.url)
        return httpx.Response(200, json=[None if i % 2 == 0 else paper(corpus_id=i) for i, _ in enumerate(body["ids"])])

    s2 = client(handler)
    results = s2.batch(ids)

    assert len(s2._test_requests) == 2
    assert len(results) == 501
    assert results[0] is None
    assert results[1]["corpus_id"] == "1"
    assert results[499]["corpus_id"] == '499'
    assert results[500] is None


def test_s2_dates_prefers_publication_date_and_falls_back_to_year():
    def handler(req):
        assert req.url.params["fields"] == "corpusId,year,publicationDate"
        assert json.loads(req.content)["ids"] == ["CorpusId:1", "CorpusId:2", "CorpusId:3"]
        return httpx.Response(200, json=[
            {"corpusId": 1, "publicationDate": "2024-03-15", "year": 2024},
            {"corpusId": 2, "publicationDate": None, "year": 2023},
            {"corpusId": 3, "publicationDate": None, "year": None},
        ])

    s2 = client(handler)

    assert s2.dates(["1", "2", "3"]) == {"1": "2024-03-15", "2": "2023-01-01", "3": None}


def test_s2_request_cache_replays_successful_responses(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(200, json=[paper(corpus_id=1)])

    s2 = client(handler, cache_dir=tmp_path)
    first = s2.batch(["CorpusId:1"])
    second = s2.batch(["CorpusId:1"])

    assert len(calls) == 1
    assert s2.cache_stats == {"hits": 1, "misses": 1, "failed": 0}
    assert second == first


def test_s2_cache_stores_only_successes(tmp_path):
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(404, json={"error": "no"})

    s2 = client(handler, cache_dir=tmp_path)
    s2.match_title("x")
    s2.match_title("x")

    assert len(calls) == 2
    assert s2.cache_stats == {"hits": 0, "misses": 2, "failed": 0}


def test_s2_match_title_404_returns_none_no_retry():
    s2 = client(lambda req: httpx.Response(404, json={"error": "Title match not found"}))

    assert s2.match_title("Definitely Not A Real Title") is None
    assert len(s2._test_requests) == 1
    assert s2._test_sleeps == []


def test_retry_429_no_retry_after_then_succeeds():
    responses = iter([
        httpx.Response(429, json={"code": "429"}),
        httpx.Response(503, headers={"Retry-After": "7"}),
        httpx.Response(200, json={"total": 0, "data": []}),
    ])
    s2 = client(lambda req: next(responses), min_interval=1.0)

    assert s2.search("rag", limit=5) == []
    assert len(s2._test_requests) == 3
    assert s2._test_sleeps == [1.0, 7.0]


def test_retry_gives_up_after_3_retries_and_returns_empty():
    s2 = client(lambda req: httpx.Response(429, json={"code": "429"}), min_interval=1.0)

    assert s2.search("rag", limit=5) == []
    assert len(s2._test_requests) == 4
    assert s2._test_sleeps == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("retry_after", ["0", "Wed, 21 Oct 2015 07:28:00 GMT"])
def test_retry_never_sooner_than_min_interval(retry_after):
    # S2 allows 1 request per second across all endpoints: a retry counts too.
    responses = iter([
        httpx.Response(429, headers={"Retry-After": retry_after}),
        httpx.Response(200, json={"total": 0, "data": []}),
    ])
    s2 = client(lambda req: next(responses), min_interval=1.0)

    assert s2.search("rag", limit=5) == []
    assert len(s2._test_requests) == 2
    assert s2._test_sleeps == [1.0]


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_api_key_raises_without_retry(status):
    s2 = client(lambda req: httpx.Response(status, json={"message": "Forbidden"}), api_key="bad")

    with pytest.raises(RuntimeError, match=str(status)):
        s2.search("rag", limit=5)
    assert len(s2._test_requests) == 1
    assert s2._test_sleeps == []


ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/hep-ex/0307015v1</id>
    <title>Old paper</title>
    <summary>
      Line one.
      Line two.
    </summary>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/1805.02262v2</id>
    <title>New paper</title>
    <summary>  New abstract.  </summary>
  </entry>
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_bad</id>
    <title>Error</title>
    <summary>incorrect id format</summary>
  </entry>
</feed>
"""


def test_arxiv_out_of_order_ids_version_stripping_and_error_entry(caplog):
    arxiv = client(lambda req: httpx.Response(200, text=ATOM), cls=ArxivClient)

    with caplog.at_level(logging.WARNING):
        out = arxiv.abstracts(["1805.02262", "hep-ex/0307015", "bad"], batch_size=10)

    assert out == {
        "hep-ex/0307015": "Line one. Line two.",
        "1805.02262": "New abstract.",
    }
    assert "bad" not in out
    assert any("Error" in rec.message for rec in caplog.records)
    req = arxiv._test_requests[0]
    assert req.url.params["max_results"] == "3"
    assert req.url.params["id_list"] == "1805.02262,hep-ex/0307015,bad"


def test_arxiv_batches_and_spacing():
    ids = [f"2101.{i:05d}" for i in range(25)]
    now = [0.0]
    sleeps: list[float] = []

    def fake_clock():
        return now[0]

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    def handler(req):
        return httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'></feed>")

    arxiv = client(
        handler,
        cls=ArxivClient,
        min_interval=3.0,
        sleep=fake_sleep,
        clock=fake_clock,
    )
    assert arxiv.abstracts(ids, batch_size=10) == {}
    assert len(arxiv._test_requests) == 3
    assert [req.url.params["max_results"] for req in arxiv._test_requests] == ["10", "10", "5"]
    assert sleeps == [3.0, 3.0]
