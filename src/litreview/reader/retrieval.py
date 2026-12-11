"""The get_evidence tool: hybrid retrieval over the passages of a few papers.

Same recipe as the DADA2 SEC-filings agent, but over an in-memory pool (the
candidate papers' passages) instead of a vector database:

    dense (Cloudflare qwen3-embedding)  -+
                                         +-> RRF -> pool -> Cohere rerank -> top k
    lexical (BM25)                      -+

Each query (the sub-question, plus any rewrites on a stronger search) gets
a dense and a lexical list; all lists are fused with reciprocal rank fusion,
which uses positions only, so cosine and BM25 scores never need to be put on
one scale. The reranker then reads the ORIGINAL query against each pooled
passage and keeps the best k.

Strategies, each one step up from the last (compared in scripts/eval_reader.py):
    lexical        BM25 only
    dense          embeddings only
    hybrid         dense + BM25, fused with RRF
    hybrid+rerank  hybrid, then Cohere rerank        (the default)

Configure in .env:
    CLOUDFLARE_API_TOKEN=...   (Workers AI permission)
    CLOUDFLARE_ACCOUNT_ID=...  (optional; looked up from the token if empty)
    COHERE_API_KEY=...
"""

import hashlib
import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Iterable, Optional, Protocol, Sequence

from ..schemas import CandidatePaper, Passage
from .passages import chunk_paper

log = logging.getLogger(__name__)

K = 5            # passages returned per call
POOL = 20        # fused candidates the reranker reorders
RRF_K = 60       # the constant in reciprocal rank fusion
STRATEGIES = ("lexical", "dense", "hybrid", "hybrid+rerank")
DEFAULT_STRATEGY = "hybrid+rerank"

EMBED_MODEL = "@cf/qwen/qwen3-embedding-0.6b"
RERANK_MODEL = "rerank-v3.5"


# ---------------------------------------------------------------- interfaces

class Embedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """(index into documents, relevance score), best first."""
        ...


# ---------------------------------------------------------------- backends

def _retry(fn, *args, attempts: int = 4, wait: float = 6.0, **kwargs):
    """Free tiers rate-limit (Cohere trial: 10 rerank calls a minute). Back off and retry."""
    for i in range(attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
            if i == attempts - 1:
                raise
            log.warning("%s failed (%s); retrying in %.0fs", getattr(fn, "__name__", fn), e, wait * (i + 1))
            time.sleep(wait * (i + 1))


class CloudflareEmbedder:
    """qwen3-embedding-0.6b on Cloudflare Workers AI (as in DADA2/rag/embed.py)."""

    BATCH = 100

    def __init__(self, token: Optional[str] = None, account_id: Optional[str] = None):
        import requests
        from dotenv import load_dotenv

        load_dotenv()
        token = token or os.getenv("CLOUDFLARE_API_TOKEN") or os.getenv("CLOUDFLARE_API_KEY")
        if not token:
            raise RuntimeError("The Reader's dense retrieval needs CLOUDFLARE_API_TOKEN in .env.")
        self._requests = requests
        self.headers = {"Authorization": f"Bearer {token}"}
        account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID")
        if not account_id:
            r = requests.get("https://api.cloudflare.com/client/v4/accounts",
                             headers=self.headers, timeout=30).json()
            account_id = r["result"][0]["id"]
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{EMBED_MODEL}"

    def _post(self, batch: list[str]) -> list[list[float]]:
        r = self._requests.post(self.url, headers=self.headers, json={"text": batch}, timeout=120).json()
        if not r.get("success"):
            raise RuntimeError(f"Cloudflare embeddings refused: {r.get('errors')}")
        return r["result"]["data"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self.BATCH):
            out.extend(_retry(self._post, texts[start:start + self.BATCH]))
        return out


class CohereReranker:
    def __init__(self, api_key: Optional[str] = None, model: str = RERANK_MODEL):
        import cohere
        from dotenv import load_dotenv

        load_dotenv()
        api_key = api_key or os.getenv("COHERE_API_KEY")
        if not api_key:
            raise RuntimeError("The Reader's reranker needs COHERE_API_KEY in .env.")
        self.client = cohere.ClientV2(api_key=api_key)
        self.model = model

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        if not documents:
            return []
        resp = _retry(self.client.rerank, model=self.model, query=query,
                      documents=documents, top_n=min(top_n, len(documents)))
        return [(r.index, float(r.relevance_score)) for r in resp.results]


class CachedEmbedder:
    """Embeds each distinct text once. With a path, the cache persists across
    runs, so an eval re-run (or a second strategy) does not re-embed."""

    def __init__(self, inner: Embedder, path: Optional[str] = None):
        self.inner, self.path = inner, Path(path) if path else None
        self.cache: dict[str, list[float]] = {}
        if self.path and self.path.exists():
            self.cache = json.loads(self.path.read_text())

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        missing = list(dict.fromkeys(t for t in texts if self._key(t) not in self.cache))
        if missing:
            for t, v in zip(missing, self.inner.embed_documents(missing)):
                self.cache[self._key(t)] = v
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.cache))
        return [self.cache[self._key(t)] for t in texts]


# ---------------------------------------------------------------- ranking pieces

_STOP = frozenset("a an and are as at be by for from has have how in is it its of on or that the "
                  "this to was were what when where which while who why with do does can".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


def bm25_ranking(query: str, docs: Sequence[str]) -> list[int]:
    from rank_bm25 import BM25Okapi

    if not docs:
        return []
    bm = BM25Okapi([tokenize(d) or ["_"] for d in docs])
    scores = bm.get_scores(tokenize(query))
    return sorted(range(len(docs)), key=lambda i: -scores[i])


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def dense_ranking(query: str, docs: Sequence[str], embedder: Embedder) -> list[int]:
    if not docs:
        return []
    vecs = embedder.embed_documents([query, *docs])
    q, dvecs = vecs[0], vecs[1:]
    sims = [_cosine(q, d) for d in dvecs]
    return sorted(range(len(docs)), key=lambda i: -sims[i])


def rrf(rankings: Iterable[Sequence], k: int = RRF_K) -> list[tuple[object, float]]:
    """Reciprocal rank fusion: each list votes 1 / (k + rank) for each item
    (rank from 1). Returns (item, fused score), best first."""
    scores: dict = {}
    for ranking in rankings:
        for pos, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + pos)
    return sorted(scores.items(), key=lambda kv: -kv[1])


# ---------------------------------------------------------------- the retriever

class Retriever:
    """Holds the backends; `rank` is the one routine every strategy goes through.

    embedder / reranker default to Cloudflare / Cohere, created on first use,
    so a lexical-only run needs neither key.
    """

    def __init__(self, embedder: Optional[Embedder] = None, reranker: Optional[Reranker] = None,
                 embed_cache: Optional[str] = None):
        self._embedder, self._reranker, self._embed_cache = embedder, reranker, embed_cache
        self.calls = {"embed": 0, "rerank": 0}

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = CloudflareEmbedder()
        if not isinstance(self._embedder, CachedEmbedder):
            self._embedder = CachedEmbedder(self._embedder, self._embed_cache)
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CohereReranker()
        return self._reranker

    def rank(self, query: str, docs: Sequence[str], *, k: int = K, pool: int = POOL,
             strategy: str = DEFAULT_STRATEGY, extra_queries: Sequence[str] = (),
             lexical_docs: Optional[Sequence[str]] = None,
             groups: Optional[Sequence[str]] = None) -> list[tuple[int, float]]:
        """Rank docs for a query. Returns (doc index, score), best first, at most k.

        extra_queries are rewrites: each gets its own dense/lexical lists in the
        fusion, but the reranker always reads the original query.
        lexical_docs lets BM25 see a different text per doc (default: docs).
        groups (e.g. each doc's paper id) makes the pool fair: see fair_pool.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; use one of {STRATEGIES}")
        if not docs:
            return []
        queries = list(dict.fromkeys([query, *extra_queries]))
        lex_docs = lexical_docs if lexical_docs is not None else docs
        rankings: list[list[int]] = []
        if strategy != "dense":
            rankings += [bm25_ranking(q, lex_docs) for q in queries]
        if strategy != "lexical":
            self.calls["embed"] += 1
            rankings += [dense_ranking(q, docs, self.embedder) for q in queries]
        fused = rrf(rankings)
        size = max(pool, k)
        if groups is not None:
            chosen = set(fair_pool([int(i) for i, _ in fused], groups, size))
            fused = [(i, s) for i, s in fused if i in chosen]
        if strategy != "hybrid+rerank":
            return [(int(i), s) for i, s in fused[:k]]
        pooled = [int(i) for i, _ in fused[:size]]
        self.calls["rerank"] += 1
        reranked = self.reranker.rerank(query, [docs[i] for i in pooled], top_n=k)
        return [(pooled[j], score) for j, score in reranked]


def fair_pool(ranked: Sequence[int], groups: Sequence[str], size: int) -> list[int]:
    """Pick `size` items from a best-first ranking, giving each group an equal
    share first and filling what is left with the best remaining items.

    Without this, one long paper (Generative Agents has 120 passages) can take
    every slot of the rerank pool, and the reranker never sees the other
    papers at all. Returns indices in their original ranked order.
    """
    names = list(dict.fromkeys(groups[i] for i in ranked))
    if not names:
        return []
    share = -(-size // len(names))   # ceil
    taken, count = [], {}
    for i in ranked:
        if len(taken) == size:
            break
        if count.get(groups[i], 0) < share:
            taken.append(i)
            count[groups[i]] = count.get(groups[i], 0) + 1
    if len(taken) < size:
        chosen = set(taken)
        taken += [i for i in ranked if i not in chosen][:size - len(taken)]
    order = {i: n for n, i in enumerate(ranked)}
    return sorted(taken, key=order.__getitem__)


def passage_doc(p: Passage) -> str:
    """What the embedder and reranker read: the passage with its paper and section."""
    return f"{p.title}\nSection: {p.section or '-'}\n{p.text}"


_default: Optional[Retriever] = None


def default_retriever() -> Retriever:
    global _default
    if _default is None:
        _default = Retriever()
    return _default


def get_evidence(query: str, papers: Sequence[CandidatePaper], *, k: int = K, pool: int = POOL,
                 strategy: str = DEFAULT_STRATEGY, extra_queries: Sequence[str] = (),
                 retriever: Optional[Retriever] = None) -> list[Passage]:
    """The Reader's tool: the passages of `papers` most relevant to `query`, best first.

    The rerank pool gives every paper a fair share (fair_pool), so one long
    paper cannot crowd the others out before the reranker sees them.
    Each Passage carries corpus_id, title, section, text, offsets (into the
    paper's body text) and score (reranker relevance in [0, 1] for
    hybrid+rerank, otherwise the RRF score).
    """
    retriever = retriever or default_retriever()
    passages = [p for paper in papers for p in chunk_paper(paper)]
    ranked = retriever.rank(query, [passage_doc(p) for p in passages], k=k, pool=pool,
                            strategy=strategy, extra_queries=extra_queries,
                            lexical_docs=[f"{p.section or ''} {p.text}" for p in passages],
                            groups=[p.corpus_id for p in passages])
    return [passages[i].model_copy(update={"score": round(score, 6)}) for i, score in ranked]
