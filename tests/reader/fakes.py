"""Offline stand-ins for the Reader's backends. No network.

FakeEmbedder   hashed bag-of-words vectors
FakeReranker   share of query words found in the document
FakeReaderLLM  the sufficiency check; scripted, or 'everything sufficient'
FakeJudgeLLM   the eval judge; word overlap with the question
"""

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from litreview.reader.evaluate import SpanLabel, SpanLabels
from litreview.reader.prompts import SubQuestionVerdict, SufficiencyReport
from litreview.reader.retrieval import tokenize

DIM = 256


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        out = []
        for t in texts:
            v = [0.0] * DIM
            for w in tokenize(t):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
            out.append(v)
        return out


def overlap(query: str, doc: str) -> float:
    q = set(tokenize(query))
    return len(q & set(tokenize(doc))) / len(q) if q else 0.0


class FakeReranker:
    def __init__(self):
        self.calls: list[tuple[str, int, int]] = []   # (query, n_docs, top_n)

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        self.calls.append((query, len(documents), top_n))
        scored = sorted(((i, overlap(query, d)) for i, d in enumerate(documents)), key=lambda t: -t[1])
        return scored[:top_n]


@dataclass
class FakeRaw:
    usage_metadata: dict = field(default_factory=lambda: {"input_tokens": 100, "output_tokens": 20})


class _Structured:
    def __init__(self, owner: "FakeLLMBase"):
        self.owner = owner

    def invoke(self, messages):
        self.owner.calls.append(list(messages))
        parsed = self.owner.respond(messages[-1][1])
        return {"raw": FakeRaw(), "parsed": parsed,
                "parsing_error": None if parsed is not None else "unparseable"}


class FakeLLMBase:
    def __init__(self):
        self.calls: list[list] = []

    def with_structured_output(self, schema, include_raw: bool = False):
        return _Structured(self)

    def respond(self, text: str) -> Any:  # pragma: no cover - overridden
        raise NotImplementedError


_SQ = re.compile(r"^## (SQ\d+):", re.M)


class FakeReaderLLM(FakeLLMBase):
    """script: list of callables (message text -> SufficiencyReport | None), used in
    order (the last repeats). Default: every sub-question sufficient, nothing dropped."""

    def __init__(self, script: Optional[Sequence[Callable[[str], Any]]] = None):
        super().__init__()
        self.script = list(script or [])

    def respond(self, text: str):
        if self.script:
            fn = self.script.pop(0) if len(self.script) > 1 else self.script[0]
            return fn(text)
        return SufficiencyReport(verdicts=[SubQuestionVerdict(sq_id=s, sufficient=True)
                                           for s in _SQ.findall(text)])


class FakeJudgeLLM(FakeLLMBase):
    """Labels S1.. by the share of question words in the passage."""

    def respond(self, text: str):
        query = re.search(r"Research question: (.*)", text).group(1)
        labels = []
        for sid, body in re.findall(r"\[(S\d+)\] (.*?)(?=\n\n\[S\d+\] |\Z)", text, re.S):
            o = overlap(query, body)
            lab = "relevant" if o >= 0.4 else "partial" if o >= 0.2 else "irrelevant"
            labels.append(SpanLabel(span_id=sid, label=lab, reason=f"overlap {o:.2f}"))
        return SpanLabels(labels=labels)
