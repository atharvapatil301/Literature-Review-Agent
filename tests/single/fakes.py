"""Offline stand-ins for the single-agent tests. No network, no API keys.

Reused from other components' tests: FakeKG (tests/kg), FakeEmbedder and
FakeReranker (tests/reader), and the checker's test-only OverlapVerifier.
"""

from types import SimpleNamespace

from langchain_core.messages import AIMessage, ToolMessage

from litreview.reader.retrieval import Retriever
from litreview.schemas import LLMDraft
from tests.reader.fakes import FakeEmbedder, FakeReranker

ABSTRACTS = {
    "101": "Retrieval-augmented generation grounds answers in retrieved passages and lowers "
           "the rate of unsupported statements in generated literature reviews.",
    "102": "Citation-graph traversal expands a seed set of papers along references and "
           "increases the recall of relevant papers in literature search.",
    "103": "A survey of benchmark datasets for question answering over scientific papers.",
}
DATES = {"101": "2023-04-01", "102": "2024-11-02", "103": "2025-07-01"}  # 103 is after a 2025-05 cutoff


def s2_hit(cid: str) -> dict:
    return {"work_id": f"s2:{cid}", "corpus_id": cid, "title": f"Paper {cid}",
            "abstract": ABSTRACTS[cid], "doi": None, "arxiv_id": None, "is_paper": True,
            "via": ["s2_search"], "score": None}


class FakeS2:
    def __init__(self, results=("101", "102", "103"), fail_search=False):
        self.results = list(results)
        self.fail_search = fail_search      # behave like a 429 after retries
        self.failed_requests = 0
        self.calls: list[tuple] = []
        self.cache_stats = {"hits": 0, "misses": 0}

    def search(self, keywords, limit=20):
        self.calls.append(("search", keywords))
        if self.fail_search:
            self.failed_requests += 1
            return []
        return [s2_hit(c) for c in self.results][:limit]

    def batch(self, ids, fields=None):
        self.calls.append(("batch", tuple(ids)))
        return [None] * len(ids)

    def match_title(self, title):
        return None

    def dates(self, ids):
        self.calls.append(("dates", tuple(ids)))
        return {c: DATES[c] for c in ids if c in DATES}


class FakeArxiv:
    def abstracts(self, ids, batch_size=10):
        return {}


def fake_retriever() -> Retriever:
    return Retriever(embedder=FakeEmbedder(), reranker=FakeReranker())


class FakeFinalLLM:
    """The backbone's final structured call: returns scripted LLMDrafts (None = parse failure)."""

    def __init__(self, *drafts):
        self.drafts = list(drafts)
        self.calls: list = []

    def with_structured_output(self, schema, include_raw=False):
        assert schema is LLMDraft and include_raw
        return self

    def invoke(self, messages):
        self.calls.append(messages)
        parsed = self.drafts.pop(0)
        return {"raw": SimpleNamespace(usage_metadata={"input_tokens": 500, "output_tokens": 100}),
                "parsed": parsed,
                "parsing_error": None if parsed is not None else ValueError("bad output")}


def ai(content="", tool_calls=None, tokens=(100, 10)) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [],
                     usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1],
                                     "total_tokens": sum(tokens)})


class ScriptedAgent:
    """Plays a fixed script through the real tools, the way the ReAct loop would.

    script items: ("call", tool_name, args) | ("say", text) | ("limit",)
    """

    def __init__(self, script, tools):
        self.script = script
        self.tools = {t.name: t for t in tools}
        self.tool_names = sorted(self.tools)

    def stream(self, inputs, config=None, stream_mode="values"):
        from langgraph.errors import GraphRecursionError

        messages = list(inputs["messages"])
        yield {"messages": list(messages)}
        for n, step in enumerate(self.script):
            if step[0] == "limit":
                raise GraphRecursionError("recursion limit reached")
            if step[0] == "say":
                messages.append(ai(step[1]))
            else:
                _, name, args = step
                call_id = f"call_{n}"
                messages.append(ai(tool_calls=[{"name": name, "args": args, "id": call_id}]))
                result = self.tools[name].invoke(args)
                messages.append(ToolMessage(content=result, tool_call_id=call_id, name=name))
            yield {"messages": list(messages)}


def scripted(script, seen: dict | None = None):
    """An agent_factory for SingleAgentRunner that plays `script`; records what it was built with."""
    def factory(llm, tools, system_prompt):
        agent = ScriptedAgent(script, tools)
        if seen is not None:
            seen.update(tools=agent.tool_names, prompt=system_prompt)
        return agent
    return factory
