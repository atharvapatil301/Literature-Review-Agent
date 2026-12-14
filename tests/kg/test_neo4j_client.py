from collections.abc import Mapping
import importlib
import re
import sys
import types

import pytest

from litreview.kg import neo4j_client
from litreview.kg.neo4j_client import (
    ENTITY_SEEDS_Q,
    EXPAND_QUERIES,
    PAPER_SEEDS_Q,
    PASSAGES_Q,
    Neo4jKG,
    escape_lucene,
)


class FakeRecord(Mapping):
    """Minimal stand-in for neo4j.Record (supports dict(r) and r.data(), not a dict)."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    def data(self) -> dict:
        return dict(self._data)


class FakeDriver:
    def __init__(self, rows: list[dict] | None = None, verify_error: Exception | None = None):
        self.rows = rows or []
        self.verify_error = verify_error
        self.calls: list[dict] = []
        self.closed = False

    def execute_query(self, query, parameters_=None, routing_=None, database_=None, **kwargs):
        self.calls.append({
            "query": query,
            "parameters_": parameters_ or {},
            "routing_": routing_,
            "database_": database_,
        })
        return [FakeRecord(r) for r in self.rows], None, None

    def verify_connectivity(self):
        if self.verify_error is not None:
            raise self.verify_error

    def close(self):
        self.closed = True


LUCENE_SPECIALS = r'\+-!():^[]"{}~*?|&/'


@pytest.mark.parametrize(
    "raw, expected",
    [
        (LUCENE_SPECIALS, "".join(f"\\{c}" for c in LUCENE_SPECIALS)),
        ("a (b): c[d]", r"a \(b\)\: c\[d\]"),
        ("GPT-4 AND C++ OR NOT BERT", r"GPT\-4 and C\+\+ or not BERT"),
        ("ANDROID NORTH FORMAT and or not", "ANDROID NORTH FORMAT and or not"),
        ("  retrieval   ", "retrieval"),
        ("", ""),
        ("   \t\n  ", ""),
    ],
)
def test_escape_lucene(raw, expected):
    assert escape_lucene(raw) == expected


def test_cypher_constants_invariants():
    assert set(EXPAND_QUERIES) == {"cites", "cited_by", "coupled", "concept"}
    queries = {
        "paper_seeds": PAPER_SEEDS_Q,
        "entity_seeds": ENTITY_SEEDS_Q,
        "passages": PASSAGES_Q,
        **EXPAND_QUERIES,
    }
    for name, q in queries.items():
        assert not re.search(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DETACH|DROP)\b", q, re.I), name
        assert not re.search(r"\(\w*\s*:Paper\s*\{[^}]*work_id\b", q), f"{name}: bare :Paper by-id scan"
        assert re.search(r"\bORDER\s+BY\b", q, re.I), f"{name}: missing ORDER BY"
        assert re.search(r"\bLIMIT\b|\blimit\s*:", q, re.I), f"{name}: missing LIMIT"
        assert not re.search(r"\blog2\s*\(", q, re.I), f"{name}: Cypher has no log2()"

    for name, q in EXPAND_QUERIES.items():
        assert re.search(r":Work:Paper\s*\{[^}]*work_id\b", q), f"{name}: must lookup seed via :Work:Paper"


def test_empty_inputs_skip_queries():
    driver = FakeDriver()
    kg = Neo4jKG(driver)

    assert kg.paper_seeds("   ", 10) == []
    assert kg.entity_seeds([], 500, 10) == []
    assert kg.entity_seeds(["", "  "], 500, 10) == []
    assert kg.expand([], "cites", 50) == []
    assert kg.passages([], "rag", 3) == []
    assert kg.passages(["s2:1"], "   ", 3) == []
    assert driver.calls == []


def test_read_only_routing_escaped_params_and_plain_dicts():
    driver = FakeDriver(rows=[{"work_id": "s2:1", "title": "T", "score": 1.0}])
    kg = Neo4jKG(driver, database="neo4j")

    out_paper = kg.paper_seeds("a (b): c", k=10)
    out_entity = kg.entity_seeds(["GPT-4", "   ", "F1 (macro)"], max_df=500, k=10)
    out_expand = kg.expand(["s2:1"], "concept", limit=50, coupled_norm=5, max_df=500)

    for out in (out_paper, out_entity, out_expand):
        assert len(out) == 1 and type(out[0]) is dict

    assert len(driver.calls) == 3
    for call in driver.calls:
        assert call["routing_"] == "r"
        assert call["database_"] == "neo4j"

    assert driver.calls[0]["parameters_"]["q"] == r"a \(b\)\: c"
    assert driver.calls[0]["parameters_"]["k"] == 10
    assert driver.calls[1]["parameters_"]["names"] == [r"GPT\-4", r"F1 \(macro\)"]
    assert driver.calls[1]["parameters_"]["max_df"] == 500
    assert driver.calls[2]["parameters_"]["seeds"] == ["s2:1"]
    assert driver.calls[2]["parameters_"]["max_df"] == 500

    with pytest.raises(ValueError):
        kg.expand(["s2:1"], "bogus", limit=50)
    assert len(driver.calls) == 3


def test_passages_caps_per_paper_and_section_fallback():
    driver = FakeDriver(rows=[
        {"work_id": "s2:1", "text": "c1", "start": 10, "end": 20, "heading": "", "section_type": "method", "score": 9.0},
        {"work_id": "s2:1", "text": "c2", "start": 30, "end": 40, "heading": "Experiments", "section_type": "experiment", "score": 7.0},
        {"work_id": "s2:1", "text": "c3", "start": 50, "end": 60, "heading": "More", "section_type": "experiment", "score": 5.0},
        {"work_id": "s2:1", "text": "c4", "start": 70, "end": 80, "heading": "Tail", "section_type": "conclusion", "score": 3.0},
        {"work_id": "s2:2", "text": "other", "start": 0, "end": 5, "heading": None, "section_type": "introduction", "score": 4.0},
    ])
    kg = Neo4jKG(driver)

    rows = kg.passages(["s2:1", "s2:2"], "rag", limit_per_paper=2)

    p1 = [r for r in rows if r["work_id"] == "s2:1"]
    p2 = [r for r in rows if r["work_id"] == "s2:2"]
    assert [r["text"] for r in p1] == ["c1", "c2"]
    assert [r["section"] for r in p1] == ["method", "Experiments"]
    assert len(p2) == 1 and p2[0]["section"] == "introduction"
    assert driver.calls[0]["parameters_"]["ft_limit"] >= 200


def test_connect_lazy_import_and_closes_on_verify_failure(monkeypatch):
    # Module must stay importable without neo4j installed (non-KG runs and offline tests).
    monkeypatch.setitem(sys.modules, "neo4j", None)
    importlib.reload(neo4j_client)

    bad_driver = FakeDriver(verify_error=RuntimeError("neo4j down"))
    fake_neo4j = types.SimpleNamespace(
        GraphDatabase=types.SimpleNamespace(driver=lambda uri, auth=None, **kw: bad_driver)
    )
    monkeypatch.setitem(sys.modules, "neo4j", fake_neo4j)

    with pytest.raises(RuntimeError, match="neo4j down"):
        neo4j_client.Neo4jKG.connect("bolt://localhost:7687", "neo4j", "pw")
    assert bad_driver.closed is True
