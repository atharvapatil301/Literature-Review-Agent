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
    SECTIONS_Q,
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
        "sections": SECTIONS_Q,
        **EXPAND_QUERIES,
    }
    for name, q in queries.items():
        assert not re.search(r"\b(CREATE|MERGE|SET|DELETE|REMOVE|DETACH|DROP)\b", q, re.I), name
        assert not re.search(r"\(\w*\s*:Paper\s*\{[^}]*work_id\b", q), f"{name}: bare :Paper by-id scan"
        assert re.search(r"\bORDER\s+BY\b", q, re.I), f"{name}: missing ORDER BY"
        assert re.search(r"\bLIMIT\b|\blimit\s*:", q, re.I), f"{name}: missing LIMIT"
        assert not re.search(r"\blog2\s*\(", q, re.I), f"{name}: Cypher has no log2()"

    for name, q in {**EXPAND_QUERIES, "sections": SECTIONS_Q}.items():
        assert re.search(r":Work:Paper\s*\{[^}]*work_id\b", q), f"{name}: must look up by id via :Work:Paper"


def test_empty_inputs_skip_queries():
    driver = FakeDriver()
    kg = Neo4jKG(driver)

    assert kg.paper_seeds("   ", 10) == []
    assert kg.entity_seeds([], 500, 10) == []
    assert kg.entity_seeds(["", "  "], 500, 10) == []
    assert kg.expand([], "cites", 50) == []
    assert kg.sections([]) == {}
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


def test_sections_rebuilds_text_and_offsets_from_chunks():
    # Cleaned text of s2:1 (sections joined by two spaces, as kg_builder does):
    #   "Abs one.  First chunk. Second chunk.  Tail."
    #    0       8 10         22 23          36 38   43
    body = "Abs one.  First chunk. Second chunk.  Tail."
    driver = FakeDriver(rows=[
        {"work_id": "s2:1", "section_id": "s2:1#s0", "heading": "Abstract", "section_type": "abstract",
         "text": "Abs one.", "start": 0, "end": 8},
        {"work_id": "s2:1", "section_id": "s2:1#s1", "heading": "", "section_type": "method",
         "text": "First chunk.", "start": 10, "end": 22},
        {"work_id": "s2:1", "section_id": "s2:1#s1", "heading": "", "section_type": "method",
         "text": "Second chunk.", "start": 23, "end": 36},
        {"work_id": "s2:1", "section_id": "s2:1#s2", "heading": "Conclusion", "section_type": "conclusion",
         "text": "Tail.", "start": 38, "end": 43},
        {"work_id": "s2:2", "section_id": "s2:2#s0", "heading": None, "section_type": None,
         "text": "Other.", "start": 0, "end": 6},
    ])
    kg = Neo4jKG(driver)

    out = kg.sections(["s2:1", "s2:2", "s2:1"])

    assert driver.calls[0]["parameters_"]["ids"] == ["s2:1", "s2:2"]   # deduplicated
    assert driver.calls[0]["routing_"] == "r"
    secs = out["s2:1"]
    assert [s["heading"] for s in secs] == ["Abstract", "method", "Conclusion"]  # section_type fallback
    for s in secs:
        assert body[s["start"]:s["end"]] == s["text"]                 # offsets exact
    assert secs[1]["text"] == "First chunk. Second chunk."            # gap filled with a space
    assert out["s2:2"][0]["heading"] == "Section"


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
