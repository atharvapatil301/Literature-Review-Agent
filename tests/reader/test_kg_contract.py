"""The KG agent's output goes straight into the Reader (shared CandidatePaper contract).

Offline: the KG agent runs on its test fakes, the Reader on its own.
"""

from litreview.kg import build_kg_graph, make_kg_node
from litreview.kg.prompts import GradeResult, ParsedItem, ParsedQuery
from litreview.reader import Retriever, build_reader_graph, make_reader_node
from litreview.schemas import CandidatePaper, SubQuestion
from tests.kg.test_graph import FakeArxiv, FakeKG, FakeLLM, FakeS2, paper, s2_hit
from tests.reader.fakes import FakeEmbedder, FakeReranker

# Body text of KG paper s2:1, as kg_builder builds it: sections joined by two spaces.
ABSTRACT = "Retrieval augmentation reduces hallucination in language models."
METHOD = "We retrieve passages with a dense retriever. Retrieval cuts hallucination by half."
BODY = ABSTRACT + "  " + METHOD


def kg_text():
    m0 = len(ABSTRACT) + 2
    return {"s2:1": [
        {"heading": "Abstract", "text": ABSTRACT, "start": 0, "end": len(ABSTRACT)},
        {"heading": "2 Method", "text": METHOD, "start": m0, "end": m0 + len(METHOD)},
    ]}


def run_pipeline():
    sqs = [SubQuestion(sq_id="SQ1", text="Which retrieval methods reduce hallucination?"),
           SubQuestion(sq_id="SQ2", text="How is hallucination measured?")]
    llm = FakeLLM(
        (ParsedQuery(items=[ParsedItem(sq_id="SQ1", keywords="retrieval hallucination"),
                            ParsedItem(sq_id="SQ2", keywords="hallucination measure")]), 10, 5),
        (GradeResult(relevant=["P1"]), 5, 1),   # SQ1: 1 relevant < min_relevant=2 -> low
        (GradeResult(relevant=["P1"]), 5, 1),   # SQ2: low too
    )
    kg = FakeKG(papers=[{**paper("s2:1", 3.0), "abstract": ABSTRACT}], text=kg_text())
    s2 = FakeS2({"retrieval hallucination": [s2_hit("77", "Hallucination benchmark from S2.")],
                 "hallucination measure": [s2_hit("77", "Hallucination benchmark from S2.")]})
    state = {"query_id": "q", "query": "How does retrieval reduce hallucination?", "sub_questions": sqs}
    state.update(make_kg_node(build_kg_graph(llm, kg, s2, FakeArxiv(), top_k=5, min_relevant=2))(state))
    reader = build_reader_graph(None, Retriever(embedder=FakeEmbedder(), reranker=FakeReranker()))
    state.update(make_reader_node(reader)(state))
    return state


def test_kg_output_is_the_readers_input():
    state = run_pipeline()
    cands = state["candidates"]
    assert all(isinstance(c, CandidatePaper) for c in cands)
    by_id = {c.corpus_id: c for c in cands}
    assert by_id["1"].sections and by_id["1"].abstract == ABSTRACT   # KG paper: full text
    assert by_id["77"].sections == [] and by_id["77"].abstract       # S2 paper: abstract only
    assert set(by_id["1"].sq_ids) == {"SQ1", "SQ2"}

    read = {p.corpus_id for p in state["read_papers"]}
    assert read == {"1", "77"}                                       # every candidate reaches the Reader
    assert state["evidence"]
    for span in state["evidence"]:
        a, b = span.offsets
        if span.corpus_id == "1":
            assert BODY[a:b] == span.text      # Reader offsets == KG coordinates
        else:
            assert span.section == "Abstract" and (a, b) == (0, len(span.text))
        assert span.sq_id in {"SQ1", "SQ2"} and span.title


def test_budget_is_reported_by_both_agents():
    state = run_pipeline()
    assert "budget_used" in state and state["budget_used"]["tool_calls"] > 0
