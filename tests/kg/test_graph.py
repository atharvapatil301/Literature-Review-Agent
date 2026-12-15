import logging
from types import SimpleNamespace

import pytest

from litreview.kg import (
    GRADE_INSTRUCTIONS,
    PARSE_INSTRUCTIONS,
    build_kg_graph,
    make_kg_node,
)
from litreview.kg.graph import (
    MAX_TITLE_LOOKUPS,
    RRF_K,
    api_search_node,
    enrich_node,
    format_node,
    grade_node,
    kg_search_node,
    parse_node,
    route_after_grade,
    route_after_parse,
)
from litreview.kg.prompts import GradeResult, ParsedItem, ParsedQuery
from litreview.schemas import CandidatePaper, PaperSection, SubQuestion, Usage


class FakeLLM:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []
        self.schemas = []

    def with_structured_output(self, schema, *, include_raw):
        assert schema in (ParsedQuery, GradeResult) and include_raw
        self.schemas.append(schema)
        return self

    def invoke(self, messages):
        self.calls.append(tuple(messages))
        parsed, input_tokens, output_tokens = next(self.replies)
        return {
            "parsed": parsed,
            "parsing_error": ValueError("invalid parse") if parsed is None else None,
            "raw": SimpleNamespace(usage_metadata={
                "input_tokens": input_tokens, "output_tokens": output_tokens,
            }),
        }


class FakeKG:
    def __init__(self, *, papers=(), entities=(), edges=None, text=None):
        self.papers = papers
        self.entities = entities
        self.edges = edges or {}
        self.text = text or {}  # work_id -> [{heading, text, start, end}]
        self.calls = []

    def paper_seeds(self, keywords, k):
        self.calls.append(("paper_seeds", keywords))
        return list(self.papers)

    def entity_seeds(self, names, max_df, k):
        self.calls.append(("entity_seeds", tuple(names)))
        return list(self.entities)

    def expand(self, seed_ids, edge_type, limit, *, coupled_norm=5, max_df=500):
        self.calls.append((edge_type, tuple(seed_ids)))
        return list(self.edges.get(edge_type, ()))

    def sections(self, paper_ids):
        self.calls.append(("sections", tuple(paper_ids)))
        return {wid: self.text[wid] for wid in paper_ids if wid in self.text}


def paper(work_id, score):
    return {"work_id": work_id, "title": f"Paper {work_id}", "abstract": "Summary.", "score": score}


def parsed_state(*entities):
    question = SubQuestion(sq_id="SQ1", text="How is retrieval evaluated?")
    return {"sub_questions": [question], "parsed": {
        "SQ1": ParsedItem(sq_id="SQ1", keywords="retrieval evaluation", entities=list(entities)),
    }}


def test_parse_falls_back_to_sq0_after_retry():
    query = "How is retrieval evaluated?"
    llm = FakeLLM((None, 7, 2), (None, 3, 4))

    update = parse_node({"query": query, "sub_questions": []}, llm)

    assert len(llm.calls) == 2
    assert len(llm.calls[1]) > len(llm.calls[0])
    assert update["sub_questions"] == [SubQuestion(sq_id="SQ0", text=query)]
    assert update["parsed"] == {"SQ0": ParsedItem(sq_id="SQ0", keywords=query, entities=[])}
    assert update["usage"].input_tokens == 10
    assert update["usage"].output_tokens == 6


def test_partial_parse_preserves_valid_item():
    questions = [
        SubQuestion(sq_id="SQ1", text="Which datasets measure recall?"),
        SubQuestion(sq_id="SQ2", text="Which metrics measure precision?"),
    ]
    item = ParsedItem(sq_id="SQ1", keywords="recall benchmarks", entities=["Recall"])
    llm = FakeLLM((ParsedQuery(items=[item]), 7, 2))

    update = parse_node({"query": "Retrieval evaluation", "sub_questions": questions}, llm)

    assert len(llm.calls) == 1
    assert update["parsed"] == {
        "SQ1": item,
        "SQ2": ParsedItem(sq_id="SQ2", keywords=questions[1].text, entities=[]),
    }


def test_parse_warns_once_on_unknown_sq_ids_and_still_falls_back(caplog):
    questions = [
        SubQuestion(sq_id="SQ1", text="Which datasets measure recall?"),
        SubQuestion(sq_id="SQ2", text="Which metrics measure precision?"),
    ]
    known = ParsedItem(sq_id="SQ1", keywords="recall benchmarks", entities=["Recall"])
    unknown = ParsedItem(sq_id="SQ9", keywords="stray search")
    llm = FakeLLM((ParsedQuery(items=[known, unknown]), 7, 2))
    state = {"query": "Retrieval evaluation", "sub_questions": questions}

    with caplog.at_level(logging.WARNING, logger="litreview.kg.graph"):
        update = parse_node(state, llm)

        warnings = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
        assert len(warnings) == 1
        assert "SQ9" in warnings[0].getMessage()
        assert update["parsed"] == {
            "SQ1": known,
            "SQ2": ParsedItem(sq_id="SQ2", keywords=questions[1].text, entities=[]),
        }

        matched = FakeLLM((ParsedQuery(items=[
            known, ParsedItem(sq_id="SQ2", keywords="precision metrics"),
        ]), 5, 1))
        parse_node(state, matched)
        assert len([rec for rec in caplog.records if rec.levelno == logging.WARNING]) == 1

        # An unparseable reply takes the retry path; its mismatch is already reported there.
        unparsed = FakeLLM((None, 3, 1), (None, 2, 1))
        parse_node(state, unparsed)
        assert len([rec for rec in caplog.records if rec.levelno == logging.WARNING]) == 1


def test_search_expands_from_merged_seed_scores():
    first, second, external = "s2:1", "s2:2", "doi:10.1000/example"
    kg = FakeKG(
        papers=[paper(first, 8.0), paper(second, 2.0)],
        entities=[dict(paper(second, 0.75), via=["e:recall"])],
        edges={"cites": [
            {"seed": first, "work_id": second, "is_paper": True, "w": 1.0,
             "title": f"Paper {second}", "abstract": "Summary.", "doi": None, "arxiv_id": None},
            {"seed": second, "work_id": external, "is_paper": False, "w": 1.0,
             "title": "Cited study", "abstract": None, "doi": "10.1000/example", "arxiv_id": None},
        ]},
    )

    update = kg_search_node(parsed_state("Recall"), kg, top_k=3)

    hits = update["kg_hits"]["SQ1"]
    assert [hit["work_id"] for hit in hits] == [second, first, external]
    assert [hit["kg_score"] for hit in hits] == pytest.approx([1.25, 1.0, 0.375])
    assert set(hits[0]["paths"]) == {"paper_ft", "entity_ft:e:recall", f"cites<-{first}"}
    assert hits[0]["corpus_id"] == "2"
    assert hits[-1]["corpus_id"] is None
    assert hits[-1]["paths"] == [f"cites<-{second}"]
    assert kg.calls[1] == ("entity_seeds", ("Recall",))
    expansions = kg.calls[2:-1]
    assert {edge for edge, _ in expansions} == {"cites", "cited_by", "coupled", "concept"}
    assert all(set(seeds) == {first, second} and len(seeds) == 2 for _, seeds in expansions)
    assert kg.calls[-1] == ("sections", (second, first))  # KG papers only, one query
    assert update["tool_calls"] == len(kg.calls) == 7


def test_search_breaks_top_k_ties_before_fetching_sections():
    kg = FakeKG(
        papers=[paper("s2:2", 4.0)],
        entities=[dict(paper("s2:1", 1.0), via=["e:recall"])],
        text={"s2:1": [{"heading": "Abstract", "text": "Summary.", "start": 0, "end": 8},
                       {"heading": "Methods", "text": "Chunk", "start": 10, "end": 15}],
              "s2:2": [{"heading": "Abstract", "text": "Other.", "start": 0, "end": 6}]},
    )

    hits = kg_search_node(parsed_state("Recall"), kg, top_k=1)["kg_hits"]["SQ1"]

    assert [hit["work_id"] for hit in hits] == ["s2:1"]
    assert kg.calls[-1] == ("sections", ("s2:1",))  # only papers that made the top-k
    assert hits[0]["abstract"] == "Summary."
    assert hits[0]["sections"] == [
        PaperSection(heading="Abstract", text="Summary.", start=0, end=8),
        PaperSection(heading="Methods", text="Chunk", start=10, end=15),
    ]


def test_sections_fetched_once_for_all_sub_questions():
    questions = [SubQuestion(sq_id="SQ1", text="A?"), SubQuestion(sq_id="SQ2", text="B?")]
    state = {"sub_questions": questions, "parsed": {
        "SQ1": ParsedItem(sq_id="SQ1", keywords="a"), "SQ2": ParsedItem(sq_id="SQ2", keywords="b")}}
    kg = FakeKG(papers=[paper("s2:1", 2.0), paper("s2:2", 1.0)],
                text={"s2:1": [{"heading": "Intro", "text": "One.", "start": 0, "end": 4}]})

    update = kg_search_node(state, kg, top_k=5)

    assert [c for c in kg.calls if c[0] == "sections"] == [("sections", ("s2:1", "s2:2"))]
    for sq in ("SQ1", "SQ2"):
        by_id = {h["work_id"]: h for h in update["kg_hits"][sq]}
        assert by_id["s2:1"]["sections"][0].text == "One."
        assert by_id["s2:2"]["sections"] == []      # no chunks in the KG: abstract only


def test_search_without_seeds_skips_followup_queries():
    kg = FakeKG()

    update = kg_search_node(parsed_state(), kg, top_k=3)

    assert update["kg_hits"] == {"SQ1": []}
    assert kg.calls == [("paper_seeds", "retrieval evaluation")]
    assert update["tool_calls"] == 1


class FakeS2:
    def __init__(self, results_by_query=None, *, batch_map=None, match_map=None):
        self.results_by_query = results_by_query or {}
        self.batch_map = batch_map or {}
        self.match_map = match_map or {}
        self.calls = []
        self.batch_calls = []
        self.match_calls = []

    def search(self, keywords, limit=20):
        self.calls.append((keywords, limit))
        return [dict(hit) for hit in self.results_by_query.get(keywords, ())]

    def batch(self, ids, fields=None):
        self.batch_calls.append(list(ids))
        return [dict(self.batch_map[i]) if i in self.batch_map else None for i in ids]

    def match_title(self, title):
        self.match_calls.append(title)
        hit = self.match_map.get(title)
        return dict(hit) if hit is not None else None


class FakeArxiv:
    def __init__(self, abstracts_map=None):
        self.abstracts_map = abstracts_map or {}
        self.calls = []

    def abstracts(self, ids, batch_size=10):
        self.calls.append(list(ids))
        return {aid: self.abstracts_map[aid] for aid in ids if aid in self.abstracts_map}


def kg_hit(work_id, *, is_paper=True):
    return {
        "work_id": work_id,
        "corpus_id": work_id.removeprefix("s2:") if is_paper else None,
        "title": f"Title {work_id}",
        "abstract": "Abstract text." if is_paper else None,
        "doi": None,
        "arxiv_id": None,
        "is_paper": is_paper,
        "kg_score": 1.0,
        "paths": ["paper_ft"],
        "sections": [],
    }


def s2_hit(corpus_id, abstract="S2 abstract."):
    return {
        "work_id": f"s2:{corpus_id}",
        "corpus_id": str(corpus_id),
        "title": f"S2 {corpus_id}",
        "abstract": abstract,
        "doi": None,
        "arxiv_id": None,
        "is_paper": True,
        "via": ["s2_search"],
        "score": None,
    }


def hit_titled(work_id, title, *, abstract=None, sections=None, paths=("paper_ft",)):
    """A KG-shaped hit whose title is chosen, so two corpus ids can share one title."""
    return {
        **kg_hit(work_id),
        "title": title,
        "abstract": abstract,
        "paths": list(paths),
        "sections": list(sections or []),
    }


def test_grade_filters_by_local_id_preserves_order_and_ignores_external_works():
    sqs = [SubQuestion(sq_id="SQ1", text="First?"), SubQuestion(sq_id="SQ2", text="Second?")]
    orig_sq1 = [kg_hit("s2:1"), kg_hit("s2:2"), kg_hit("s2:3")]
    orig_sq2 = [kg_hit(f"t:ext{i}", is_paper=False) for i in range(3)]
    llm = FakeLLM(
        (GradeResult(relevant=["P3", "P1", "P3", "P99"]), 10, 2),
        (GradeResult(relevant=["P1", "P2", "P3"]), 12, 3),
    )

    update = grade_node(
        {"sub_questions": sqs, "kg_hits": {"SQ1": list(orig_sq1), "SQ2": list(orig_sq2)}},
        llm,
        min_relevant=2,
    )

    assert [h["work_id"] for h in update["kg_hits"]["SQ1"]] == ["s2:1", "s2:3"]
    assert [h["work_id"] for h in update["kg_hits"]["SQ2"]] == ["t:ext0", "t:ext1", "t:ext2"]
    assert update["low_sqs"] == ["SQ2"]
    assert len(orig_sq1) == 3  # input state not mutated
    assert update["usage"] == Usage(input_tokens=22, output_tokens=5)


def test_grade_handles_empty_hits_empty_verdict_and_parse_failure():
    sqs = [
        SubQuestion(sq_id="SQ1", text="Empty?"),
        SubQuestion(sq_id="SQ2", text="Drop all?"),
        SubQuestion(sq_id="SQ3", text="Fail?"),
    ]
    llm = FakeLLM(
        (GradeResult(relevant=[]), 8, 1),
        (None, 5, 2),
        (None, 4, 3),
    )
    sq3_hits = [kg_hit("s2:10"), kg_hit("s2:11")]

    update = grade_node(
        {
            "sub_questions": sqs,
            "kg_hits": {"SQ1": [], "SQ2": [kg_hit("s2:5"), kg_hit("s2:6")], "SQ3": sq3_hits},
            "usage": Usage(input_tokens=100, output_tokens=10),
        },
        llm,
        min_relevant=2,
    )

    assert len(llm.calls) == 3  # 0 calls for SQ1, 1 for SQ2, 2 for SQ3
    assert update["kg_hits"]["SQ2"] == []
    assert [h["work_id"] for h in update["kg_hits"]["SQ3"]] == ["s2:10", "s2:11"]
    assert update["low_sqs"] == ["SQ1", "SQ2", "SQ3"]
    assert update["usage"] == Usage(input_tokens=117, output_tokens=16)


_MISSING = object()


@pytest.mark.parametrize(
    "low_sqs, expected_queries",
    [
        (_MISSING, ["kw1", "kw2"]),
        ([], []),
        (["SQ2"], ["kw2"]),
    ],
)
def test_api_search_targets_only_intended_sqs(low_sqs, expected_queries):
    s2 = FakeS2({
        "kw1": [s2_hit("101", "Abs 1.")],
        "kw2": [s2_hit("202", "Abs 2."), s2_hit("201", None)],
    })
    state = {
        "parsed": {
            "SQ1": ParsedItem(sq_id="SQ1", keywords="kw1"),
            "SQ2": ParsedItem(sq_id="SQ2", keywords="kw2"),
        },
        "tool_calls": 4,
    }
    if low_sqs is not _MISSING:
        state["low_sqs"] = low_sqs

    update = api_search_node(state, s2, top_k=5)

    assert s2.calls == [(q, 5) for q in expected_queries]
    assert update["tool_calls"] == 4 + len(expected_queries)
    if "kw2" in expected_queries:
        hits = update["api_hits"]["SQ2"]
        assert [h["corpus_id"] for h in hits] == ["202", "201"]
        assert hits[0]["paths"] == ["s2_search"]
        assert hits[0]["abstract"] == "Abs 2." and hits[1]["abstract"] is None
        assert hits[0]["sections"] == [] == hits[1]["sections"]  # Semantic Scholar: abstract only
    else:
        assert "SQ2" not in update["api_hits"]


def test_routers():
    assert route_after_parse({}, use_kg=True) == "kg_search"
    assert route_after_parse({}, use_kg=False) == "api_search"
    assert route_after_grade({"low_sqs": ["SQ1"]}) == "api_search"
    assert route_after_grade({"low_sqs": []}) == "enrich"


def test_enrich_resolves_batch_title_and_arxiv_and_drops_unresolved(caplog):
    doi_hit = {**kg_hit("doi:10.1000/MixedCase", is_paper=False), "doi": "10.1000/MixedCase", "paths": ["cites<-s2:1"]}
    arxiv_hit = {**kg_hit("arxiv:2101.00001v2", is_paper=False), "arxiv_id": "2101.00001v2", "paths": ["cites<-s2:1"]}
    title_match = {**kg_hit("t:match", is_paper=False), "title": "My Paper: A Study"}
    title_mismatch = {**kg_hit("t:mismatch", is_paper=False), "title": "Some Paper"}
    title_none = {**kg_hit("t:none", is_paper=False), "title": "Author A, Author B"}

    s2 = FakeS2(
        batch_map={
            "DOI:10.1000/mixedcase": s2_hit("501", "DOI abstract."),
            "ARXIV:2101.00001": {**s2_hit("502", None), "arxiv_id": "2101.00001"},
        },
        match_map={
            "My Paper: A Study": {**s2_hit("503", "Title match abstract."), "title": "my paper a study"},
            "Some Paper": s2_hit("504", "Wrong paper."),
        },
    )
    arxiv = FakeArxiv({"2101.00001": "Fetched from arXiv."})

    with caplog.at_level(logging.INFO):
        update = enrich_node(
            {
                "kg_hits": {"SQ1": [doi_hit, arxiv_hit, title_match, title_mismatch, title_none]},
                "tool_calls": 2,
            },
            s2,
            arxiv,
        )

    assert s2.batch_calls == [["DOI:10.1000/mixedcase", "ARXIV:2101.00001"]]
    assert s2.match_calls == ["My Paper: A Study", "Some Paper", "Author A, Author B"]
    assert arxiv.calls == [["2101.00001"]]
    kept = update["kg_hits"]["SQ1"]
    assert [h["corpus_id"] for h in kept] == ["501", "502", "503"]
    assert kept[0]["paths"] == ["cites<-s2:1"]
    assert kept[1]["abstract"] == "Fetched from arXiv."
    assert update["tool_calls"] == 2 + 1 + 3 + 1
    assert any("2" in rec.message for rec in caplog.records)


def test_enrich_caps_title_lookups_at_max():
    hits = [{**kg_hit(f"t:{i}", is_paper=False), "title": f"Paper {i}"} for i in range(MAX_TITLE_LOOKUPS + 3)]
    s2 = FakeS2()

    update = enrich_node({"kg_hits": {"SQ1": hits}, "tool_calls": 0}, s2, FakeArxiv())

    assert len(s2.match_calls) == MAX_TITLE_LOOKUPS
    assert update["kg_hits"]["SQ1"] == []


def test_format_rrf_merges_dedupes_and_sorts():
    sec20 = [PaperSection(heading="Abstract", text="KG abs 20.", start=0, end=10),
             PaperSection(heading="Methods", text="Chunk 20.", start=12, end=21)]

    update = format_node({
        "sub_questions": [SubQuestion(sq_id="SQ1", text="Q1?"), SubQuestion(sq_id="SQ2", text="Q2?")],
        "kg_hits": {
            "SQ1": [
                {**kg_hit("s2:10"), "paths": ["paper_ft"]},
                {**kg_hit("s2:20"), "abstract": "KG abs 20.", "paths": ["cites<-s2:1"], "sections": sec20},
            ],
            "SQ2": [
                {**kg_hit("s2:20"), "abstract": "KG abs 20.", "paths": ["paper_ft"], "sections": sec20},
            ],
        },
        "api_hits": {
            "SQ2": [
                {**s2_hit("20", "S2 abs 20."), "paths": ["s2_search"], "sections": []},
                {**s2_hit("05", "Abs 05."), "paths": ["s2_search"], "sections": []},
            ],
        },
    })

    cands = update["candidates"]
    assert [c.corpus_id for c in cands] == ["20", "10", "05"]
    c20 = cands[0]
    assert isinstance(c20, CandidatePaper)
    assert c20.score == pytest.approx(1 / (RRF_K + 2) + 2 / (RRF_K + 1))
    assert c20.sq_ids == ["SQ2", "SQ1"]
    assert c20.paths == ["cites<-s2:1", "paper_ft", "s2_search"]
    assert c20.sections == sec20                 # full text from the KG copy
    assert c20.abstract == "KG abs 20."          # first non-empty abstract
    c05 = cands[2]
    assert c05.abstract == "Abs 05." and c05.sections == []   # API-only paper: abstract only


def test_format_tie_breaks_by_corpus_id():
    cands = format_node({
        "sub_questions": [SubQuestion(sq_id="SQ1", text="Q1?"), SubQuestion(sq_id="SQ2", text="Q2?")],
        "kg_hits": {"SQ1": [kg_hit("s2:10")], "SQ2": [kg_hit("s2:05")]},
        "api_hits": {},
    })["candidates"]

    assert [c.corpus_id for c in cands] == ["05", "10"]


def test_format_collapses_same_title_into_one_evidence_complete_candidate():
    shared = "Hallucination Mitigation in Language Models"
    sections = [PaperSection(heading="Methods", text="Chunk.", start=0, end=6)]
    # The same work under two corpus ids: the SQ1 copy ranks first (the higher score),
    # the published copy found for SQ2 carries the abstract and the full text.
    retained = hit_titled("s2:1", shared)
    published = hit_titled(
        "s2:2", shared, abstract="Published abstract.", sections=sections,
        paths=("s2_search", "paper_ft"),
    )
    top = hit_titled("s2:50", "A Top Work")
    low = hit_titled("s2:60", "A Low Work")

    cands = format_node({
        "sub_questions": [SubQuestion(sq_id=sid, text=f"{sid}?") for sid in ("SQ1", "SQ2", "SQ3")],
        "kg_hits": {"SQ1": [retained, top], "SQ2": [top, published], "SQ3": [top, low]},
    })["candidates"]

    assert [c.corpus_id for c in cands] == ["50", "1", "60"]   # -score, then corpus id
    merged = cands[1]
    higher = 1 / (RRF_K + 1)
    assert merged.score == pytest.approx(higher)
    assert merged.score != pytest.approx(higher + 1 / (RRF_K + 2))   # max, not sum
    assert merged.sq_ids == ["SQ1", "SQ2"]                          # retained copy's id first
    assert merged.paths == ["paper_ft", "s2_search"]                # union, no repeats
    assert merged.abstract == "Published abstract."                 # first non-empty
    assert merged.sections == sections


def test_format_collapses_titles_differing_only_by_case_and_punctuation():
    cands = format_node({
        "sub_questions": [SubQuestion(sq_id="SQ1", text="Q1?")],
        "kg_hits": {"SQ1": [
            hit_titled("s2:1", "Sharing a Title: A Study"),
            hit_titled("s2:2", "sharing  a title - a study"),
        ]},
    })["candidates"]

    assert [c.corpus_id for c in cands] == ["1"]
    assert cands[0].score == pytest.approx(1 / (RRF_K + 1))


def test_format_keeps_different_titles_apart():
    cands = format_node({
        "sub_questions": [SubQuestion(sq_id="SQ1", text="Q1?")],
        "kg_hits": {"SQ1": [
            hit_titled("s2:1", "Mitigation via Verification"),
            hit_titled("s2:2", "Mitigation via Fine-tuning"),
        ]},
    })["candidates"]

    assert [c.corpus_id for c in cands] == ["1", "2"]

    # Two untitled candidates share no key to match on, so neither is absorbed.
    untitled = format_node({
        "sub_questions": [SubQuestion(sq_id="SQ1", text="Q1?")],
        "kg_hits": {"SQ1": [hit_titled("s2:1", ""), hit_titled("s2:2", "")]},
    })["candidates"]

    assert [c.corpus_id for c in untitled] == ["1", "2"]


def test_end_to_end_kg_covered_and_dropped_hit_paths():
    sqs = [SubQuestion(sq_id="SQ1", text="Q1?"), SubQuestion(sq_id="SQ2", text="Q2?")]
    llm = FakeLLM(
        (ParsedQuery(items=[
            ParsedItem(sq_id="SQ1", keywords="kw1"),
            ParsedItem(sq_id="SQ2", keywords="kw2"),
        ]), 10, 5),
        (GradeResult(relevant=["P1", "P2"]), 8, 2),   # SQ1 covered (2 >= min_relevant=2); P3 dropped
        (GradeResult(relevant=[]), 6, 1),             # SQ2 low -> triggers API search
    )
    kg = FakeKG(papers=[paper("s2:1", 3.0), paper("s2:2", 2.0), paper("s2:3", 1.0)],
                text={f"s2:{i}": [{"heading": "Intro", "text": f"Body {i}.", "start": 0, "end": 7}]
                      for i in (1, 2, 3)})
    s2 = FakeS2({"kw2": [s2_hit("3", "From S2.")]})
    arxiv = FakeArxiv()

    node = make_kg_node(build_kg_graph(llm, kg, s2, arxiv, use_kg=True, top_k=3, min_relevant=2))
    out = node({"query": "Main query?", "sub_questions": sqs})

    assert set(out) == {"candidates", "budget_used"}
    assert s2.calls == [("kw2", 3)]
    by_id = {c.corpus_id: c for c in out["candidates"]}
    assert isinstance(by_id["1"], CandidatePaper)
    assert by_id["1"].sections[0].text == "Body 1."
    assert by_id["3"].paths == ["s2_search"]  # dropped KG path for SQ1 does not leak in
    assert by_id["3"].sections == []          # only the S2 copy survived: abstract only
    assert out["budget_used"]["tokens"] == 10 + 5 + 8 + 2 + 6 + 1
    assert out["budget_used"]["tool_calls"] > 1
    assert PARSE_INSTRUCTIONS and GRADE_INSTRUCTIONS


def test_end_to_end_non_kg_bypasses_kg_client():
    sqs = [SubQuestion(sq_id="SQ1", text="Q1?")]
    llm = FakeLLM((ParsedQuery(items=[ParsedItem(sq_id="SQ1", keywords="kw1")]), 10, 4))
    s2 = FakeS2({"kw1": [s2_hit("9", "S2 only.")]})

    node = make_kg_node(build_kg_graph(llm, None, s2, FakeArxiv(), use_kg=False, top_k=5))
    out = node({"query": "Main query?", "sub_questions": sqs})

    assert len(out["candidates"]) == 1
    assert out["candidates"][0].corpus_id == "9"
    assert out["candidates"][0].paths == ["s2_search"]
    assert out["budget_used"] == {"tokens": 14, "tool_calls": 1}


