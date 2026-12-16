"""Offline tests for the single-agent arm: prompt, session, tools, runner.

The runner tests drive the real tools with a scripted agent (fakes.ScriptedAgent);
the last two tests run LangGraph's real create_react_agent with a fake chat model.
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from litreview.checker import OverlapVerifier
from litreview.schemas import LLMClaim, LLMDraft, LLMSection, Passage
from litreview.single import (
    ROLE_INSTRUCTIONS, ResearchSession, SingleAgentRunner, build_react_agent, build_system_prompt,
    make_tools, render_transcript, run_agent_loop,
)
from litreview.single.agent import stopped_for_steps
from litreview.single.session import UnknownSubQuestion
from litreview.writer.llm_generator import WRITER_ERROR_PREFIX
from tests.kg.test_graph import FakeKG, paper
from tests.single.fakes import (
    FakeArxiv, FakeFinalLLM, FakeS2, ai, fake_retriever, scripted,
)

SQ_TEXT = "How does retrieval grounding reduce unsupported statements?"
CLAIM = "Retrieval-augmented generation lowers the rate of unsupported statements."


def tools_for(session, **kwargs):
    kwargs.setdefault("s2", FakeS2())
    return {t.name: t for t in make_tools(session, arxiv=FakeArxiv(), verifier=OverlapVerifier(),
                                          retriever=fake_retriever(), **kwargs)}


# ---------------------------------------------------------------- prompt

@pytest.mark.parametrize("use_kg", [True, False])
def test_prompt_contains_every_role_verbatim(use_kg):
    prompt = build_system_prompt(use_kg)
    for name, text in ROLE_INSTRUCTIONS.items():
        assert text.strip() in prompt, name


def test_prompts_differ_only_in_the_search_step():
    assert "search_kg" in build_system_prompt(True)
    assert "search_kg" not in build_system_prompt(False)


# ---------------------------------------------------------------- session

def test_sub_questions_by_text_or_id():
    s = ResearchSession("q", "q1")
    sq = s.sub_question(SQ_TEXT)
    assert sq.sq_id == "SQ1"
    assert s.sub_question(SQ_TEXT.upper()) is sq
    assert s.sub_question("sq 1") is sq
    assert s.sub_question("Another question?").sq_id == "SQ2"
    with pytest.raises(UnknownSubQuestion):
        s.sub_question("SQ7")


def test_passages_keep_their_evidence_id_and_gain_sub_questions():
    s = ResearchSession("q", "q1")
    s.sub_question("a"), s.sub_question("b"), s.sub_question("c")
    p = Passage(corpus_id="1", title="T", section="Intro", text="x", offsets=(0, 1))
    first = s.add_passages([p], "SQ1")[0]
    again = s.add_passages([p.model_copy()], "SQ2")[0]
    assert first.eid == again.eid == "E1"
    assert again.sq_ids == ["SQ1", "SQ2"]
    assert s.packed_evidence().gaps == ["SQ3"]


# ---------------------------------------------------------------- tools, non-KG arm

def test_non_kg_tools_have_no_kg_search():
    assert sorted(tools_for(ResearchSession("q", "q1"))) == [
        "get_evidence", "search_semantic_scholar", "verify_citation"]


def test_search_applies_the_date_filter():
    s = ResearchSession("q", "q1", insertion_date="2025-05")
    out = tools_for(s)["search_semantic_scholar"].invoke({"sub_question": SQ_TEXT, "keywords": "grounding"})
    assert "corpus_id 101" in out and "corpus_id 102" in out and "corpus_id 103" not in out
    assert "1 published after the benchmark cutoff" in out
    assert set(s.papers) == {"101", "102"}
    assert s.date_filter_counts == {"kept": 2, "dropped": 1, "unknown": 0}
    assert s.tool_calls == 1          # the S2 search; date lookups are not counted, as in the pipeline


def test_search_without_cutoff_skips_the_date_lookup():
    s2 = FakeS2()
    s = ResearchSession("q", "q1")
    tools_for(s, s2=s2)["search_semantic_scholar"].invoke({"sub_question": SQ_TEXT, "keywords": "x"})
    assert set(s.papers) == {"101", "102", "103"}
    assert not [c for c in s2.calls if c[0] == "dates"]


def test_a_failed_search_says_so_instead_of_no_results():
    s = ResearchSession("q", "q1")
    out = tools_for(s, s2=FakeS2(fail_search=True))["search_semantic_scholar"].invoke(
        {"sub_question": SQ_TEXT, "keywords": "x"})
    assert "did not answer this search" in out and "Do not retry" in out
    assert s.failed_searches == 1 and not s.papers


def test_get_evidence_before_searching_explains_what_to_do():
    s = ResearchSession("q", "q1")
    out = tools_for(s)["get_evidence"].invoke({"sub_question": SQ_TEXT})
    assert out.startswith("No papers to read")


def test_get_evidence_returns_cited_passages():
    s = ResearchSession("q", "q1")
    tools = tools_for(s)
    tools["search_semantic_scholar"].invoke({"sub_question": SQ_TEXT, "keywords": "x"})
    out = tools["get_evidence"].invoke({"sub_question": "SQ1", "corpus_ids": ["101", "999"]})
    assert out.count("[E") == 1 and "[E1] Paper 101 | Abstract" in out
    assert "skipped: 999" in out
    assert s.spans["E1"].corpus_id == "101" and s.spans["E1"].sq_ids == ["SQ1"]
    assert s.tool_calls == 2


def test_verify_citation_uses_the_checker():
    s = ResearchSession("q", "q1")
    tools = tools_for(s)
    tools["search_semantic_scholar"].invoke({"sub_question": SQ_TEXT, "keywords": "x"})
    tools["get_evidence"].invoke({"sub_question": "SQ1", "corpus_ids": ["101"]})
    out = tools["verify_citation"].invoke({"claim": CLAIM, "evidence_ids": ["e1", "E8"]})
    assert out.startswith("supported (per citation: E1=supported)")
    assert "Unknown IDs ignored: E8" in out
    assert s.judge_calls == 1
    bad = tools["verify_citation"].invoke({"claim": CLAIM, "evidence_ids": ["E8"]})
    assert bad.startswith("unsupported: none of these evidence IDs exist")


# ---------------------------------------------------------------- tools, KG arm

def test_kg_arm_needs_a_graph():
    with pytest.raises(ValueError):
        make_tools(ResearchSession("q", "q1"), s2=FakeS2(), arxiv=FakeArxiv(),
                   verifier=OverlapVerifier(), use_kg=True)


def test_search_kg_runs_the_kg_agents_search():
    kg = FakeKG(papers=[paper("s2:201", 3.0)],
                text={"s2:201": [{"heading": "Intro", "text": "Full text.", "start": 0, "end": 10}]})
    s = ResearchSession("q", "q1")
    tools = tools_for(s, kg=kg, use_kg=True)
    out = tools["search_kg"].invoke({"sub_question": SQ_TEXT, "keywords": "grounding", "entities": []})
    assert "[corpus_id 201] Paper s2:201 (full text available)" in out
    assert s.papers["201"].sections[0].text == "Full text."
    assert s.tool_calls == 6          # paper seeds + 4 expansions + one sections query
    assert kg.calls[0] == ("paper_seeds", "grounding")


# ---------------------------------------------------------------- runner

SCRIPT = [
    ("call", "search_semantic_scholar", {"sub_question": SQ_TEXT, "keywords": "grounding"}),
    ("call", "get_evidence", {"sub_question": "SQ1", "corpus_ids": ["101"]}),
    ("call", "verify_citation", {"claim": CLAIM, "evidence_ids": ["E1"]}),
    ("say", f"Grounding\n{CLAIM} [E1]"),
]
FINAL = LLMDraft(sections=[LLMSection(title="Grounding", sq_ids=["SQ1"], claims=[
    LLMClaim(text=CLAIM, type="claim", evidence_ids=["E1", "E9"])])])


def runner(script, final_llm, seen=None, **kwargs):
    return SingleAgentRunner(final_llm, s2=FakeS2(), arxiv=FakeArxiv(), verifier=OverlapVerifier(),
                             retriever=fake_retriever(), agent_factory=scripted(script, seen), **kwargs)


def test_runner_produces_a_validated_draft_and_the_budget():
    seen, llm = {}, FakeFinalLLM(FINAL)
    result = runner(SCRIPT, llm, seen).run("Q?", "case_1")

    claim = result.draft.all_claims()[0]
    assert claim.evidence_ids == ["E1"]                                  # E9 never existed
    assert result.draft.validation.dropped_ids[0].evidence_id == "E9"
    assert result.draft.evidence["E1"].corpus_id == "101"
    assert result.draft.revision == 0
    # 4 agent turns x 110 tokens + final call 600 + overlap judge 0
    assert result.budget_used == {"tokens": 1040, "tool_calls": 3}
    assert result.trace["tool_calls_by_name"] == {
        "search_semantic_scholar": 1, "get_evidence": 1, "verify_citation": 1}
    assert result.trace["hit_recursion_limit"] is False
    assert [c.corpus_id for c in result.candidates] == ["101", "102", "103"]
    assert "search_kg" not in seen["tools"] and "search_kg" not in seen["prompt"]

    system, user = llm.calls[0]
    assert system.content == seen["prompt"]
    assert "[get_evidence result]" in user.content and f"{CLAIM} [E1]" in user.content
    assert "E1 (Paper 101)" in user.content and "SQ1 (" in user.content


def test_runner_answers_from_partial_work_at_the_step_limit():
    final = LLMDraft(sections=[], gaps=["SQ1: not read."])
    result = runner(SCRIPT[:1] + [("limit",)], FakeFinalLLM(final)).run("Q?", "case_1")
    assert result.trace["hit_recursion_limit"] is True
    assert result.trace["tool_calls_by_name"] == {"search_semantic_scholar": 1}
    assert len(result.candidates) == 3


def test_runner_keeps_going_when_the_final_answer_does_not_parse():
    result = runner(SCRIPT, FakeFinalLLM(None, None)).run("Q?", "case_1")
    assert result.draft.sections == []
    assert result.draft.gaps[0].startswith(WRITER_ERROR_PREFIX)
    assert result.trace["tokens"]["final_answer"] == 1200            # both attempts counted


def test_metrics_check_judges_the_final_answer():
    r = runner(SCRIPT, FakeFinalLLM(FINAL))
    report = r.check(r.run("Q?", "case_1").draft)
    assert [c.label for c in report.check_results] == ["supported"]


def test_transcript_shows_calls_and_truncates_long_results():
    messages = [HumanMessage("q"), AIMessage(content="thinking", tool_calls=[
        {"name": "get_evidence", "args": {"sub_question": "SQ1"}, "id": "c1"}]),
        ToolMessage(content="x" * 50, tool_call_id="c1", name="get_evidence")]
    text = render_transcript(messages, max_tool_chars=10)
    assert "[you]\nthinking" in text
    assert "[you called get_evidence] {'sub_question': 'SQ1'}" in text
    assert "xxxxxxxxxx ... [truncated]" in text


# ---------------------------------------------------------------- the real ReAct agent

def _tool_model(responses):
    fake = pytest.importorskip("langchain_core.language_models.fake_chat_models")

    class ToolModel(fake.FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    return ToolModel(responses=responses)


def test_create_react_agent_calls_the_tools():
    model = _tool_model([
        ai(tool_calls=[{"name": "search_semantic_scholar", "id": "c1",
                        "args": {"sub_question": SQ_TEXT, "keywords": "grounding"}}]),
        ai(tool_calls=[{"name": "get_evidence", "id": "c2",
                        "args": {"sub_question": "SQ1", "corpus_ids": ["101"]}}]),
        ai(f"{CLAIM} [E1]"),
    ])
    session = ResearchSession("Q?", "case_1")
    tools = list(tools_for(session).values())
    messages, hit_limit = run_agent_loop(build_react_agent(model, tools, build_system_prompt(False)),
                                         "Q?", recursion_limit=20)
    assert not hit_limit
    assert "E1" in session.spans
    assert isinstance(messages[-1], AIMessage) and "[E1]" in messages[-1].content


def test_create_react_agent_keeps_its_messages_at_the_step_limit():
    # One new message object per turn. Given the same object twice, LangGraph replaces
    # the earlier message (same id) instead of appending, and the loop ends early.
    model = _tool_model([
        ai(tool_calls=[{"name": "search_semantic_scholar", "id": f"c{i}",
                        "args": {"sub_question": SQ_TEXT, "keywords": "x"}}])
        for i in range(5)
    ])
    session = ResearchSession("Q?", "case_1")
    agent = build_react_agent(model, list(tools_for(session).values()), build_system_prompt(False))
    messages, hit_limit = run_agent_loop(agent, "Q?", recursion_limit=4)
    assert hit_limit
    assert any(isinstance(m, ToolMessage) for m in messages)
    assert not stopped_for_steps(messages[-1])        # the stop message is not kept as an answer
    assert set(session.papers) == {"101", "102", "103"}


def test_the_prebuilt_stop_message_counts_as_the_step_limit():
    class Agent:
        def stream(self, inputs, config=None, stream_mode="values"):
            yield {"messages": [*inputs["messages"], ToolMessage(content="r", tool_call_id="c1", name="t"),
                                AIMessage(content="Sorry, need more steps to process this request.")]}

    messages, hit_limit = run_agent_loop(Agent(), "Q?", recursion_limit=10)
    assert hit_limit
    assert isinstance(messages[-1], ToolMessage)
