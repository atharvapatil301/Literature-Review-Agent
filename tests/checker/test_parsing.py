import pytest

from litreview.checker.verifier import JudgeParseError, LLMVerifier, content_to_text, parse_judge_output
from tests.checker.fakes import FakeLLM


@pytest.mark.parametrize(
    "raw, label",
    [
        ('{"label": "supported", "rationale": "ok"}', "supported"),
        ('```json\n{"label": "partial", "rationale": "too broad"}\n```', "partial"),
        ('```\n{"label": "unsupported", "rationale": "x"}\n```', "unsupported"),
        ('{"label": "SUPPORTED", "rationale": "ok"}', "supported"),
        ('{"Label": "Partial.", "Rationale": "ok"}', "partial"),
        ('Here is my verdict:\n{"label": "unsupported", "rationale": "off-topic"}\nThanks!', "unsupported"),
        ('{"label": "partially supported", "rationale": "x"}', "partial"),
        ('{"label": "not supported", "rationale": "x"}', "unsupported"),
        ("label: Partial\nrationale: overgeneralises", "partial"),
        ('[{"label": "supported", "rationale": "list-wrapped"}]', "supported"),
    ],
)
def test_parse_variants(raw, label):
    assert parse_judge_output(raw)[0] == label


def test_unsupported_not_confused_with_supported():
    assert parse_judge_output('{"label": "Unsupported"}')[0] == "unsupported"


def test_rationale_extracted():
    assert parse_judge_output('{"label": "partial", "rationale": " dropped hedge "}') == ("partial", "dropped hedge")


def test_gemini_list_of_parts():
    content = [{"type": "text", "text": '```json\n{"label": "supp'}, {"type": "text", "text": 'orted", "rationale": "r"}\n```'}]
    assert content_to_text(content).startswith("```json")
    assert parse_judge_output(content) == ("supported", "r")


def test_list_of_strings_and_non_text_parts():
    content = ['{"label": ', {"type": "thinking", "thinking": "hmm"}, '"partial"}']
    assert parse_judge_output(content)[0] == "partial"


@pytest.mark.parametrize("raw", ["", "I think it is fine.", '{"label": "maybe"}', "{not json", None, []])
def test_unparseable_raises(raw):
    with pytest.raises(JudgeParseError):
        parse_judge_output(raw)


def test_retry_once_then_succeeds():
    llm = FakeLLM(["garbage", '{"label": "supported", "rationale": "ok"}'])
    v = LLMVerifier(llm).verify("claim", ["span"])
    assert (v.label, v.judge_error) == ("supported", False)
    assert len(llm.calls) == 2
    # retry includes the bad output and a corrective instruction
    assert "could not be parsed" in llm.calls[1][-1].content
    # usage summed over both attempts
    assert (v.usage.input_tokens, v.usage.output_tokens) == (200, 40)


def test_retry_exhausted_sets_judge_error():
    llm = FakeLLM(["garbage", "still garbage"])
    v = LLMVerifier(llm).verify("claim", ["span"])
    assert v.label == "unsupported" and v.judge_error is True
    assert len(llm.calls) == 2


def test_missing_usage_metadata_is_zero():
    llm = FakeLLM(['{"label": "supported"}'], usage={})
    v = LLMVerifier(llm).verify("claim", ["span"])
    assert v.usage.input_tokens == 0 and v.usage.output_tokens == 0


def test_prompt_numbers_spans_and_forbids_outside_knowledge():
    llm = FakeLLM(['{"label": "supported"}'])
    LLMVerifier(llm).verify("the claim", ["span one", "span two"])
    system, human = llm.calls[0]
    assert "ONLY the evidence" in system.content
    assert "[1] span one" in human.content and "[2] span two" in human.content


def test_verify_citation_tool_signature_hides_corpus_id():
    from litreview.checker.verifier import make_verify_citation

    llm = FakeLLM(['{"label": "Partial", "rationale": "r"}'])
    out = make_verify_citation(LLMVerifier(llm))("claim", "258865710", "span")
    assert out["label"] == "partial" and out["usage"]["input_tokens"] == 100
    assert "258865710" not in llm.calls[0][1].content


def test_think_blocks_are_stripped():
    raw = '<think>maybe {"label": "unsupported"}?</think>{"rationale": "ok", "label": "supported"}'
    assert parse_judge_output(raw)[0] == "supported"


def test_default_prompt_is_v2_rationale_first():
    from litreview.checker.verifier import DEFAULT_PROMPT, PROMPTS

    assert DEFAULT_PROMPT == "v2" and '{"rationale"' in PROMPTS["v2"]


def test_latency_recorded():
    llm = FakeLLM(['{"label": "supported"}'])
    v = LLMVerifier(llm).verify("c", ["s"])
    assert v.usage.latency_s >= 0.0
