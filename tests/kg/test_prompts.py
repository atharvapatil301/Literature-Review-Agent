import pytest
from pydantic import ValidationError

from litreview.kg.prompts import GradeResult, build_grade_message, build_parse_message
from litreview.schemas import SubQuestion


def test_parse_message_preserves_planner_order():
    query = "How do we evaluate retrieval systems?"
    questions = [
        SubQuestion(sq_id="SQ2", text="Which datasets measure recall?"),
        SubQuestion(sq_id="SQ1", text="How do rerankers affect precision?"),
    ]

    message = build_parse_message(query, questions)

    assert query in message
    parts = [part for sq in questions for part in (sq.sq_id, sq.text)]
    assert all(message.count(part) == 1 for part in parts)
    positions = [message.index(part) for part in parts]
    assert positions == sorted(positions)


def test_grade_message_keeps_only_evidence_for_each_local_id():
    question = SubQuestion(sq_id="SQ1", text="How do rerankers affect precision?")
    excerpt = "Reranking improved precision."
    hits = [
        {
            "work_id": "s2:903517",
            "title": "Ranking with Graphs",
            "abstract": excerpt + "Additional results follow.",
            "is_paper": True,
        },
        {
            "work_id": "doi:10.1000/external",
            "title": "A Cited Study",
            "abstract": "Unreleased abstract.",
            "is_paper": False,
        },
    ]

    message = build_grade_message(question, hits, abstract_chars=len(excerpt))

    assert question.text in message
    parts = ("P1", hits[0]["title"], excerpt, "P2", hits[1]["title"])
    positions = [message.index(part) for part in parts]
    assert positions == sorted(positions)
    assert excerpt + "A" not in message
    assert hits[1]["abstract"] not in message
    assert all(hit["work_id"] not in message for hit in hits)
    assert "903517" not in message


def test_grade_result_requires_an_explicit_verdict():
    assert GradeResult.model_validate({"relevant": []}).relevant == []
    with pytest.raises(ValidationError, match="relevant"):
        GradeResult.model_validate({})
