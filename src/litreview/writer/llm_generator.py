"""The real generator: one structured-output LLM call, one retry on bad output.

make_llm_generator(llm) returns a function with the same signature as the
stub, so build_writer_graph(make_llm_generator(llm)) is the only change
needed to switch from the stub to a real model.

  draft mode  -> returns (LLMDraft, Usage)
  revise mode -> returns (LLMRevision, Usage)

Token usage from every attempt (including failed ones) is counted, because
all of it is spent from the shared per-query budget.
"""

import logging

from ..schemas import LLMDraft, LLMRevision, Usage
from ..state import WriterState
from .prompts import (
    REVISION_INSTRUCTIONS,
    WRITER_INSTRUCTIONS,
    build_retry_message,
    build_revision_message,
    build_user_message,
)

log = logging.getLogger(__name__)

WRITER_ERROR_PREFIX = "WRITER_ERROR:"


def _usage_from(raw_message) -> Usage:
    meta = getattr(raw_message, "usage_metadata", None) or {}
    return Usage(
        input_tokens=int(meta.get("input_tokens", 0) or 0),
        output_tokens=int(meta.get("output_tokens", 0) or 0),
    )


def _invoke_structured(structured, messages, max_attempts: int):
    """Returns (parsed or None, Usage, last_error)."""
    total = Usage()
    last_error = "unknown error"
    for attempt in range(1, max_attempts + 1):
        result = structured.invoke(messages)
        used = _usage_from(result.get("raw"))
        total.input_tokens += used.input_tokens
        total.output_tokens += used.output_tokens
        parsed = result.get("parsed")
        if parsed is not None and result.get("parsing_error") is None:
            return parsed, total, None
        last_error = str(result.get("parsing_error") or "no parsed output")
        log.warning("Writer attempt %d failed to parse: %s", attempt, last_error)
        messages = messages + [("human", build_retry_message(last_error))]
    return None, total, last_error


def make_llm_generator(llm, max_attempts: int = 2):
    """llm: any LangChain chat model (see litreview.llm.get_chat_model)."""
    draft_llm = llm.with_structured_output(LLMDraft, include_raw=True)
    revise_llm = llm.with_structured_output(LLMRevision, include_raw=True)

    def generator(state: WriterState):
        if state.get("mode") == "revise":
            messages = [
                ("system", WRITER_INSTRUCTIONS + "\n" + REVISION_INSTRUCTIONS),
                ("human", build_revision_message(
                    state["query"], state["sub_questions"], state["packed"],
                    state["prior_draft"], state["check_report"], state["flagged_ids"],
                )),
            ]
            parsed, usage, err = _invoke_structured(revise_llm, messages, max_attempts)
            if parsed is None:
                # Keep the old draft: every flagged claim ends up 'unrevised'.
                parsed = LLMRevision(revisions=[], gaps=[f"{WRITER_ERROR_PREFIX} {err[:300]}"])
            return parsed, usage

        messages = [
            ("system", WRITER_INSTRUCTIONS),
            ("human", build_user_message(
                state["query"], state["sub_questions"], state["packed"]
            )),
        ]
        parsed, usage, err = _invoke_structured(draft_llm, messages, max_attempts)
        if parsed is None:
            # Empty draft: the run continues and the failure is visible in the output.
            parsed = LLMDraft(sections=[], gaps=[f"{WRITER_ERROR_PREFIX} {err[:300]}"])
        return parsed, usage

    return generator
