"""The real draft generator: one structured-output LLM call, one retry.

make_llm_generator(llm) returns a function with the same signature as the
stub, so build_writer_graph(make_llm_generator(llm)) is the only change
needed to switch from the stub to a real model.

Token usage from every attempt (including a failed one) is counted, because
all of it is spent from the shared per-query budget.
"""

import logging

from ..schemas import LLMDraft, Usage
from ..state import WriterState
from .prompts import WRITER_INSTRUCTIONS, build_retry_message, build_user_message

log = logging.getLogger(__name__)

WRITER_ERROR_PREFIX = "WRITER_ERROR:"


def _usage_from(raw_message) -> Usage:
    meta = getattr(raw_message, "usage_metadata", None) or {}
    return Usage(
        input_tokens=int(meta.get("input_tokens", 0) or 0),
        output_tokens=int(meta.get("output_tokens", 0) or 0),
    )


def make_llm_generator(llm, max_attempts: int = 2):
    """llm: any LangChain chat model (see litreview.llm.get_chat_model)."""
    structured = llm.with_structured_output(LLMDraft, include_raw=True)

    def generator(state: WriterState) -> tuple[LLMDraft, Usage]:
        if state.get("mode") == "revise":
            raise NotImplementedError("Revision mode is built in a later step.")

        messages = [
            ("system", WRITER_INSTRUCTIONS),
            ("human", build_user_message(
                state["query"], state["sub_questions"], state["packed"]
            )),
        ]
        total = Usage()
        last_error = "unknown error"

        for attempt in range(1, max_attempts + 1):
            result = structured.invoke(messages)
            used = _usage_from(result.get("raw"))
            total.input_tokens += used.input_tokens
            total.output_tokens += used.output_tokens

            parsed = result.get("parsed")
            if parsed is not None and result.get("parsing_error") is None:
                return parsed, total

            last_error = str(result.get("parsing_error") or "no parsed output")
            log.warning("Writer attempt %d failed to parse: %s", attempt, last_error)
            messages = messages + [("human", build_retry_message(last_error))]

        # Every attempt failed: return an empty draft so the run continues and
        # the failure is visible in the output instead of crashing the pipeline.
        return LLMDraft(
            sections=[], gaps=[f"{WRITER_ERROR_PREFIX} {last_error[:300]}"]
        ), total

    return generator
