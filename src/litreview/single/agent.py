"""The single-agent arm: one ReAct agent with every tool, then the Writer's output path.

    question -> ReAct agent (plan, search, read, write, verify, in one loop)
             -> final structured call (LLMDraft, the Writer's schema)
             -> validate_draft (the Writer's citation validator)
             -> Draft  (rendered by bench.py with to_sqa_json, as in the multi-agent arm)

Why a separate final call instead of create_react_agent's response_format: the
research log is passed as plain text, so no provider has to accept a tool-call
history it did not issue, a run cut off by the step limit still gets an answer,
and its tokens are counted like every other call.

Step limit: `recursion_limit` bounds the loop (each tool round is about two graph
steps). Tune it on SQA dev so mean tokens per question are close to the
multi-agent arms' (roadmap B3). Hitting the limit is logged, not an error. The
prebuilt agent usually stops itself just before the limit, replacing its last
tool call with STEP_LIMIT_TEXT; a GraphRecursionError is the fallback. Both count
as hitting the limit, and the stop message is dropped so the final call writes
the answer from the evidence instead of treating that line as the answer.
"""

import logging
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from ..checker.checker import CitationChecker
from ..checker.verifier import content_to_text
from ..reader.retrieval import DEFAULT_STRATEGY
from ..schemas import CandidatePaper, CheckReport, Draft, LLMDraft, Usage
from ..writer.llm_generator import WRITER_ERROR_PREFIX, _invoke_structured
from ..writer.validator import validate_draft
from .prompts import FINAL_ANSWER_INSTRUCTIONS, build_system_prompt
from .session import ResearchSession
from .tools import TOP_K, make_tools

log = logging.getLogger(__name__)

DEFAULT_RECURSION_LIMIT = 50   # placeholder until B3 tunes it for token parity
STEP_LIMIT_TEXT = "need more steps"   # in create_react_agent's stop message near the limit
TOOL_RESULT_CHARS = 4000       # per tool result in the final call's research log


def build_react_agent(llm, tools, system_prompt: str):
    """One ReAct agent (LangGraph's prebuilt create_react_agent).

    LangGraph 1.x marks create_react_agent deprecated in favour of
    langchain.agents.create_agent; it still works, so the warning is silenced.
    If it is ever removed, create_agent is used instead.
    """
    try:
        from langgraph.prebuilt import create_react_agent
    except ImportError:  # pragma: no cover - only after LangGraph removes it
        from langchain.agents import create_agent
        return create_agent(llm, tools=tools, system_prompt=system_prompt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return create_react_agent(llm, tools, prompt=system_prompt)


def stopped_for_steps(message) -> bool:
    """True for the message create_react_agent ends with when it runs out of steps."""
    return (isinstance(message, AIMessage) and not message.tool_calls
            and STEP_LIMIT_TEXT in content_to_text(message.content).lower())


def run_agent_loop(agent, query: str, recursion_limit: int) -> tuple[list, bool]:
    """Run the agent; return (messages, hit_limit). On the step limit, keep what it did."""
    from langgraph.errors import GraphRecursionError

    inputs = {"messages": [HumanMessage(content=f"Research question:\n{query}")]}
    last: dict = {}
    hit_limit = False
    try:
        for state in agent.stream(inputs, config={"recursion_limit": recursion_limit},
                                  stream_mode="values"):
            last = state
    except GraphRecursionError:
        hit_limit = True
    messages = list(last.get("messages") or inputs["messages"])
    if messages and stopped_for_steps(messages[-1]):
        hit_limit = True
        messages = messages[:-1]
    if hit_limit:
        log.warning("Single agent hit recursion_limit=%d; answering from what it found", recursion_limit)
    return messages, hit_limit


def agent_usage(messages: list) -> Usage:
    usage = Usage()
    for m in messages:
        meta = getattr(m, "usage_metadata", None) or {}
        if isinstance(m, AIMessage) and meta:
            usage.input_tokens += int(meta.get("input_tokens") or 0)
            usage.output_tokens += int(meta.get("output_tokens") or 0)
    return usage


def tool_call_counts(messages: list) -> dict[str, int]:
    counts: dict[str, int] = {}
    for m in messages:
        for call in getattr(m, "tool_calls", None) or []:
            counts[call["name"]] = counts.get(call["name"], 0) + 1
    return counts


def render_transcript(messages: list, max_tool_chars: int = TOOL_RESULT_CHARS) -> str:
    """The agent's run as plain text: its reasoning, tool calls and tool results."""
    lines = []
    for m in messages:
        if isinstance(m, HumanMessage):
            lines.append(f"[user]\n{content_to_text(m.content)}")
        elif isinstance(m, AIMessage):
            text = content_to_text(m.content).strip()
            if text:
                lines.append(f"[you]\n{text}")
            for call in m.tool_calls or []:
                lines.append(f"[you called {call['name']}] {call.get('args')}")
        elif isinstance(m, ToolMessage):
            text = content_to_text(m.content)
            if len(text) > max_tool_chars:
                text = text[:max_tool_chars] + " ... [truncated]"
            lines.append(f"[{m.name or 'tool'} result]\n{text}")
    return "\n\n".join(lines)


def final_answer_message(session: ResearchSession) -> str:
    sq_ids = ", ".join(f"{sq.sq_id} ({sq.text})" for sq in session.sub_questions) or "SQ0 (the whole question)"
    eids = ", ".join(f"{s.eid} ({s.title})" for s in session.spans.values()) or "none"
    return FINAL_ANSWER_INSTRUCTIONS.format(sq_ids=sq_ids, eids=eids)


@dataclass
class SingleAgentResult:
    draft: Draft
    candidates: list[CandidatePaper]
    budget_used: dict
    date_filter_counts: dict
    trace: dict = field(default_factory=dict)
    messages: list = field(default_factory=list)


class SingleAgentRunner:
    """Answers one question per `run` call. Clients are shared across calls.

    llm       the backbone (get_chat_model()), used by the agent and the final call
    verifier  the checker's judge (LLMVerifier(get_judge_model())), behind verify_citation
              and behind `check`, the metrics-only check of the final answer
    kg        Neo4jKG for the KG arm (use_kg=True), else None
    """

    def __init__(
        self,
        llm,
        *,
        s2,
        arxiv,
        verifier,
        kg=None,
        use_kg: bool = False,
        retriever=None,
        strategy: str = DEFAULT_STRATEGY,
        recursion_limit: int = DEFAULT_RECURSION_LIMIT,
        top_k: int = TOP_K,
        max_final_attempts: int = 2,
        agent_factory: Callable[[Any, list, str], Any] = build_react_agent,
    ):
        if use_kg and kg is None:
            raise ValueError("The KG arm (use_kg=True) needs a knowledge-graph client.")
        self.llm, self.s2, self.arxiv, self.verifier = llm, s2, arxiv, verifier
        self.kg, self.use_kg, self.retriever, self.strategy = kg, use_kg, retriever, strategy
        self.recursion_limit, self.top_k = recursion_limit, top_k
        self.max_final_attempts = max_final_attempts
        self.agent_factory = agent_factory
        self.system_prompt = build_system_prompt(use_kg)

    def run(self, query: str, query_id: str, insertion_date: Optional[str] = None) -> SingleAgentResult:
        start = time.perf_counter()
        session = ResearchSession(query, query_id, insertion_date)
        tools = make_tools(session, s2=self.s2, arxiv=self.arxiv, verifier=self.verifier,
                           kg=self.kg, use_kg=self.use_kg, retriever=self.retriever,
                           strategy=self.strategy, top_k=self.top_k)
        agent = self.agent_factory(self.llm, tools, self.system_prompt)
        messages, hit_limit = run_agent_loop(agent, query, self.recursion_limit)
        loop_usage = agent_usage(messages)

        llm_draft, final_usage = self._final_answer(query, messages, session)
        final_usage.latency_s = round(time.perf_counter() - start, 3)
        draft = validate_draft(llm_draft, session.packed_evidence(), query_id=query_id, revision=0,
                               usage=final_usage, sub_questions=session.sub_questions or None)

        tokens = loop_usage.total_tokens + final_usage.total_tokens + session.judge_usage.total_tokens
        trace = {
            "arm": "single_kg" if self.use_kg else "single_nokg",
            "recursion_limit": self.recursion_limit,
            "hit_recursion_limit": hit_limit,
            "agent_turns": sum(isinstance(m, AIMessage) for m in messages),
            "tool_calls_by_name": tool_call_counts(messages),
            "sub_questions": [sq.model_dump() for sq in session.sub_questions],
            "evidence_ids": len(session.spans),
            "failed_searches": session.failed_searches,
            "tokens": {"agent": loop_usage.total_tokens, "final_answer": final_usage.total_tokens,
                       "verify_citation": session.judge_usage.total_tokens},
            "latency_s": final_usage.latency_s,
        }
        return SingleAgentResult(
            draft=draft,
            candidates=session.candidates(),
            budget_used={"tokens": tokens, "tool_calls": session.tool_calls},
            date_filter_counts=dict(session.date_filter_counts),
            trace=trace,
            messages=messages,
        )

    def _final_answer(self, query: str, messages: list, session: ResearchSession) -> tuple[LLMDraft, Usage]:
        log_text = render_transcript(messages[1:])   # messages[0] is the question itself
        prompt = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=f"Research question:\n{query}\n\nResearch log:\n{log_text}\n\n"
                                 f"{final_answer_message(session)}"),
        ]
        structured = self.llm.with_structured_output(LLMDraft, include_raw=True)
        parsed, usage, err = _invoke_structured(structured, prompt, self.max_final_attempts)
        if parsed is None:
            parsed = LLMDraft(sections=[], gaps=[f"{WRITER_ERROR_PREFIX} {(err or '')[:300]}"])
        return parsed, usage

    def check(self, draft: Draft) -> CheckReport:
        """The checker on the final answer, for the faithfulness metrics only.

        It does not change the answer and is not part of the arm's budget: the
        agent already checked its own claims with verify_citation.
        """
        return CitationChecker(self.verifier).check(draft)
