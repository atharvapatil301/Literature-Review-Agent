"""Citation judges.

* :class:`LLMVerifier` -- the real judge (any LangChain chat model).
* :class:`OverlapVerifier` -- TEST-ONLY word-overlap heuristic so the pipeline
  runs offline with no API key. Never use it for reported results.

Both implement ``verify(claim, spans) -> Verdict``. With one span this is the
per-citation check; with several spans it is the joint (claim-level) check.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from ..schemas import SupportLabel as Label
from ..schemas import Usage

LABELS: tuple[str, ...] = ("supported", "partial", "unsupported")


@dataclass
class Verdict:
    label: Label
    rationale: str = ""
    judge_error: bool = False
    usage: Usage = field(default_factory=Usage)


class Verifier(Protocol):
    def verify(self, claim: str, spans: Sequence[str]) -> Verdict: ...


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a strict citation verifier for scientific literature reviews.
Decide whether a CLAIM is supported by the numbered EVIDENCE spans.

Rules:
- Use ONLY the evidence text given. Ignore anything you know from outside it, even if the claim is true.
- Judge the claim as written: every part of it must be backed by the evidence.
- If several spans are given, judge whether they support the claim TOGETHER.

Labels:
- "supported": every part of the claim is stated in or directly entailed by the evidence.
- "partial": the evidence supports part of the claim, or the claim goes beyond the evidence. This includes:
    * overgeneralising (e.g. evidence covers one dataset/domain, claim says "all" or "in general");
    * overstated, rounded-up or changed numbers;
    * dropped hedges (evidence says "may"/"suggests"/"in our setting", claim states it as fact);
    * a multi-part claim where only some parts are backed.
- "unsupported": the evidence does not address the claim, or contradicts it.

Respond with ONLY a JSON object, no other text:
{"label": "supported" | "partial" | "unsupported", "rationale": "<one or two sentences>"}"""

SYSTEM_PROMPT_V2 = """You are a strict citation verifier for scientific literature reviews.
Decide whether a CLAIM is supported by the numbered EVIDENCE spans.

Use ONLY the evidence text given. Ignore anything you know from outside it, even if the claim is true.
If several spans are given, judge whether they support the claim TOGETHER.

Procedure:
1. Split the claim into its parts: each fact, number, scope word ("all", "every", "across domains"),
   causal word ("causes", "leads to") and certainty level (stated as fact vs. hedged).
2. Check each part against the evidence.
3. Choose the label:

"supported" - EVERY part is stated in or directly entailed by the evidence.
  * Paraphrases are fine. Hedged approximations that match the evidence are fine
    ("about two days" for 46 hours, "roughly 12,000" for 11,964, "halved" for 12.4% -> 6.2%).

"partial" - the evidence backs the same finding, but the claim goes beyond it, or only some parts are backed:
  * overgeneralising: evidence covers some datasets/domains/languages/participants, the claim says
    all, every, across domains, in general, or "unseen X" from a few examples;
  * overstated or changed numbers for the same measured effect (claim 15 points, evidence 5.1 points;
    claim "over 90%", evidence 19 of 24);
  * stronger wording than the evidence: "significantly" without a significance test, "eliminates"
    when the evidence shows a reduction;
  * causal claim ("causes", "leads to") when the evidence only reports a correlation or association;
  * dropped hedges: evidence says may/suggests/preliminary/not significant, claim states it as fact;
  * a multi-part claim where at least one part is backed and at least one part is not mentioned.
  If ANY part of the claim is not backed, the label can NOT be "supported".

"unsupported" - the evidence does not back the claim's core finding:
  * the evidence is about something else (another metric, benchmark, model, method or outcome);
  * the evidence contradicts the claim (opposite direction, no effect, a different design or setup);
  * the evidence only mentions plans or future work.

Respond with ONLY a JSON object, no other text. Write the rationale FIRST, then the label:
{"rationale": "<one or two sentences: which parts are backed and which are not>", "label": "supported" | "partial" | "unsupported"}"""

SYSTEM_PROMPT_V3 = """You are a strict citation verifier for scientific literature reviews.
Decide whether a CLAIM is supported by the numbered EVIDENCE spans.

Use ONLY the evidence text given. Ignore anything you know from outside it, even if the claim is true.
If several spans are given, judge whether they support the claim TOGETHER.

Answer two questions in order.

QUESTION A - Does the evidence report the same kind of result as the claim, in the same direction,
about the same thing (same method/model, same outcome)?
  * NO -> "unsupported". This covers: evidence about another metric, benchmark, model, method or
    outcome; evidence reporting the opposite result or no effect; evidence that only mentions plans.
  * YES (even if the numbers, scope or certainty differ) -> go to question B.
  * If the claim has several parts, answer YES when at least one part is backed.

QUESTION B - Is EVERY part of the claim backed exactly as strongly as the evidence states it?
  * YES -> "supported". Paraphrases are fine. Hedged approximations matching the evidence are fine
    ("about two days" for 46 hours, "roughly 12,000" for 11,964, "halved" for 12.4% -> 6.2%).
  * NO -> "partial". The claim goes beyond evidence that points the same way, for example:
      - overgeneralising: evidence covers some datasets/domains/languages/participants, claim says
        all, every, across domains, or "unseen X" from a few examples;
      - bigger or different numbers for the same effect (claim 15 points, evidence 5.1 points;
        claim "over 90%", evidence 19 of 24);
      - stronger wording: "significantly" without a significance test, "eliminates" for a reduction;
      - causal wording ("causes", "leads to") when the evidence reports only a correlation;
      - dropped hedges: evidence says may / suggests / preliminary / not statistically significant,
        claim states it as fact;
      - a multi-part claim where some parts are backed and others are not mentioned.
    These are "partial", NOT "unsupported", even though the claim and evidence disagree in detail.

Respond with ONLY a JSON object, no other text. Write the rationale FIRST, then the label:
{"rationale": "<one or two sentences: answer A, then B>", "label": "supported" | "partial" | "unsupported"}"""

#: Prompt versions, so judge validation can compare them. LLMVerifier uses DEFAULT_PROMPT.
PROMPTS: dict[str, str] = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}
DEFAULT_PROMPT = "v2"  # best on judge validation; see checker/README.md

#: The checker's judge instructions, as a constant for the single-agent variant.
CHECKER_INSTRUCTIONS = PROMPTS[DEFAULT_PROMPT]

RETRY_MESSAGE = (
    'Your previous reply could not be parsed. Reply with ONLY a JSON object of the form '
    '{"label": "supported" | "partial" | "unsupported", "rationale": "..."}.'
)


def build_messages(claim: str, spans: Sequence[str], system_prompt: str | None = None) -> list[BaseMessage]:
    evidence = "\n\n".join(f"[{i}] {span.strip()}" for i, span in enumerate(spans, 1))
    return [
        SystemMessage(content=system_prompt or PROMPTS[DEFAULT_PROMPT]),
        HumanMessage(content=f"CLAIM:\n{claim.strip()}\n\nEVIDENCE:\n{evidence}"),
    ]


# ---------------------------------------------------------------------------
# Robust output parsing
# ---------------------------------------------------------------------------


class JudgeParseError(ValueError):
    pass


def content_to_text(content: Any) -> str:
    """Flatten LangChain message content.

    Gemini (and some other providers) return a list of parts such as
    ``[{"type": "text", "text": "..."}]`` or plain strings instead of a str.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type", "text") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content)


def normalize_label(raw: Any) -> Label | None:
    """Map free-form label text to a canonical label (case-insensitive)."""
    if not isinstance(raw, str):
        return None
    s = re.sub(r"[^a-z ]", " ", raw.lower())
    s = " ".join(s.split())
    if s in LABELS:
        return s  # type: ignore[return-value]
    if s in {"not supported", "unsupported claim", "no support", "contradicted", "refuted"}:
        return "unsupported"
    if s in {"partially supported", "partly supported", "partial support", "partially"}:
        return "partial"
    if s in {"fully supported", "supported claim"}:
        return "supported"
    return None


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)
_LABEL_FIELD = re.compile(r'["\']?label["\']?\s*[:=]\s*["\']?([A-Za-z _-]+)', re.IGNORECASE)
_RATIONALE_FIELD = re.compile(r'["\']?rationale["\']?\s*[:=]\s*"((?:[^"\\]|\\.)*)"', re.IGNORECASE | re.DOTALL)


def _json_candidates(text: str) -> list[str]:
    cands = [m.strip() for m in _FENCE.findall(text)]
    cands.append(text.strip())
    # First balanced-looking {...} block in the raw text.
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        cands.append(text[start : end + 1])
    return cands


def parse_judge_output(content: Any) -> tuple[Label, str]:
    """Parse judge output into ``(label, rationale)`` or raise :class:`JudgeParseError`.

    Handles code fences, surrounding prose, case/punctuation in labels,
    list-of-parts content, and (as a last resort) a ``label: X`` pattern in non-JSON text.
    """
    # Drop reasoning blocks some local models (Qwen, DeepSeek) put in the content.
    text = _THINK.sub("", content_to_text(content)).strip()
    if not text:
        raise JudgeParseError("empty judge output")

    for cand in _json_candidates(text):
        try:
            obj = json.loads(cand)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            obj = obj[0]
        if isinstance(obj, dict):
            lowered = {str(k).lower(): v for k, v in obj.items()}
            label = normalize_label(lowered.get("label"))
            if label:
                return label, str(lowered.get("rationale", "") or "").strip()

    m = _LABEL_FIELD.search(text)
    if m:
        # Try progressively shorter prefixes ("partially supported because" -> "partially supported").
        words = m.group(1).split()
        for n in range(min(len(words), 3), 0, -1):
            label = normalize_label(" ".join(words[:n]))
            if label:
                r = _RATIONALE_FIELD.search(text)
                return label, (r.group(1).strip() if r else "")
    raise JudgeParseError(f"could not parse judge output: {text[:200]!r}")


def add_usage(a: Usage, b: Usage) -> Usage:
    """Sum two Usage objects (the shared Usage model has no __add__)."""
    return Usage(
        input_tokens=a.input_tokens + b.input_tokens,
        output_tokens=a.output_tokens + b.output_tokens,
        latency_s=round(a.latency_s + b.latency_s, 3),
    )


def usage_from_message(msg: Any) -> Usage:
    meta = getattr(msg, "usage_metadata", None) or {}
    if not isinstance(meta, dict):
        meta = dict(meta)
    return Usage(
        input_tokens=int(meta.get("input_tokens") or 0),
        output_tokens=int(meta.get("output_tokens") or 0),
    )


# ---------------------------------------------------------------------------
# Real judge
# ---------------------------------------------------------------------------


class LLMVerifier:
    """Strict LLM judge. ``llm`` is any object with LangChain's ``invoke(messages)``.

    On unparseable output it retries ``max_retries`` times (default 1). If it still
    fails, the verdict is ``unsupported`` with ``judge_error=True`` so failures are
    counted rather than silently hidden in the metrics.
    """

    def __init__(self, llm: Any, max_retries: int = 1, prompt: str | None = None):
        """``prompt`` is a key of :data:`PROMPTS` (e.g. "v1") or a full system prompt string."""
        self.llm = llm
        self.max_retries = max_retries
        prompt = prompt or DEFAULT_PROMPT
        self.system_prompt = PROMPTS.get(prompt, prompt)

    def verify(self, claim: str, spans: Sequence[str]) -> Verdict:
        if not spans:
            return Verdict("unsupported", "No evidence provided.")
        messages = build_messages(claim, spans, self.system_prompt)
        usage = Usage()
        last_err = ""
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            response = self.llm.invoke(messages)
            call_usage = usage_from_message(response)
            call_usage.latency_s = round(time.perf_counter() - start, 3)
            usage = add_usage(usage, call_usage)
            try:
                label, rationale = parse_judge_output(getattr(response, "content", response))
                return Verdict(label, rationale, usage=usage)
            except JudgeParseError as err:
                last_err = str(err)
                raw = content_to_text(getattr(response, "content", response))
                messages = [*messages, AIMessage(content=raw), HumanMessage(content=RETRY_MESSAGE)]
        return Verdict("unsupported", f"[judge_error] {last_err}", judge_error=True, usage=usage)


def make_verify_citation(verifier: "Verifier"):
    """Expose a verifier as the team's ``verify_citation(claim, corpus_id, span)`` tool.

    ``corpus_id`` is accepted for interface compatibility but deliberately NOT shown to
    the judge: it must judge from the span text only, not from what it knows about the paper.
    Returns ``{"label", "rationale", "judge_error", "usage"}``.
    """

    def verify_citation(claim: str, corpus_id: str, span: str) -> dict:
        v = verifier.verify(claim, [span])
        return {"label": v.label, "rationale": v.rationale, "judge_error": v.judge_error,
                "usage": v.usage.model_dump()}

    return verify_citation


# ---------------------------------------------------------------------------
# Offline heuristic -- TEST ONLY
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    """a an the and or but of to in on for with by from at as is are was were be been being this that these
    those it its their our we they than then over under into via per across all any each every most more
    such which who whom whose has have had do does did not no can could may might will would should
    also between compared relative using used""".split()
)
_UNIVERSAL = frozenset({"all", "always", "every", "never", "universally", "any", "consistently", "generally"})
_HEDGES = frozenset({"may", "might", "suggest", "suggests", "could", "preliminary", "possibly", "likely"})
_TOKEN = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class OverlapVerifier:
    """TEST-ONLY offline judge based on word overlap. NOT a valid citation judge.

    Exists so the pipeline, demo and tests run without an API key. Rules:
    * content-word recall of the claim in the spans >= ``supported_at`` -> supported,
      >= ``partial_at`` -> partial, else unsupported;
    * numbers in the claim that are missing from the spans, universal quantifiers
      ("all", "always") absent from the spans, or hedges in the spans absent from the
      claim cap the label at "partial".
    """

    def __init__(self, supported_at: float = 0.75, partial_at: float = 0.4):
        self.supported_at = supported_at
        self.partial_at = partial_at

    def verify(self, claim: str, spans: Sequence[str]) -> Verdict:
        if not spans:
            return Verdict("unsupported", "No evidence provided.")
        claim_toks = _tokens(claim)
        span_toks = _tokens(" ".join(spans))
        content = {_stem(t) for t in claim_toks if t not in _STOPWORDS}
        span_stems = {_stem(t) for t in span_toks}
        if not content:
            return Verdict("unsupported", "[overlap] claim has no content words")
        overlap = len(content & span_stems) / len(content)

        if overlap >= self.supported_at:
            label: Label = "supported"
        elif overlap >= self.partial_at:
            label = "partial"
        else:
            label = "unsupported"

        reasons = [f"overlap={overlap:.2f}"]
        missing_nums = {t for t in claim_toks if t[0].isdigit()} - set(span_toks)
        universal = (set(claim_toks) & _UNIVERSAL) - set(span_toks)
        dropped_hedges = (set(span_toks) & _HEDGES) - set(claim_toks)
        for name, found in (("missing numbers", missing_nums), ("overgeneralised", universal),
                            ("dropped hedges", dropped_hedges)):
            if found:
                reasons.append(f"{name}: {sorted(found)}")
                if label == "supported":
                    label = "partial"
        return Verdict(label, "[overlap heuristic] " + "; ".join(reasons))
