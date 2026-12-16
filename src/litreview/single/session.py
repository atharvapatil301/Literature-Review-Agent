"""Per-question state shared by the single agent's tools.

The multi-agent pipeline passes this state between nodes (sub_questions,
candidates, evidence). The single agent has one context window and no
hand-offs, so its tools record the same objects here:

  sub_questions  SQ1, SQ2, ... assigned in the order the agent first uses them
  papers         CandidatePaper records found by the search tools (one per paper)
  spans          every passage get_evidence returned, with a stable evidence ID
                 (E1, E2, ...), the same IDs the final answer cites

At the end, `packed_evidence()` gives the Writer's validator the same kind of
input the multi-agent Writer builds with its packer, so the answer goes through
identical citation validation and rendering in all four arms.

One lock serialises every tool call: a model may request several tools in one
turn, and the tool node runs them in threads.
"""

import re
import threading
from typing import Optional

from ..schemas import CandidatePaper, PackedEvidence, PackedSpan, Passage, SubQuestion, Usage

_SQ_ID = re.compile(r"^\s*SQ\s*(\d+)\s*$", re.IGNORECASE)


class UnknownSubQuestion(ValueError):
    pass


class ResearchSession:
    def __init__(self, query: str, query_id: str, insertion_date: Optional[str] = None):
        self.query = query
        self.query_id = query_id
        self.insertion_date = insertion_date
        self.lock = threading.RLock()
        self.sub_questions: list[SubQuestion] = []
        self.papers: dict[str, CandidatePaper] = {}      # corpus_id -> paper, in first-found order
        self.spans: dict[str, PackedSpan] = {}            # eid -> span, in E-ID order
        self._eid_by_key: dict[tuple[str, int, int], str] = {}
        self.tool_calls = 0                               # same units as the multi-agent budget_used
        self.judge_usage = Usage()
        self.judge_calls = 0
        self.date_filter_counts = {"kept": 0, "dropped": 0, "unknown": 0}
        self.failed_searches = 0                          # S2 searches that got no answer (429, outage)

    # ------------------------------------------------------------ sub-questions

    def sub_question(self, text: str) -> SubQuestion:
        """The sub-question for this text, registering it if new.

        Accepts the full text (matched case-insensitively) or an ID already
        assigned ("SQ2"). An unknown ID raises UnknownSubQuestion.
        """
        text = (text or "").strip()
        if not text:
            raise UnknownSubQuestion("Pass the sub-question text.")
        m = _SQ_ID.match(text)
        if m:
            sq_id = f"SQ{int(m.group(1))}"
            for sq in self.sub_questions:
                if sq.sq_id == sq_id:
                    return sq
            raise UnknownSubQuestion(
                f"{sq_id} has not been assigned yet; pass the full sub-question text the first time."
            )
        for sq in self.sub_questions:
            if sq.text.casefold() == text.casefold():
                return sq
        sq = SubQuestion(sq_id=f"SQ{len(self.sub_questions) + 1}", text=text)
        self.sub_questions.append(sq)
        return sq

    # ------------------------------------------------------------ papers

    def add_candidates(self, candidates: list[CandidatePaper]) -> list[CandidatePaper]:
        """Merge search results into the paper set; return the merged records, in input order."""
        merged = []
        for c in candidates:
            old = self.papers.get(c.corpus_id)
            if old is None:
                self.papers[c.corpus_id] = c
            else:
                self.papers[c.corpus_id] = old.model_copy(update={
                    "sq_ids": old.sq_ids + [s for s in c.sq_ids if s not in old.sq_ids],
                    "paths": old.paths + [p for p in c.paths if p not in old.paths],
                    "score": max(old.score, c.score),
                    "abstract": old.abstract or c.abstract,
                    "sections": old.sections or c.sections,
                })
            merged.append(self.papers[c.corpus_id])
        return merged

    def candidates(self) -> list[CandidatePaper]:
        return list(self.papers.values())

    # ------------------------------------------------------------ evidence

    def add_passages(self, passages: list[Passage], sq_id: str) -> list[PackedSpan]:
        """Give each passage an evidence ID; a passage seen before keeps its ID."""
        out = []
        for p in passages:
            eid = self._eid_by_key.get(p.key)
            if eid is None:
                eid = f"E{len(self.spans) + 1}"
                self._eid_by_key[p.key] = eid
                self.spans[eid] = PackedSpan(
                    eid=eid, corpus_id=p.corpus_id, title=p.title, section=p.section,
                    text=p.text, offsets=tuple(p.offsets), sq_ids=[sq_id],
                )
            elif sq_id not in self.spans[eid].sq_ids:
                self.spans[eid].sq_ids.append(sq_id)
            out.append(self.spans[eid])
        return out

    def packed_evidence(self) -> PackedEvidence:
        covered = {sq for span in self.spans.values() for sq in span.sq_ids}
        return PackedEvidence(
            spans=list(self.spans.values()),
            gaps=[sq.sq_id for sq in self.sub_questions if sq.sq_id not in covered],
        )

    # ------------------------------------------------------------ counters

    def add_judge_usage(self, usage: Usage, calls: int) -> None:
        self.judge_usage = Usage(
            input_tokens=self.judge_usage.input_tokens + usage.input_tokens,
            output_tokens=self.judge_usage.output_tokens + usage.output_tokens,
        )
        self.judge_calls += calls
        self.tool_calls += calls

    def add_date_counts(self, counts: dict) -> None:
        for key in self.date_filter_counts:
            self.date_filter_counts[key] += counts.get(key, 0)
