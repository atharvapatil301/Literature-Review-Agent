"""Publication-date cutoff shared by the SQA pipeline (roadmap 4.3) and the
PaperFindingBench adapter (roadmap 4.2)."""

import logging
from typing import Callable

from ..schemas import CandidatePaper
from ..state import PipelineState

log = logging.getLogger(__name__)


def drop_after_cutoff(
    candidates: list[CandidatePaper],
    dates: dict[str, str | None],
    cutoff: str,
) -> tuple[list[CandidatePaper], dict]:
    """Drop candidates published on or after `cutoff`; keep the ones with no date.

    `cutoff` is an ISO date prefix ("2025-05" or "2025-06-01"). AstaBench's
    `datetime_before` treats the whole named period as post-cutoff, which plain
    string comparison on ISO dates reproduces: "2025-05-01" >= "2025-05" drops,
    "2025-04-30" < "2025-05" keeps.
    """
    kept, dropped, unknown = [], 0, 0
    for candidate in candidates:
        date = dates.get(candidate.corpus_id)
        if date is None:
            unknown += 1
            kept.append(candidate)
        elif date >= cutoff:
            dropped += 1
        else:
            kept.append(candidate)
    return kept, {"kept": len(kept), "dropped": dropped, "unknown": unknown}


def make_date_filter_node(s2) -> Callable[[PipelineState], dict]:
    """One node between the KG agent and the Reader.

    Fetches every candidate's publication date in one S2 batch call, drops the
    post-cutoff ones, and leaves `date_filter_counts` for the run log. If S2
    returns no dates (outage), candidates are kept unfiltered rather than all
    dropped.
    """

    def date_filter_node(state: PipelineState) -> dict:
        candidates = state.get("candidates") or []
        cutoff = state.get("insertion_date")
        if not cutoff or not candidates:
            return {"date_filter_counts": {"kept": len(candidates), "dropped": 0, "unknown": 0}}
        dates = s2.dates([c.corpus_id for c in candidates])
        if not dates:
            log.warning("No dates for %s; %d candidates kept unfiltered",
                        state.get("query_id"), len(candidates))
        kept, counts = drop_after_cutoff(candidates, dates, cutoff)
        return {"candidates": kept, "date_filter_counts": counts}

    return date_filter_node
