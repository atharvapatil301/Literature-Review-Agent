"""Watch the Writer fix flagged claims with a real model.

    python scripts/try_revision.py                  # model from .env
    python scripts/try_revision.py <provider:model>

1. Runs round 0 on the mock evidence.
2. Plants two known errors in that draft, so the demo does not depend on
   what the model happened to write:
     - the first claim is overstated (says "eliminates ... in all settings");
     - the second claim cites the wrong passage.
3. Builds a fake checker report flagging both, with notes.
4. Runs the revision and prints before/after for every claim.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for tests.*

from litreview.llm import get_chat_model
from litreview.schemas import CheckReport, CheckResult, CitationCheck
from litreview.writer import build_writer_graph, make_llm_generator, make_writer_node
from litreview.writer.packer import pack_evidence
from litreview.writer.validator import build_evidence_map
from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS


def plant_errors(draft):
    claims = [c for c in draft.all_claims() if c.type == "claim"]
    if len(claims) < 2:
        sys.exit("Round 0 produced fewer than 2 claims; run again.")
    packed = pack_evidence(SUB_QUESTIONS, EVIDENCE)  # same E-IDs as the Writer used
    by_eid = packed.by_eid
    # E1 = grounding paper, E2 = citation-graph paper, E3 = ALCE paper
    a, b = claims[0], claims[1]
    a.text = "Grounding generation in retrieved full text eliminates unsupported statements in all settings."
    a.evidence_ids = ["E1"]
    b.text = "Citation-graph traversal increased recall of relevant papers."
    b.evidence_ids = ["E3"]  # wrong passage on purpose
    draft.evidence = build_evidence_map(draft.sections, by_eid)
    return a.claim_id, b.claim_id


def main():
    llm = get_chat_model(sys.argv[1] if len(sys.argv) > 1 else None)
    node = make_writer_node(build_writer_graph(make_llm_generator(llm)))
    state = {"query_id": QUERY_ID, "query": QUERY,
             "sub_questions": SUB_QUESTIONS, "evidence": EVIDENCE}

    round0 = node(state)["draft"]
    overstated, miscited = plant_errors(round0)
    report = CheckReport(query_id=QUERY_ID, revision=0, check_results=[
        CheckResult(claim_id=overstated, label="partial",
                    per_citation=[CitationCheck(evidence_id="E1", label="partial")],
                    rationale="The passage reports that grounding lowered unsupported "
                              "statements; it does not say they were eliminated or that "
                              "this holds in all settings."),
        CheckResult(claim_id=miscited, label="unsupported",
                    per_citation=[CitationCheck(evidence_id="E3", label="unsupported")],
                    rationale="E3 is about ALCE's evaluation method, not citation-graph traversal."),
    ])
    before = {c.claim_id: c.model_copy(deep=True) for c in round0.all_claims()}

    state.update(draft=round0, check_report=report)
    round1 = node(state)["draft"]
    after = {c.claim_id: c for c in round1.all_claims()}

    for cid, old in before.items():
        new = after.get(cid)
        if new is None:
            status = "DELETED"
        elif new.text == old.text and new.evidence_ids == old.evidence_ids:
            status = "unchanged"
        else:
            status = "REVISED"
        print(f"\n{cid} [{status}]")
        print(f"  before: {old.text}  {old.evidence_ids}")
        if new is not None and status != "unchanged":
            print(f"  after:  {new.text}  {new.evidence_ids}")

    r = round1.revision_report
    print(f"\nflagged {r.flagged} | revised {r.revised} | deleted {r.deleted} | "
          f"unrevised {r.unrevised} | ignored {r.ignored}")
    print(f"revision tokens: {round1.usage.total_tokens}  latency: {round1.usage.latency_s}s")
    print(f"gaps: {round1.gaps}")


if __name__ == "__main__":
    main()
