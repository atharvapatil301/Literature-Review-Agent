"""Run the checker -> (mock Writer revise) -> checker loop on the mock draft.

    python scripts/try_checker.py fake                                   # offline, no key
    python scripts/try_checker.py ollama:qwen3.5:9b --llm-kwargs '{"reasoning": false}'
    python scripts/try_checker.py google_genai:gemini-3.5-flash --llm-kwargs '{"thinking_budget": 0}'
    python scripts/try_checker.py                                        # LITREVIEW_JUDGE_MODEL from .env

Prints round-0 and final results plus the round-0 metrics.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for tests.*

from litreview.checker import CitationChecker, LLMVerifier, OverlapVerifier, build_demo_graph
from litreview.checker.metrics import metrics_from_state
from tests.checker.mock_data import make_mock_draft
from tests.checker.mock_writer import mock_writer_revise


def make_verifier(model, prompt=None, **llm_kwargs):
    if model == "fake":
        return OverlapVerifier()  # TEST-ONLY word-overlap heuristic, not a real judge
    from litreview.checker.judge_llm import get_judge_model

    return LLMVerifier(get_judge_model(model, **llm_kwargs), prompt=prompt)


def print_report(title, draft, report):
    texts = {c.claim_id: c.text for c in draft.all_claims()}
    print(f"\n=== {title} (revision={report.revision}) ===")
    for r in report.check_results:
        cites = ", ".join(f"{pc.evidence_id}:{pc.label}" for pc in r.per_citation) or "(uncited)"
        print(f"  {r.claim_id:<3} {r.label.upper():<11} [{cites}]{'  [JUDGE ERROR]' if r.judge_error else ''}")
        print(f"      claim: {texts.get(r.claim_id, '')}")
        print(f"      why:   {r.rationale[:200]}")
    print(f"  skipped transitions: {report.skipped_transitions}   flagged: {[r.claim_id for r in report.flagged()]}")
    print(f"  judge calls: {report.judge_calls}   judge errors: {report.judge_errors}   "
          f"tokens: {report.usage.input_tokens} in / {report.usage.output_tokens} out   "
          f"latency: {report.usage.latency_s}s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default=None, help='"provider:model", or "fake" for the offline heuristic')
    ap.add_argument("--prompt", default=None, help="judge prompt version (v1/v2/v3); default v2")
    ap.add_argument("--llm-kwargs", default="{}", help="JSON passed to the chat model")
    args = ap.parse_args()

    if args.model == "fake":
        print("NOTE: 'fake' uses the OverlapVerifier word-overlap heuristic (test-only, not a real judge).")
    checker = CitationChecker(make_verifier(args.model, args.prompt, **json.loads(args.llm_kwargs)))
    draft = make_mock_draft()
    graph = build_demo_graph(checker, mock_writer_revise, start_with_writer=False)
    final = graph.invoke({"query_id": draft.query_id, "draft": draft, "draft_history": [draft]})

    for i, (d, r) in enumerate(zip(final["draft_history"], final["check_history"])):
        print_report("ROUND 0" if i == 0 else "AFTER REVISION", d, r)
    print(f"\nrevision_count={final['revision_count']}   budget_used={final['budget_used']}")
    print("\n=== Metrics (round 0) ===")
    print(json.dumps(metrics_from_state(final).as_dict(), indent=2))


if __name__ == "__main__":
    main()
