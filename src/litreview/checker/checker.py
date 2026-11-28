"""CitationChecker: verifies each factual claim of a Writer Draft against its cited spans."""

import re
import time
from typing import Union

from ..schemas import CheckReport, CheckResult, CitationCheck, Claim, Draft
from .verifier import Verdict, Verifier, add_usage


_SPAN_REF = re.compile(r"\[(\d+)\]")


def name_spans(rationale: str, eids: list[str]) -> str:
    """The judge sees spans numbered [1], [2], ...; the Writer shows our rationale to its
    model, which only knows E-IDs. Replace [i] with the i-th cited E-ID ("[1]" -> "E3")."""
    def sub(m: re.Match) -> str:
        i = int(m.group(1))
        return eids[i - 1] if 1 <= i <= len(eids) else m.group(0)
    return _SPAN_REF.sub(sub, rationale or "")


class CitationChecker:
    """Checks a Draft and returns a CheckReport.

    Per factual claim:
      * per-citation: one judge call per cited span (citation precision);
      * claim-level (citation recall), chosen to save tokens:
          - 1 citation             -> claim label = that citation's label (no extra call)
          - >1, any one supported  -> supported (no extra call)
          - otherwise              -> one joint judge call with spans numbered [1], [2], ...
    Transitions are skipped and listed in skipped_transitions.
    Uncited factual claims are labelled "unsupported" with an empty per_citation list.
    """

    def __init__(self, verifier: Verifier):
        self.verifier = verifier

    def check(self, draft: Union[Draft, dict]) -> CheckReport:
        if not isinstance(draft, Draft):
            draft = Draft.model_validate(draft)
        start = time.perf_counter()
        report = CheckReport(query_id=draft.query_id, revision=draft.revision, check_results=[])
        for claim in draft.all_claims():
            if claim.type == "transition":
                report.skipped_transitions.append(claim.claim_id)
                continue
            report.check_results.append(self._check_claim(claim, draft, report))
        report.usage.latency_s = round(time.perf_counter() - start, 3)
        return report

    # ------------------------------------------------------------------
    def _check_claim(self, claim: Claim, draft: Draft, report: CheckReport) -> CheckResult:
        # De-duplicate IDs (keep order); IDs missing from the evidence map are recorded, not judged.
        ids: list[str] = []
        for eid in dict.fromkeys(claim.evidence_ids):
            if eid in draft.evidence:
                ids.append(eid)
            else:
                report.missing_evidence_ids.append(eid)

        if not ids:
            reason = "No citation provided." if not claim.evidence_ids else "All cited evidence IDs are missing."
            return CheckResult(claim_id=claim.claim_id, label="unsupported", per_citation=[], rationale=reason)

        verdicts = [self._judge(report, claim.text, [eid], draft) for eid in ids]
        per_citation = [
            CitationCheck(evidence_id=eid, label=v.label, rationale=v.rationale, judge_error=v.judge_error)
            for eid, v in zip(ids, verdicts)
        ]
        any_error = any(v.judge_error for v in verdicts)

        def result(label, rationale, error=any_error) -> CheckResult:
            return CheckResult(claim_id=claim.claim_id, label=label, per_citation=per_citation,
                               rationale=rationale, judge_error=error)

        if len(ids) == 1:
            return result(verdicts[0].label, verdicts[0].rationale)

        for eid, v in zip(ids, verdicts):
            if v.label == "supported":
                return result("supported", f"Supported by {eid} alone. {v.rationale}".strip())

        joint = self._judge(report, claim.text, ids, draft)
        return result(joint.label, joint.rationale, any_error or joint.judge_error)

    def _judge(self, report: CheckReport, claim: str, eids: list[str], draft: Draft) -> Verdict:
        verdict = self.verifier.verify(claim, [draft.evidence[e].text for e in eids])
        verdict.rationale = name_spans(verdict.rationale, eids)
        report.judge_calls += 1
        report.judge_errors += int(verdict.judge_error)
        latency = report.usage.latency_s  # wall-clock latency is set once in check()
        report.usage = add_usage(report.usage, verdict.usage)
        report.usage.latency_s = latency
        return verdict
