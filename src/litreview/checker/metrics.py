"""Citation-faithfulness metrics, computed on the ROUND-0 draft and check report.

Round 0 (before the Writer's revision) measures how faithful each system's first
draft was, not how well the revision loop repaired it. In a finished pipeline
state that is draft_history[0] and check_history[0] (see metrics_from_state).
"""

from collections import Counter
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Hashable, Iterable, Optional, Sequence, Union

from ..schemas import CheckReport, Draft


@dataclass
class QueryMetrics:
    query_id: str
    n_factual_claims: int
    n_supported_claims: int
    n_uncited_claims: int
    n_citations: int
    n_citations_ok: int
    n_raw_citations: int
    n_dropped_ids: int
    citation_recall: Optional[float]
    citation_precision: Optional[float]
    invalid_ref_rate: Optional[float]
    judge_errors: int
    judge_calls: int
    input_tokens: int
    output_tokens: int

    def as_dict(self) -> dict:
        return asdict(self)


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def compute_query_metrics(draft: Union[Draft, dict], report: Union[CheckReport, dict]) -> QueryMetrics:
    """Per-query metrics from the round-0 draft and round-0 check report.

    * citation_recall: share of factual claims whose claim-level label is
      "supported" (uncited claims count as unsupported).
    * citation_precision: share of individual citations whose per-citation label
      is "supported" or "partial".

      NOTE: a *simplified* ALCE precision. ALCE marks a citation irrelevant only if
      it neither supports the claim alone nor is needed for the cited set to support
      it (a leave-one-out test). We approximate that with the per-citation label: a
      span that alone gives at least partial support counts as relevant. Not directly
      comparable with published ALCE numbers.
    * invalid_ref_rate: the Writer's ValidationReport.invalid_reference_rate, i.e.
      dropped IDs / citations in the RAW LLM output (before the Writer's cleanup).
    Rates are None when their denominator is 0 (skipped by aggregate()).
    """
    draft = draft if isinstance(draft, Draft) else Draft.model_validate(draft)
    report = report if isinstance(report, CheckReport) else CheckReport.model_validate(report)

    factual = [c for c in draft.all_claims() if c.type == "claim"]
    by_id = {r.claim_id: r for r in report.check_results}
    n_supported = sum(1 for c in factual if c.claim_id in by_id and by_id[c.claim_id].label == "supported")
    citations = [pc for r in report.check_results for pc in r.per_citation]
    n_ok = sum(1 for pc in citations if pc.label in ("supported", "partial"))
    v = draft.validation

    return QueryMetrics(
        query_id=draft.query_id,
        n_factual_claims=len(factual),
        n_supported_claims=n_supported,
        n_uncited_claims=sum(1 for c in factual if not c.evidence_ids),
        n_citations=len(citations),
        n_citations_ok=n_ok,
        n_raw_citations=v.raw_citation_count,
        n_dropped_ids=len(v.dropped_ids),
        citation_recall=_ratio(n_supported, len(factual)),
        citation_precision=_ratio(n_ok, len(citations)),
        invalid_ref_rate=v.invalid_reference_rate if v.raw_citation_count else None,
        judge_errors=report.judge_errors,
        judge_calls=report.judge_calls,
        input_tokens=report.usage.input_tokens,
        output_tokens=report.usage.output_tokens,
    )


def metrics_from_state(state: dict) -> QueryMetrics:
    """Round-0 metrics from a finished pipeline state."""
    return compute_query_metrics(state["draft_history"][0], state["check_history"][0])


def aggregate(per_query: Iterable[QueryMetrics]) -> dict:
    """Macro averages of the rates over queries (undefined ones skipped), micro
    averages over pooled counts, and summed counts/tokens."""
    qs = list(per_query)
    out: dict = {"n_queries": len(qs)}
    for key in ("citation_recall", "citation_precision", "invalid_ref_rate"):
        vals = [getattr(q, key) for q in qs if getattr(q, key) is not None]
        out[key] = mean(vals) if vals else None

    def tot(k: str) -> int:
        return sum(getattr(q, k) for q in qs)

    out["citation_recall_micro"] = _ratio(tot("n_supported_claims"), tot("n_factual_claims"))
    out["citation_precision_micro"] = _ratio(tot("n_citations_ok"), tot("n_citations"))
    out["invalid_ref_rate_micro"] = _ratio(tot("n_dropped_ids"), tot("n_raw_citations"))
    for key in ("n_factual_claims", "n_supported_claims", "n_uncited_claims", "n_citations",
                "n_dropped_ids", "judge_errors", "judge_calls", "input_tokens", "output_tokens"):
        out[key] = tot(key)
    return out


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two equal-length label sequences.

    In the degenerate case where chance agreement is 1 (both raters always give the
    same single label) it returns 1.0 for perfect agreement, else 0.0.
    """
    if len(a) != len(b):
        raise ValueError("sequences must have equal length")
    n = len(a)
    if n == 0:
        raise ValueError("empty sequences")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def confusion_matrix(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> list[list[int]]:
    """Rows = gold, columns = predicted, in `labels` order."""
    idx = {lab: i for i, lab in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for g, p in zip(gold, pred):
        m[idx[g]][idx[p]] += 1
    return m
