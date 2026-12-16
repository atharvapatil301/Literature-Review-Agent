"""LitSearch task and scorer (roadmap 4.2).

LitSearch is not an AstaBench task: the query set comes from Hugging Face, the
corpus is fixed, and the solver's candidate list is filtered to that corpus
before recall is computed. Nothing is tuned on it; all 597 queries are held out.

    inspect eval src/litreview/pipeline/litsearch.py@litsearch \
      --solver src/litreview/pipeline/bench.py@find_papers -S use_kg=true
"""

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState

# 64,183 corpusid values from corpus_clean; build it once (see DOCUMENTATION 6.5).
CORPUS_IDS = Path(__file__).resolve().parents[3] / "data/litsearch_corpus_ids.txt"


def to_sample(row: dict) -> Sample:
    return Sample(
        input=row["query"],
        target=[str(cid) for cid in row["corpusids"]],
        metadata={
            "raw_query": row["query"],
            "specificity": row["specificity"],
            "query_set": row["query_set"],
        },
    )


def recalls(completion: str, gold: list[str], corpus: set[str]) -> dict[str, float]:
    """Recall@5 and recall@20 after dropping ids that are not in the LitSearch corpus."""
    try:
        results = json.loads(completion)["output"]["results"]
        ranked = [str(r["paper_id"]) for r in results if str(r["paper_id"]) in corpus]
    except (ValueError, KeyError, TypeError):
        ranked = []
    gold_set = set(gold)
    if not gold_set:
        return {"recall_at_5": 0.0, "recall_at_20": 0.0}
    return {
        f"recall_at_{k}": len(gold_set & set(ranked[:k])) / len(gold_set)
        for k in (5, 20)
    }


@scorer(metrics={"recall_at_5": [mean()], "recall_at_20": [mean()]})
def litsearch_recall():
    if not CORPUS_IDS.exists():
        raise FileNotFoundError(
            f"{CORPUS_IDS} is missing; build it from the corpus_clean corpusid column."
        )
    corpus = set(CORPUS_IDS.read_text().split())

    async def score(state: TaskState, target: Target) -> Score:
        return Score(value=recalls(state.output.completion, target.target, corpus))

    return score


@task
def litsearch() -> Task:
    dataset = hf_dataset(
        "princeton-nlp/LitSearch",
        name="query",
        split="full",
        sample_fields=to_sample,
        auto_id=True,
    )
    return Task(dataset=dataset, scorer=litsearch_recall())
