# Citation checker

Checks that each factual claim in the Writer's `Draft` is supported by the evidence spans it cites. It sends flagged claims (`partial` or `unsupported`) back to the Writer for **one** revision. Its round-0 results are also our ALCE-style citation-faithfulness metric, so it is both a pipeline component and part of the evaluation.

```
Writer --Draft--> Citation checker --CheckReport--> Writer (revise, max once) --> Citation checker --> final answer
```

| File | What it is |
|---|---|
| `checker.py` | `CitationChecker(verifier).check(draft) -> CheckReport` |
| `verifier.py` | `LLMVerifier` (the real judge: prompts, parsing, retry), `OverlapVerifier` (**test-only** offline heuristic), `make_verify_citation` |
| `graph.py` | `make_checker_node`, `route_after_check`, `build_demo_graph` |
| `metrics.py` | citation recall and precision, invalid-ref rate, `aggregate`, `cohen_kappa` |
| `judge_llm.py` | `get_judge_model()`, a thin wrapper over the shared `litreview.llm.get_chat_model` |
| `scripts/try_checker.py` | demo loop on the mock draft |
| `scripts/validate_judge.py` | judge vs. hand labels: accuracy, kappa, confusion matrix |
| `tests/checker/` | tests, no network; includes the full loop with the real Writer (draft and revise mode) |

## Running

```bash
pip install -e ".[dev,ollama]"         # or [dev,google] / [dev,openai]
python -m pytest tests/checker -v

python scripts/try_checker.py fake                                   # offline, no key
python scripts/try_checker.py ollama:qwen3.5:9b --llm-kwargs '{"reasoning": false}'
python scripts/try_checker.py google_genai:gemini-3.5-flash --llm-kwargs '{"thinking_budget": 0}'

python scripts/validate_judge.py --csv judge_gold.csv --model ollama:qwen3.5:9b \
    --llm-kwargs '{"reasoning": false}' --out preds.csv
```

> **`fake` / `OverlapVerifier` is not a judge.** It is a word-overlap heuristic so things run without a model; it scores 50% on the held-out set. Never report numbers from it.

## Plugging into the pipeline graph

```python
from litreview.checker import CitationChecker, LLMVerifier, make_checker_node, route_after_check
from litreview.checker.judge_llm import get_judge_model

checker = CitationChecker(LLMVerifier(get_judge_model(reasoning=False)))   # model from LITREVIEW_JUDGE_MODEL

g.add_node("citation_checker", make_checker_node(checker, token_budget=PER_QUERY_TOKEN_BUDGET))
g.add_edge("writer", "citation_checker")
g.add_conditional_edges("citation_checker", route_after_check,
                        {"revise": "writer", "done": "final_answer"})
```

`route_after_check` and the Writer's `should_revise` make the same choice with the default revise labels (tested in `test_integration.py`), so either can route the edge; only `route_after_check` respects `token_budget`.

After the run, `litreview.checker.metrics.metrics_from_state(final_state)` gives the round-0 metrics (from `draft_history[0]` and `check_history[0]`).

### PipelineState keys

| Key | R/W | Meaning |
|---|---|---|
| `draft` | R | Latest Writer draft |
| `check_history` | R/W | Append-only list of `CheckReport`, one per round. `[0]` is round 0, used for metrics. **New key in `state.py`.** |
| `revision_count` | R/W | Revisions granted so far; the checker increments it when it asks for a revision |
| `budget_used` | R/W | Adds `{"tokens": judge tokens, "tool_calls": judge calls}` through the shared reducer |
| `check_report` | W | Latest `CheckReport`. The Writer switches to revise mode when it sees this. |

**Revision cap:** at most one revision, enforced on the checker side. A revision is refused once `revision_count`, `draft.revision` or the number of earlier check rounds reaches the cap, so a Writer that leaves `revision` at 0 still can't loop.

**Budget:** if `budget_used["tokens"]` (including this check) has reached `token_budget`, the checker doesn't ask for a revision. Round 0 is always checked, because the metrics need it.

## How checking works

* `type == "transition"`: skipped, ID logged in `skipped_transitions`. (The Writer already reclassifies transitions that carry citations as claims.)
* Uncited factual claim: `unsupported`, empty `per_citation`, still included in `check_results`.
* Per citation: one judge call per span (citation precision).
* Claim level (citation recall):
  * one citation: that citation's label (no extra call);
  * several citations, any one `supported`: `supported` (no extra call);
  * otherwise: one joint call with spans numbered `[1]`, `[2]`, ...
* Rationales name spans by E-ID (the judge's `[1]`, `[2]` are rewritten), because the Writer shows them to its model during revision.
* Judge: a strict-verifier prompt that uses only the evidence. Its JSON output (`{rationale, label}`) is parsed robustly: code fences, labels in any case, Gemini/Anthropic list-of-parts content, `<think>` blocks. It retries once on unparseable output. If that also fails, the label is `unsupported` with `judge_error=True`, counted in `judge_errors`.
* API errors (e.g. rate limits) are raised, **not** turned into labels, so they can't skew the metrics.
* Tokens and latency come from LangChain's `usage_metadata`, retries included.

## Metrics (round 0)

* `citation_recall` is the share of factual claims labelled `supported`.
* `citation_precision` is the share of citations whose per-citation label is `supported` or `partial`. This is a **simplified ALCE** that uses the per-citation label in place of ALCE's leave-one-out test.
* `invalid_ref_rate` is the Writer's `invalid_reference_rate`, computed on the raw LLM output.
* Also reported: `judge_errors`, `judge_calls`, and tokens. `aggregate()` gives macro and micro averages over queries.

## Judge validation (made-up sets, 2026-11-20)

`tests/checker/fixtures/judge_dev.csv` has 30 pairs used for tuning; `judge_heldout.csv` has 18 pairs not looked at during tuning. Both are balanced, made-up, and labelled by Claude (an AI assistant), not by us. **They do not replace our 100 hand-labelled pairs.**

Settings: Ollama, temperature 0, thinking off. "Bin κ" is the supported-vs-not kappa.

| Model | Prompt | Dev acc / κ / bin κ | Held-out acc / κ / bin κ | s/pair |
|---|---|---|---|---|
| qwen3.5:9b | v1 | 86.7 / 0.80 / 0.85 | 83.3 / 0.75 / 0.88 | ~9 |
| qwen3.5:9b | **v2 (default)** | **96.7 / 0.95 / 1.00** | **94.4 / 0.92 / 1.00** | ~14 |
| qwen3.5:9b | v3 | 93.3 / 0.90 / 0.86 | 94.4 / 0.92 / 0.88 | ~14 |
| qwen3.5:4b | v1 | 86.7 / 0.80 / 0.79 | 83.3 / 0.75 / 0.88 | ~4 |

* **v2** writes the rationale before the label, checks each part of the claim, and states explicit partial and unsupported rules. This fixed the over-lenient cases: causal wording from correlational evidence, half-backed multi-part claims, and overgeneralisation.
* **Remaining weakness:** an overstated number, or evidence that says it didn't test other cases, tends to get `unsupported` where our spec says `partial`. See decision 3.
* **Thinking:** qwen3.5 with thinking on used about 2,450 output tokens per pair, against about 45 with it off. Gemini 3.5 Flash thinks much less (about 220 tokens).
* **Gemini 3.5 Flash:** not validated yet. The free-tier key allows 20 requests per day per model.

## Decisions to confirm with the team

1. **A separate, fixed judge model** (`LITREVIEW_JUDGE_MODEL`). If the judge follows the backbone, comparing backbones also changes the instrument that scores them.
2. **Precision definition:** the simplified ALCE above, where partial counts as relevant. Or should only `supported` count?
3. **Overstated numbers and explicit scope limits: `partial` or `unsupported`?** Settle this before hand-labelling the 100 pairs.
4. **Are judge calls "tool calls"?** They're currently counted in `budget_used["tool_calls"]`.
5. **What is the per-query token budget,** and who passes it? (`make_checker_node(token_budget=...)`)
6. **Claims still flagged after the revision:** drop them, mark them, or keep them in the final answer?
