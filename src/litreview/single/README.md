# Single agent (RQ1 single-agent arms)

One ReAct agent (LangGraph's `create_react_agent`) that does the whole literature review alone, with the multi-agent arm's tools and role instructions. RQ1 compares it with the multi-agent pipeline at a comparable token budget.

```
question -> ReAct agent: plan, search, grade, read, write, verify (one loop, its own choices)
         -> final structured call (LLMDraft, the Writer's schema)
         -> validate_draft (the Writer's citation validator)  -> Draft -> to_sqa_json
```

## What is shared with the multi-agent arm

| | Multi-agent arm | Single agent |
|---|---|---|
| Model | `get_chat_model()` | same |
| Instructions | one constant per agent | all of them, merged (`prompts.py`, rule 5.4.2) |
| KG search | KG agent: `kg_search_node` → `enrich_node` → `format_node` | `search_kg` tool runs those functions |
| Semantic Scholar search | KG agent: `api_search_node` → `enrich_node` → `format_node` | `search_semantic_scholar` tool runs those functions |
| Date cutoff | date-filter node, `drop_after_cutoff` | inside both search tools, same function |
| Passage retrieval | Reader: `get_evidence` + `cap_per_paper`, stronger search on retry | `get_evidence` tool, same calls and settings |
| Citation judging | checker: `CitationChecker(LLMVerifier(get_judge_model()))` | `verify_citation` tool, same checker and judge |
| Output | Writer: `validate_draft` → `to_sqa_json` | same |
| Caches | request cache in `S2Client`/`ArxivClient` | same clients |

The agent does the LLM steps between tools itself: choosing keywords (KG parsing), grading results, judging sufficiency, writing and revising. The KG and non-KG prompts differ only in the search step, as `use_kg` changes the KG agent's routing.

## Tools

| Tool | Arms | Returns |
|---|---|---|
| `search_kg(sub_question, keywords, entities)` | `single_kg` | ranked papers with corpus IDs and abstracts (usually full text available) |
| `search_semantic_scholar(sub_question, keywords)` | both | ranked papers with corpus IDs and abstracts |
| `get_evidence(sub_question, corpus_ids, extra_queries)` | both | up to 5 passages, each with an evidence ID (`E1`, ...) |
| `verify_citation(claim, evidence_ids)` | both | supported / partial / unsupported, per citation and overall, with a reason |

Sub-questions get IDs (`SQ1`, ...) the first time a tool sees their text. Evidence IDs are stable: a passage returned twice keeps its ID. Tool calls are counted the way the multi-agent nodes count them (Cypher queries, HTTP requests, `get_evidence` calls, judge calls).

## Budget and logging

- `budget_used["tokens"]` = agent turns + the final structured call + `verify_citation` judge tokens.
- `recursion_limit` (default 50, a placeholder) bounds the loop; each tool round is about two steps. B3 tunes it on SQA dev so mean tokens per question are close to the multi-agent arms'. Hitting it is logged (`hit_recursion_limit`), and the agent still answers from what it found.
- `bench.py@answer` also runs the checker once on the final answer (`check_round0` in the log). This is for the faithfulness metrics only; it does not change the answer and is not in `budget_used` (`metrics_check_tokens` records it). The multi-agent arms now log `check_round0` and `validation_round0` too.

## Running

```bash
python scripts/try_single.py                                   # one question, single_nokg
python scripts/try_single.py "question" --variant single_kg --limit 60 --cutoff 2025-05

inspect eval astabench/sqa -T split=dev -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver src/litreview/pipeline/bench.py@answer -S variant=single_nokg -S recursion_limit=50 \
  --limit 2 --max-samples 1
```

## Tests

`python -m pytest tests/single tests/pipeline/test_bench.py`: offline, with a scripted agent driving the real tools, plus two tests of the real `create_react_agent` with a fake chat model.
