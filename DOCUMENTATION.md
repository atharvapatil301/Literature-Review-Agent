# Project Documentation

**Group 13: Multi-Agent Literature-Review Assistant with Knowledge-Graph Retrieval**

This document describes the final state of the repository: how it is organised, the shared contracts between agents, the interface and status of each component, and the results of both research questions. Sections 1–5 cover the whole system. Part 6 covers one component per section; the experiment results are in [6.5](#65-pipeline-runner-and-benchmark-harness).

---

## Contents

- [Project Documentation](#project-documentation)
  - [Contents](#contents)
  - [1. Project summary](#1-project-summary)
  - [2. Getting started](#2-getting-started)
  - [3. Repository structure](#3-repository-structure)
  - [4. Team workflow](#4-team-workflow)
  - [5. Shared foundations (everyone)](#5-shared-foundations-everyone)
    - [5.1 `schemas.py`: data contracts](#51-schemaspy-data-contracts)
    - [5.2 `state.py`: pipeline state](#52-statepy-pipeline-state)
    - [5.3 `llm.py`: one model for every agent](#53-llmpy-one-model-for-every-agent)
    - [5.4 Experimental-design rules every component must follow](#54-experimental-design-rules-every-component-must-follow)
  - [6. Components](#6-components)
    - [6.1 Writer agent](#61-writer-agent)
      - [Interface](#interface)
      - [Inside the Writer](#inside-the-writer)
      - [The `Draft` (what the checker receives)](#the-draft-what-the-checker-receives)
      - [Using the Writer in the pipeline](#using-the-writer-in-the-pipeline)
      - [Settings](#settings)
      - [Files](#files)
      - [Decisions already made](#decisions-already-made)
    - [6.2 Citation checker](#62-citation-checker)
      - [Contract with the Writer (agreed)](#contract-with-the-writer-agreed)
      - [Revision loop](#revision-loop)
      - [Using the checker in the pipeline](#using-the-checker-in-the-pipeline)
      - [How it works](#how-it-works)
      - [Final settings and limits](#final-settings-and-limits)
    - [6.3 Knowledge graph and Graph agent](#63-knowledge-graph-and-graph-agent)
      - [The KG agent (`src/litreview/kg/`)](#the-kg-agent-srclitreviewkg)
      - [The builder (`kg_builder/`)](#the-builder-kg_builder)
      - [The current graph (full build, 2026-12-09)](#the-current-graph-full-build-2026-12-09)
      - [The graph (what the Graph agent reads)](#the-graph-what-the-graph-agent-reads)
      - [How the proposal's traversals map onto this graph](#how-the-proposals-traversals-map-onto-this-graph)
      - [Tools in the proposal](#tools-in-the-proposal)
      - [Requirements from the rest of the system](#requirements-from-the-rest-of-the-system)
      - [Gaps between the builder and the proposal](#gaps-between-the-builder-and-the-proposal)
      - [Files](#files-1)
    - [6.4 Planner, Search agent, Reader](#64-planner-search-agent-reader)
    - [6.5 Pipeline runner and benchmark harness](#65-pipeline-runner-and-benchmark-harness)
      - [Benchmark setup and smoke tests (2026-12-15)](#benchmark-setup-and-smoke-tests-2026-12-15)
      - [Analysis scripts](#analysis-scripts)
      - [RQ2 status (2026-12-16)](#rq2-status-2026-12-16)
      - [RQ1 status (2026-12-16)](#rq1-status-2026-12-16)
    - [6.6 Single agent (RQ1 single-agent arms)](#66-single-agent-rq1-single-agent-arms)
      - [How it works](#how-it-works-1)
      - [Tools](#tools)
      - [What is shared with the multi-agent arms](#what-is-shared-with-the-multi-agent-arms)
      - [Budget, step limit and logging](#budget-step-limit-and-logging)
      - [Running it](#running-it)
      - [Files](#files-2)
      - [Status](#status)
  - [7. Decisions](#7-decisions)
  - [8. Change log](#8-change-log)

---

## 1. Project summary

We are building a multi-agent literature-review system and testing two research questions:

- **RQ1:** At the same budget, does a multi-agent system beat a single agent? (primary metric: ScholarQA-CS2 score)
- **RQ2:** Does a knowledge-graph (KG) tool improve paper-finding? (primary metric: PaperFindingBench `adjusted_f1_micro_avg`; secondary: LitSearch recall@5 and recall@20)

The code implements **four variants**: single-agent or multi-agent, each with or without the KG (`multi_kg`, `multi_nokg`, `single_kg`, `single_nokg`). Within each pair, only one thing changes. RQ2 was tested on `multi_kg` versus `multi_nokg`; the RQ1 test compared `multi_kg` with `single_kg`.

**Pipeline (multi-agent version):**

```
research query
   -> Planner        splits the query into sub-questions
   -> KG agent       finds candidate papers: KG search, then Semantic Scholar for poorly
                     covered sub-questions (KG condition), or Semantic Scholar only (non-KG)
   -> Reader         extracts evidence passages tied to paper IDs
   -> Writer         writes a cited answer
   -> Citation checker  verifies each claim against its cited passage
        -> if claims are flagged: back to the Writer for ONE revision
   -> answer
```

The KG agent replaces the proposal's separate Search and Graph agents, and the pipeline was built and run this way. Its `use_kg` flag is the only difference between the KG and non-KG conditions (see 6.3).

**Single-agent version** (the RQ1 baseline, see [6.6](#66-single-agent-rq1-single-agent-arms)): one ReAct agent does every step above itself, with the same tools and the merged instructions of every role, and its answer goes through the Writer's validator and renderer:

```
research query
   -> ReAct agent    plans, searches (KG and/or Semantic Scholar), reads evidence,
                     writes and checks its own citations, choosing the order itself
   -> final structured call (the Writer's draft schema) -> the Writer's citation validator
   -> answer
```

**Benchmarks and where each one reads from:**

| Benchmark | What it scores | Read from |
|---|---|---|
| PaperFindingBench | ranked paper list with verbatim evidence | `find_papers`: Planner → KG agent → PFB adapter, `{"output": {"results": [...]}}` |
| LitSearch | retrieval recall | the same `find_papers` output, filtered to the fixed 64,183-paper corpus by its own Inspect task |
| ScholarQA-CS2 | final cited answer | `answer`: the multi-agent pipeline or the single agent (`-S variant=...`), both rendered with `to_sqa_json` |

**Results** (test splits, paired bootstrap; details in [6.5](#rq2-status-2026-12-16)):

| Question | Comparison | Primary metric | Difference, 95% CI | Verdict |
|---|---|---|---|---|
| RQ1 | `single_kg` − `multi_kg`, 100 ScholarQA-CS2 questions | `global_avg` 0.793 vs 0.783 | +0.010 [−0.027, +0.047] | not supported; the single agent used 3.6× the tokens |
| RQ2 | `multi_kg` − `multi_nokg`, 267 PaperFindingBench queries | `adjusted_f1_micro_avg` 0.0574 vs 0.0545 | +0.0029 [−0.0043, +0.0097] | not supported |
| RQ2 (secondary) | the same arms, 597 LitSearch queries | recall@20 0.312 vs 0.296 | +0.0157 [−0.0157, +0.0469] | no effect |

Every reported run used `google_genai:gemini-3.5-flash-lite` as the backbone for all agents, at the provider's default temperature, with one run per task. `LITREVIEW_JUDGE_MODEL` was not set, so the citation checker's judge was the same model at temperature 0.

---

## 2. Getting started

**Requirements:** Python 3.10 or newer, Git.

```bash
git clone <repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -e ".[dev,google]"         # or [dev,anthropic] / [dev,openai]
cp .env.example .env                   # Windows: copy .env.example .env
python -m pytest -v
```

**Fill in `.env`:**

```
LITREVIEW_MODEL=google_genai:<gemini-model-name>   # format: provider:model-name
LITREVIEW_TEMPERATURE=                             # optional; empty = provider default
GOOGLE_API_KEY=your-key
```

Provider prefixes: `google_genai` (Google AI Studio key), `anthropic`, `openai`. A Gemini model name **without** a prefix makes LangChain try Google Vertex AI instead, which needs a Google Cloud project. Always include the prefix.

**Benchmark harness:** add the `bench` extra (`pip install -e ".[dev,google,bench]"`). It installs `astabench==0.5.4`, which pins `inspect-ai 0.3.203` and `httpx 0.28.x`; run the tests after installing. Both benchmark datasets are gated: accept <https://huggingface.co/datasets/allenai/asta-bench> and set `HF_TOKEN` and `HF_ACCESS_TOKEN` in `.env`. See [6.5](#65-pipeline-runner-and-benchmark-harness).

**Only if you run the Reader or the single agent:** add the `reader` extra (`pip install -e ".[dev,google,reader]"`) and set `CLOUDFLARE_API_TOKEN` and `COHERE_API_KEY` in `.env`. Passage retrieval also needs `rank-bm25` (in the `dev` and `reader` extras); without it, it fails with `No module named 'rank_bm25'`.

**Only if you run the KG agent:** add the `kg` extra (`pip install -e ".[dev,google,kg]"`), start the graph (see [6.3](#63-knowledge-graph-and-graph-agent)), and set `NEO4J_PASSWORD` (and optionally `S2_API_KEY`) in `.env`.

**Only if you build the knowledge graph:** `kg_builder/` is a separate project with its own environment (uv, Python 3.12, an NVIDIA GPU, Docker for Neo4j). It does not use the `.venv` above, and the root `python -m pytest` does not run its tests. See [6.3](#63-knowledge-graph-and-graph-agent) and `kg_builder/DOCUMENTATION.md`.

---

## 3. Repository structure

```
.
├── DOCUMENTATION.md          this file
├── README.md                 short setup guide and status table
├── pyproject.toml            package definition, dependencies, pytest config
├── .env.example              template for .env (copy it; never commit .env)
├── .gitignore                keeps secrets, data, caches and run logs out of git
├── src/litreview/
│   ├── schemas.py            SHARED: data contracts between all agents
│   ├── state.py              SHARED: LangGraph pipeline state
│   ├── llm.py                SHARED: model factory (one model for every agent)
│   ├── planner/              Planner: decomposes the query into at most 3 sub-questions
│   ├── kg/                   KG agent (retrieval with corrective API fallback); reads the graph kg_builder builds
│   ├── reader/               Reader agent (see src/litreview/reader/README.md)
│   ├── writer/               Writer agent
│   ├── checker/              Citation checker (see src/litreview/checker/README.md)
│   ├── single/               Single agent for the RQ1 single-agent arms (see src/litreview/single/README.md)
│   └── pipeline/             full multi-agent graph, date filter, caches, Inspect solvers and the LitSearch task
├── tests/                    one folder per component: planner, kg, reader, writer, checker, single, pipeline
├── scripts/                  try_*: run one component by hand; eval_*, bench_*, validate_judge,
│                             paper_numbers: evaluation and analysis (see 6.5)
└── kg_builder/               offline KG builder: S2ORC -> Neo4j (separate uv project, see 6.3)
```

`kg_builder/` is the one exception to the rules below: it is a standalone batch pipeline with GPU-only dependencies (torch for CUDA 12.8, GLiNER), so it keeps its own `pyproject.toml`, `uv.lock`, tests and `.gitignore`, and is not part of the `litreview` package. Code that runs during a task (the KG agent) goes in `src/litreview/kg/` as usual and talks to the finished graph through Neo4j, never by importing `kg_builder`.

**Rules for new components:**

- Put your code in `src/litreview/<component>/` with an `__init__.py` that exports the functions others should call.
- Put your tests in `tests/<component>/` (add an empty `__init__.py` there too).
- Import shared code as `from litreview.schemas import ...`, never by copying definitions.

---

## 4. Team workflow

- **Never push to `main`.** Create a branch (`<component>/<what>`, e.g. `checker/verify-claims`), open a pull request, and get one review before merging.
- **Changes to `schemas.py` or `state.py` need a review from everyone they affect.** These files are the contracts between agents; a careless change breaks other people's code.
- **Keep secrets and data out of git.** API keys go in `.env`. S2ORC, the KG and caches go in `data/`, which is ignored. `kg_builder/` keeps its working data in `work/`, `out/` and `neo4j/` and its secrets in `kg_builder/.env`; its own `.gitignore` excludes all of them.
- **Run `python -m pytest -v` before every pull request.** All tests must pass. If you changed `kg_builder/`, also run `cd kg_builder && uv run pytest`.
- **Write tests that don't need an API key.** Use fake models or mock data (see `tests/writer/` for examples), so tests are fast, free and run for everyone.

---

## 5. Shared foundations (everyone)

### 5.1 `schemas.py`: data contracts

Every object that passes between agents is a Pydantic model defined here.

| Model | Produced by | Used by | Purpose |
|---|---|---|---|
| `SubQuestion` | Planner | KG agent, Reader, Writer | `sq_id`, `text` |
| `CandidatePaper`, `PaperSection` | KG agent (both conditions) | Reader, PaperFindingBench, LitSearch | one ranked record per paper: `corpus_id`, `title`, `abstract`, `sq_ids` (primary first), `score` (reciprocal rank fusion), `paths` (how it was found; KG-sourced = any path other than `s2_search`), `sections` (full text from the KG, rebuilt from its chunks; empty for papers found only through Semantic Scholar). The list order is the rank |
| `Passage` | Reader's `get_evidence` tool | Reader, (checker) | one scored passage: `corpus_id`, `title`, `section`, `text`, `offsets`, `score` |
| `RankedPaper` | Reader | metrics | deduplicated candidates re-ranked against the main query |
| `EvidenceSpan` | Reader | Writer | one passage: `corpus_id`, `title`, `section`, `text`, `offsets`, `sq_id` |
| `Draft` | Writer | Citation checker, renderer | the cited answer, claim by claim (see 6.1) |
| `Claim`, `Section`, `EvidenceRef` | Writer | Citation checker | parts of a `Draft` |
| `ValidationReport`, `RevisionReport` | Writer | metrics | structural checks and what a revision changed |
| `Usage` | every LLM-using agent | budget, metrics | `input_tokens`, `output_tokens`, `latency_s` |
| `CheckReport`, `CheckResult`, `CitationCheck` | Citation checker | Writer, metrics | verdicts per claim and per citation |
| `PackedSpan`, `PackedEvidence`, `LLMDraft`, `LLMRevision`, ... | Writer (internal) | Writer | internal to the Writer; others can ignore them |

There is one **candidate paper** model, `CandidatePaper`, agreed between the KG agent and the Reader (2026-12-14). It replaced the KG agent's `Candidate`/`CandidatePassage` and the Reader's earlier per-(paper, sub-question) proposal. The KG agent hands over full text, not pre-selected passages, because the Reader searches the text itself, including a stronger second search with rewritten queries.

### 5.2 `state.py`: pipeline state

`PipelineState` is the shared LangGraph state, one record per query.

| Field | Written by | Notes |
|---|---|---|
| `query_id`, `query` | runner | input |
| `budget_used` | every agent | each agent returns **only its own** usage, e.g. `{"tokens": 812, "tool_calls": 3}`; a reducer sums them |
| `sub_questions` | Planner | |
| `candidates` | KG agent | ranked `list[CandidatePaper]` in both conditions; the Reader reads it. The Semantic Scholar and arXiv responses behind it come through the shared disk request cache (see 5.4) |
| `insertion_date` | runner | benchmark cutoff (`"2025-05"` or `"2025-06-01"`); the date filter drops candidates published on/after it |
| `date_filter_counts` | date filter | `kept`, `dropped`, `unknown`; log it with the run |
| `read_papers` | Reader | list of `RankedPaper`: candidates deduplicated and re-ranked against the main query |
| `evidence` | Reader | list of `EvidenceSpan` |
| `draft` | Writer | latest draft |
| `draft_history` | Writer | every draft, appended; `draft_history[0]` is the round-0 draft used for the citation-faithfulness metric |
| `check_report` | Citation checker | latest report |
| `check_history` | Citation checker | every report, appended; `check_history[0]` is the round-0 report used for the citation-faithfulness metric |
| `revision_count` | Citation checker | revisions granted; the checker also checks `draft.revision` and the number of check rounds |

### 5.3 `llm.py`: one model for every agent

```python
from litreview.llm import get_chat_model
llm = get_chat_model()   # reads LITREVIEW_MODEL and LITREVIEW_TEMPERATURE from .env
```

Every agent must get its model this way, never by creating a model directly. Then switching the backbone is one line in `.env`, and the "same model in every condition" rule holds automatically.

### 5.4 Experimental-design rules every component must follow

These come from the proposal. Breaking one makes the comparison invalid.

1. **The same model, decoding settings and prompts in all four variants.** Use `get_chat_model()`, and keep prompts as constants in code.
2. **Expose your agent's instructions as one constant** (for example, the Writer's `WRITER_INSTRUCTIONS`). The single-agent variant merges all role instructions into one prompt, so it needs to import them. It does so in `ROLE_INSTRUCTIONS` (`src/litreview/single/prompts.py`), so changing a role's constant also changes the single agent's prompt, and a test fails if a role's text is missing from it.
3. **Report every token and tool call** through `budget_used`. All conditions run under the same per-task cap. *In the final runs:* no cap was enforced (`make_checker_node` gets no `token_budget`); tokens and tool calls are logged per sample instead, and the RQ1 result reports them for each arm.
4. **Search results are cached per query** in the non-KG runs and replayed in the KG runs, so the KG comparison sees identical candidate papers. *Implemented as:* a disk cache of successful Semantic Scholar and arXiv responses that every arm shares, plus a per-query planner cache, so both arms get the same sub-questions and the same response to any identical request (see 6.5).
5. **The KG is built once and frozen** before any run. During a task, new papers go to a per-task overlay that is discarded afterwards. *In the final runs:* the agents only read the graph, so it stayed frozen; the overlay was not implemented.
6. **Be deterministic wherever possible**: same input, same output order, same IDs. The Writer's packer relies on this.
7. **Develop on validation splits and freeze everything** before running test splits once.

---

## 6. Components

### 6.1 Writer agent

**Status: done** (code and tests), and part of the pipeline (6.5). Its validator and renderer also format the single agent's answer (6.6). Every run used the default settings below; none was tuned on the dev split.

**What it does:** takes the evidence from the Reader and writes a cited answer, one claim per sentence, where every factual claim cites evidence IDs. It uses **no tools**. On a second call with the checker's report, it fixes only the flagged claims.

#### Interface

| | |
|---|---|
| **Reads from state** | `query_id`, `query`, `sub_questions`, `evidence`; in revision also `draft` and `check_report` |
| **Writes to state** | `draft`, `draft_history`, `budget_used` |
| **Output for the checker** | `Draft` (claim-level; see below) |
| **Output for ScholarQA-CS2** | `to_sqa_json(draft)` |
| **Does not run on** | PaperFindingBench |

#### Inside the Writer

```
pack_evidence -> generate -> validate_citations   (first draft)
                          \-> apply_revision      (revision)
```

1. **Evidence packer** (`packer.py`, no LLM). Removes duplicate spans, groups them by sub-question, trims to the token budget round-robin so no sub-question is starved, and gives each span a short ID (`E1`, `E2`, ...). Deterministic, so a revision sees the same IDs.
2. **Generator** (`llm_generator.py`). One structured-output LLM call (`LLMDraft`, or `LLMRevision` in revise mode), with one retry if the output can't be parsed. If every attempt fails, it returns an empty draft marked `WRITER_ERROR` instead of crashing the run.
3. **Citation validator** (`validator.py`, no LLM). Checks **structure, not meaning**: removes cited IDs that don't exist but records them (`dropped_ids`, `invalid_reference_rate`, computed on the raw output); lists factual claims with no citation (`uncited_claims`); turns a "transition" that carries citations into a "claim" so it gets checked. It also assigns claim IDs (`C1`, `C2`, ...) and attaches the full evidence text for each cited ID.
4. **Revision** (`revision.py`). The model returns a patch, one `revise` or `delete` entry per flagged claim, and code applies it. Unflagged claims keep their exact ID, text and citations, and IDs are never renumbered. The limit of one revision is enforced in code.
5. **Renderer** (`renderer.py`). Turns a `Draft` into ScholarQA-CS2 JSON. Validated against AstaBench's official schema.

#### The `Draft` (what the checker receives)

```json
{
  "query_id": "sqa_042",
  "revision": 0,
  "sections": [
    {"section_id": "S1", "title": "...", "sq_ids": ["SQ1"],
     "claims": [
       {"claim_id": "C1", "text": "One sentence.", "type": "claim", "evidence_ids": ["E1", "E3"]},
       {"claim_id": "C2", "text": "A framing sentence.", "type": "transition", "evidence_ids": []}
     ]}
  ],
  "evidence": {
    "E1": {"corpus_id": "...", "title": "...", "section": "...", "offsets": [0, 80], "text": "exact span"}
  },
  "gaps": ["SQ3: no evidence on ..."],
  "validation": {"raw_citation_count": 2, "dropped_ids": [], "uncited_claims": [],
                 "reclassified_transitions": [], "invalid_reference_rate": 0.0},
  "usage": {"input_tokens": 673, "output_tokens": 208, "latency_s": 4.8},
  "revision_report": null
}
```

- `type: "claim"` states a fact and must be checked. `type: "transition"` states no fact and can be skipped.
- `evidence` contains only the IDs actually cited, with the exact span text, so the checker needs no extra lookup.
- `revision_report` is filled in only on revision 1: `flagged`, `revised`, `deleted`, `unrevised`, `ignored`.

#### Using the Writer in the pipeline

```python
from litreview.llm import get_chat_model
from litreview.writer import (build_writer_graph, make_llm_generator,
                              make_writer_node, should_revise, to_sqa_json)

writer_node = make_writer_node(build_writer_graph(make_llm_generator(get_chat_model())))
# add writer_node as a node in the pipeline graph

# after the checker:   go back to "writer" if should_revise(state) else finish
# final answer:        to_sqa_json(state["draft"])
```

`make_writer_node` decides the mode by itself: it writes a first draft when there is no draft yet, revises when there is a draft and a check report, and does nothing once the revision limit is reached.

#### Settings

| Setting | Where | Default | Notes |
|---|---|---|---|
| Model, temperature | `.env` | none | shared by all agents |
| `max_evidence_tokens` | `build_writer_graph(...)` | 12,000 | the same in every run and condition; not tuned |
| `revise_labels` | `build_writer_graph(...)` | `("partial", "unsupported")` | which checker labels trigger a revision |
| `include_gaps` | `to_sqa_json(...)` | `False` | whether gap notes appear in the final answer |

#### Files

| File | Purpose |
|---|---|
| `writer/graph.py` | LangGraph subgraph and the pipeline node wrapper |
| `writer/packer.py` | evidence packing |
| `writer/prompts.py` | `WRITER_INSTRUCTIONS`, `REVISION_INSTRUCTIONS` and message builders |
| `writer/llm_generator.py` | real LLM generator |
| `writer/stub_generator.py` | fake generator for tests (no API key) |
| `writer/validator.py` | structural citation checks, building the `Draft` |
| `writer/revision.py` | revision logic, `should_revise`, `MAX_REVISIONS` |
| `writer/renderer.py` | ScholarQA-CS2 output |
| `scripts/try_writer.py` | write a draft from mock evidence with a real model |
| `scripts/try_revision.py` | plant two errors and watch the revision fix them |
| `scripts/try_render.py` | print the ScholarQA-CS2 JSON |

#### Decisions already made

- The Writer does not run on PaperFindingBench (RQ2 is scored on the retrieval output).
- Citations use short local IDs (`E1`...) inside the Writer; the renderer converts them to per-paper numbers (`[1]`...) for ScholarQA-CS2.
- The revision prefers re-citing over deleting: "unsupported" means the cited passage doesn't support the claim, not that the claim is false.
- Gap notes are kept in the `Draft` but left out of the final answer by default.

---

### 6.2 Citation checker

**Status: done** (code and tests). Folder: `src/litreview/checker/`, tests in `tests/checker/`. Full details, judge validation results and open decisions: [`src/litreview/checker/README.md`](src/litreview/checker/README.md).

**What it must do:** for each factual claim in a `Draft`, decide whether its cited passages support it, and return a `CheckReport`.

#### Contract with the Writer (agreed)

- **Input:** a `Draft`. Use `draft.evidence[eid].text` as the span. The proposal's `verify_citation(claim, corpus_id, span)` tool can work directly from that; `get_evidence` is available if more context is needed.
- **Output:** a `CheckReport` with:
  - `query_id` and `revision` equal to the draft's. The Writer rejects a report that doesn't match.
  - one `CheckResult` per `type: "claim"`, with:
    - `label`: do all cited spans **together** support the claim? (feeds citation recall)
    - `per_citation`: does each span **on its own** support it? (feeds citation precision)
    - `rationale`: a short note. The Writer shows this to the model during revision, so make it specific ("E3 is about ALCE, not citation-graph traversal").
  - `usage`: tokens used.
- **Skip** `type: "transition"` claims.
- Claims listed in `draft.validation.uncited_claims` have nothing to check; count them as `unsupported`.

#### Revision loop

1. Round 0: check the draft. If anything is flagged, the pipeline sends it back to the Writer.
2. Round 1: check the revised draft (`revision: 1`). It goes to the final answer either way.

#### Using the checker in the pipeline

```python
from litreview.checker import CitationChecker, LLMVerifier, make_checker_node, route_after_check
from litreview.checker.judge_llm import get_judge_model

checker_node = make_checker_node(CitationChecker(LLMVerifier(get_judge_model())),
                                 token_budget=None)        # optional per-query cap; the runs used none
# after the checker: "revise" -> writer, "done" -> finish
g.add_conditional_edges("checker", route_after_check, {"revise": "writer", "done": END})
```

`route_after_check` and the Writer's `should_revise` make the same choice with the default revise labels (tested), so either works; `route_after_check` also respects `token_budget`.

#### How it works

- One judge call per cited span (`per_citation`). The claim label reuses it when there is one citation, is `supported` if any single span supports the claim, and otherwise comes from one joint call with all spans.
- The judge is an LLM prompted as a strict, evidence-only verifier (`CHECKER_INSTRUCTIONS`), which returns a rationale and a label. Span numbers in rationales are rewritten to E-IDs, so the Writer's revision prompt can use them.
- Unparseable judge output is retried once. After that the claim is labelled `unsupported` with `judge_error` set, and counted in `judge_errors`. API errors are raised, not turned into labels.
- Writes `check_report`, appends to `check_history`, and adds `{"tokens", "tool_calls"}` to `budget_used`.
- Metrics (`checker/metrics.py`): round-0 citation recall, simplified-ALCE citation precision, the invalid-reference rate (from the Writer's `ValidationReport`), and `cohen_kappa` for judge validation.

#### Final settings and limits

- `partial` triggers a revision (`revise_labels` in the Writer), and the checker flags it too.
- The judge model can be fixed separately from the backbone with `LITREVIEW_JUDGE_MODEL` (it falls back to `LITREVIEW_MODEL`). The judge is also the evaluation instrument, so it should not change when the backbone does. In the reported runs it was not set, so the judge was the backbone (`gemini-3.5-flash-lite`) at temperature 0. The backbone was the same in every arm, so the arms were judged by the same instrument.
- The judge has been validated only on the small made-up dev and held-out sets in the checker README. The planned check against 100 hand-labelled claim–passage pairs (`scripts/validate_judge.py`, Cohen's κ) is not in the repository.

---

### 6.3 Knowledge graph and Graph agent

**Status:** the **KG builder is done** (code and tests, in `kg_builder/`), and the **full graph is built**: 200,000 papers, imported into Neo4j on 2026-12-09 with every constraint and full-text index online and all six sanity checks at 0 (see [The current graph](#the-current-graph-full-build-2026-12-09)). The builder fixes made during the full run are merged (PR #12). The **KG agent is implemented** (`src/litreview/kg/`, offline tests in `tests/kg/`); its Cypher queries were checked against the live graph (Neo4j 5.26.34). It hands candidates to the Reader as `CandidatePaper` (5.1), and it ran end to end in every benchmark run in 6.5. All of those runs read this build, which the agents never write to; `./import.sh` rebuilds the database from the builder's CSV output.

**What it must do (from the proposal):** build a graph of papers and concepts from S2ORC, linked by citation, shared-concept and similarity edges. In the KG condition, the Graph agent takes the Search agent's candidates, adds them to the graph, traverses it to find more papers, and re-ranks the candidates. The KG agent below implements the retrieval part as one agent; adding papers to the graph is deferred.

#### The KG agent (`src/litreview/kg/`)

One LangGraph subgraph, wrapped as one pipeline node like the Writer. The LLM only parses sub-questions and grades hits; every graph query is fixed, parameterised, read-only Cypher.

```
parse --use_kg--> kg_search -> grade --all covered--> enrich -> format
  |                               \--some low------> api_search --^
  \--use_kg=False-----------------------------------> api_search
```

1. **parse:** one LLM call turns each sub-question into search keywords and entity names (falls back to the whole query as `SQ0` when there are no sub-questions). A reply whose `sq_id`s do not match the supplied sub-questions logs a warning naming them; the missing ones keep their own text as keywords.
2. **kg_search** (KG condition): seeds from `paper_ft` and `entity_ft`, one hop over `cites`, `cited_by`, `coupled` and `concept`, a fused score, the top `top_k` papers, then one `sections` query for the full text of every KG paper in any top-k list (rebuilt from its chunks, offsets exact).
3. **grade** (KG condition): one LLM call per sub-question keeps the relevant hits. The paper must study the same kind of system, domain or population as the sub-question, not merely share its topic. A sub-question with fewer than `min_relevant` relevant papers is *low*.
4. **api_search:** Semantic Scholar search for each low sub-question (every sub-question in the non-KG condition).
5. **enrich:** resolves cited works outside the graph through Semantic Scholar (by DOI, arXiv id or exact title) and fills missing abstracts from arXiv. Papers with no `corpus_id` are dropped and counted in the log.
6. **format:** reciprocal rank fusion over every per-sub-question list, deduplicated by `corpus_id`, then by normalised title (a preprint and its published version share a title but not an id; the copies merge, keeping the higher score with both sub-question lists and the first non-empty abstract/full text), sorted by score, then `corpus_id`.

| | |
|---|---|
| **Reads from state** | `query`, `sub_questions` |
| **Writes to state** | `candidates` (`list[CandidatePaper]`, see 5.1), `budget_used` (LLM tokens; tool calls = Cypher queries + HTTP requests) |

```python
from litreview.kg import build_kg_graph, make_kg_node
from litreview.kg.apis import ArxivClient, S2Client
from litreview.kg.neo4j_client import Neo4jKG
from litreview.llm import get_chat_model

kg = Neo4jKG.connect(uri, user, password)   # raises if Neo4j is unreachable
kg_node = make_kg_node(build_kg_graph(get_chat_model(), kg, S2Client(api_key), ArxivClient(),
                                      use_kg=True, top_k=20, min_relevant=3))
# non-KG condition: build_kg_graph(llm, None, S2Client(api_key), ArxivClient(), use_kg=False)
```

**Settings:** `top_k` and `min_relevant` are arguments of `build_kg_graph`. The search constants (`SEED_K`, `EXPAND_LIMIT`, `MAX_DF`, `COUPLED_NORM`, `EXPAND_DECAY`, `GRADE_ABSTRACT_CHARS`, `MAX_TITLE_LOOKUPS`, `RRF_K`) live at the top of `kg/graph.py`; tune them on the dev split, then freeze them (5.4). `PARSE_INSTRUCTIONS` and `GRADE_INSTRUCTIONS` are exported for the single-agent variant.

**Errors:**

- Neo4j unreachable in a KG run raises. Falling back to the API would silently turn it into a non-KG run.
- Semantic Scholar or arXiv 429, 5xx or timeout: three retries with 1/2/4 s backoff (honouring `Retry-After`), then the call is skipped and logged. Every request, retries included, is spaced at least 1.1 s (Semantic Scholar: 1 request per second per key across all endpoints, plus a margin for network jitter) or 3 s (arXiv) after the previous one. Share one `S2Client` across all queries in a process; the spacing is per instance.
- A 401 or 403 (a rejected API key) raises instead of returning empty results.
- Unparseable LLM output is retried once. A failed parse uses the sub-question text as keywords; a failed grade keeps all hits and also searches the API.

#### The builder (`kg_builder/`)

An offline batch pipeline that turns about 200,000 S2ORC computer-science papers (English, with a DBLP or ACL id and an abstract) into a Neo4j 5.26 graph, using pretrained models only (GLiNER-relex for entities and relations, a MiniLM NLI cross-encoder for claims, MiniLM embeddings for entity merging and themes). It runs once; the agents only read its output.

```
HF shards -> select_papers.py -> extract.py -> build_graph.py -> out/*.csv.gz -> import.sh -> Neo4j (Docker, container "kg")
             CPU, network        GPU           GPU (MiniLM)      23 files
```

Every stage reads only the previous stage's files and resumes where it stopped. `kg_builder/DOCUMENTATION.md` has step-by-step instructions for a first-time user (installing, a 200-paper trial run, querying the graph, the full GPU VM run) and explains how the code works.

```bash
cd kg_builder
uv sync                                    # own env: Python 3.12, torch for CUDA 12.8
printf 'HF_TOKEN=hf_...\nNEO4J_PASSWORD=change-me-8+chars\n' > .env   # gitignored
uv run pytest                              # ~300 offline tests, no GPU or network, ~5 s
./preflight.sh                             # whole gate on 200 papers (GPU + Docker), ~3 min
```

After `./import.sh` the graph is served at `bolt://localhost:7687` (browser: `http://localhost:7474`, user `neo4j`, password `NEO4J_PASSWORD`).

#### The current graph (full build, 2026-12-09)

| Node | Count |
|---|---|
| `:Paper` | 200,000 |
| `:ExternalWork` | 1,806,134 |
| `:Author` | 506,019 |
| `:Section` | 1,038,718 |
| `:Chunk` | 1,773,637 |
| `:Entity` | 5,788,535 |
| `:Claim` | 412,666 |
| `:Theme` | 220 (20 coarse, 200 fine) |
| **All nodes / relationships** | **11,525,929 / 53,448,759** |

Largest relationship types: `MENTIONED_IN` 14,094,449, `CITES` 5,229,453, `CO_MENTIONED` 1,605,997, `COUPLED` 717,746.

Integrity: all 7 uniqueness constraints and the 3 full-text indexes are ONLINE, and every query in `checks.cypher` returns 0. One paper has no chunks: the extraction parts were cut before the duplicate below was dropped, so the 200,000th distinct paper was never extracted.

Fixes made during the full run (on `kg/add-builder`):

- **Duplicate papers.** S2ORC holds some `corpus_id`s in two shards. `extract.load_table` keeps the first copy, so the graph has exactly 200,000 distinct papers, and `build_graph.load_inputs` reads a paper that was extracted twice from its first part only.
- **Author IDs.** S2ORC author strings carry email and affiliation lines after the name. The author ID is now the first line without emails, and "names" over 100 characters (`MAX_AUTHOR_CHARS`) are dropped as junk. Before, the longest ID was 21,505 bytes, over Neo4j's range-index key limit (8,164 UTF-8 bytes, measured on 5.26), so `schema.cypher` stopped at the `author_id` constraint and the later constraints were never created. The fix also merges people split by affiliation: 810,152 author IDs became 506,019.
- **Missing constraints are caught.** `checks.cypher` now counts a uniqueness constraint that `schema.cypher` failed to create as a violation.

#### The graph (what the Graph agent reads)

| Node | Key | Properties |
|---|---|---|
| `:Work:Paper` | `work_id` = `s2:<corpus_id>` | title, abstract, doi, arxiv_id, acl_id |
| `:Work:ExternalWork` | `work_id` = `doi:…`, `arxiv:…` or `t:<hash>` | title, doi, arxiv_id (a cited work outside the paper set) |
| `:Author` | `author_id` = `a:<normalized name>` | name (first line of the S2ORC author string, emails removed; same name = same node) |
| `:Section`, `:Chunk` | `s2:<cid>#s<i>`, `s2:<cid>#c<i>` | section_type, heading / text, start, end |
| `:Entity:<Method\|Task\|Dataset\|Metric\|Model>` | `entity_id` = `e:<normalized name>` | name, aliases, df (number of papers) |
| `:Claim` | `claim_id` = `s2:<cid>#k<i>` | text, type (contribution, finding, limitation, future_work), score |
| `:Theme` | `th0:<n>` (coarse) or `th1:<n>` (fine) | label, level, size |

| Relationship | Direction | Properties |
|---|---|---|
| `CITES` | Paper → Paper or ExternalWork | method (how the reference was resolved: DOI, arXiv or title) |
| `COUPLED` | Paper – Paper | weight, shared (bibliographic coupling: number of shared references) |
| `AUTHORED` | Author → Paper | position |
| `HAS_SECTION`, `HAS_CHUNK`, `NEXT_CHUNK` | Paper → Section → Chunk → Chunk | |
| `MENTIONED_IN` | Entity → Paper | score, quote, start, end (best mention per paper) |
| `MENTIONS` | Chunk → Entity | |
| `USED_FOR`, `EVALUATED_ON`, `COMPARED_WITH`, `TRAINED_ON`, `PART_OF`, `SUBCLASS_OF` | Entity → Entity | score, paper_id, chunk_id, quote |
| `CO_MENTIONED` | Entity – Entity | count (papers) |
| `MAKES`, `EVIDENCED_BY`, `ABOUT` | Paper → Claim → Chunk; Claim → Entity | |
| `IN_THEME`, `PARENT_OF` | Paper → Theme; Theme → Theme | |

Full-text indexes: `paper_ft` (title, abstract), `chunk_ft` (text), `entity_ft` (name, aliases).

**IDs:** a paper's `corpus_id` is its `work_id` without the `s2:` prefix, which is the S2ORC `corpus_id` that PaperFindingBench and `EvidenceSpan.corpus_id` use. Only `:Paper` nodes have one; `:ExternalWork` nodes cannot be returned as candidates without a lookup.

#### How the proposal's traversals map onto this graph

| `kg_expand` edge type | Cypher pattern | Notes |
|---|---|---|
| `cites` | `(seed:Paper)-[:CITES]->(p:Paper)` | |
| `cited_by` | `(p:Paper)-[:CITES]->(seed:Paper)` | |
| `shares_concept` | `(seed:Paper)<-[:MENTIONED_IN]-(e:Entity)-[:MENTIONED_IN]->(p:Paper)` | weight rare entities higher (`e.df`) |
| `similar_to` | `(seed:Paper)-[:COUPLED]-(p:Paper)` or a shared fine `:Theme` | **there is no embedding-similarity edge**; the KG agent uses `COUPLED` (see 7) |

For `kg_rank`, the full-text indexes give query relevance (`CALL db.index.fulltext.queryNodes('paper_ft', $query)`).

#### Tools in the proposal

| Tool | Read/Write | Input | Returns |
|---|---|---|---|
| `extract_concepts` | read | `corpus_id`, abstract | list of `{concept, type}` (methods, datasets, tasks) |
| `kg_upsert` | write (Graph agent only) | paper records with concepts and references | counts of nodes and edges added, new IDs |
| `kg_expand` | read | `seed_ids`, `edge_types` (`cites`, `cited_by`, `shares_concept`, `similar_to`), `hops`, `limit` | candidate papers **with the edge path that reached each** |
| `kg_rank` | read | `seed_ids`, `candidate_ids`, query | ranked list of `{corpus_id, score}` |

The proposal exposes `kg_upsert`, `kg_expand` and `kg_rank` over MCP; `extract_concepts` stays internal to the Graph agent. The KG agent implements `kg_expand` and `kg_rank` as fixed Cypher inside its subgraph, not as MCP tools; `kg_upsert` and `extract_concepts` are deferred.

#### Requirements from the rest of the system

- **Output:** write `ranked_candidates` to the state. Define a candidate model in `schemas.py` together with the Search agent owner, since both produce candidate lists. It should include `corpus_id`, `score`, and where the paper came from (`search_corpus` or `kg_expand`, plus the edge path). *Deviation:* the KG agent writes `candidates` as `list[CandidatePaper]`, whose `paths` record where each paper came from; `ranked_candidates` was removed.
- **Log edge paths.** The "KG-sourced share" metric counts papers that entered through `kg_expand`, computed from the logged paths.
- **Freeze the KG** before any run. Use a per-task overlay for new papers and discard it after each task, so results don't depend on task order. *The KG agent only reads, so the graph stays frozen; the overlay is deferred.*
- **Use the cached search results** as input, so KG and non-KG runs start from identical candidates. *Deviation:* there is no separate Search agent. Both conditions call Semantic Scholar through the shared disk request cache, and the planner cache gives both the same sub-questions (5.4, 6.5).
- Use paper IDs that match S2ORC `corpus_id` (PaperFindingBench gold papers use the same IDs).
- Report token and tool-call usage through `budget_used`.
- Connect to Neo4j with the official `neo4j` Python driver (add it as an optional dependency of `litreview`), with the URI and password in the root `.env`. Do not import `kg_builder` code at runtime: it pulls in torch and GPU models.

#### Gaps between the builder and the proposal

- **No write path.** The builder bulk-imports a frozen database; nothing yet implements `kg_upsert` or the per-task overlay (deferred; the KG agent only reads).
- **`extract_concepts` at run time.** The builder's entity model (GLiNER-relex) needs a GPU and torch. Overlay papers need either the same model inside the Graph agent or a cheaper extractor whose output matches the graph's entity names (`e:<normalized name>`).
- **Coverage.** Only papers with a DBLP or ACL id are in the graph, and many references end at an `ExternalWork` (only about 3% of references have a DOI and 6.5% an arXiv id). Search results outside the 200k papers have no node until they are upserted.
- **Noise.** Extraction is zero-shot, so entities, relations and theme labels are noisy (see "Limitations" in `kg_builder/README.md`).

#### Files

| File | Purpose |
|---|---|
| `kg_builder/select_papers.py` | download shards, keep CS papers, build cleaned text (the only step that uses the network) |
| `kg_builder/extract.py` | chunking, GLiNER entities and relations, claims; writes resumable parts |
| `kg_builder/claims.py` | claim cue phrases checked by the NLI model |
| `kg_builder/textutils.py` | text cleaning, sentence splitting, chunking (no ML imports) |
| `kg_builder/build_graph.py` | entity merging, citation resolution, coupling, themes, co-mentions; validates and writes the 23 CSVs |
| `kg_builder/config.py` | every threshold, model ID, path and size |
| `kg_builder/import.sh`, `schema.cypher` | Neo4j bulk import, constraints, full-text indexes |
| `kg_builder/preflight.sh`, `checks.cypher` | the gate: tests, 200-paper run, resume check, import, six sanity checks |
| `kg_builder/tests/` | offline unit, contract and source-scan tests; `-m gpu` runs golden tests against the real models |
| `src/litreview/kg/graph.py` | KG agent: nodes, routing, `build_kg_graph`, `make_kg_node`, search constants |
| `src/litreview/kg/neo4j_client.py` | read-only Cypher (seeds, expansion, full-text sections) and Lucene escaping; `neo4j` imported lazily |
| `src/litreview/kg/apis.py` | Semantic Scholar and arXiv clients with retry and rate limiting |
| `src/litreview/kg/prompts.py` | `PARSE_INSTRUCTIONS`, `GRADE_INSTRUCTIONS` and the LLM output schemas |
| `tests/kg/` | offline tests with fakes and `httpx.MockTransport`; no keys, no Neo4j |

---

### 6.4 Planner, Search agent, Reader

**Status:** Planner (`src/litreview/planner/`) and Reader (`src/litreview/reader/`) are built and in the pipeline. Search is done by the KG agent (see 1 and 6.3). The Writer depends directly on the Reader.

| Agent | Must produce | Notes |
|---|---|---|
| **Planner** | `sub_questions`: list of `SubQuestion` with IDs `SQ1`, `SQ2`, ... | **Built** (`src/litreview/planner/`). No tools. **Decompose each query into at most 3 sub-questions** (the prompt must say so): the Reader retrieves and checks evidence per sub-question, so each extra one costs rerank calls and judge tokens. Each sub-question must name the query's subject (no "it" or "this"), because the KG grader and the Reader's search read a sub-question without the query. **A question that compares items gets one sub-question per item and no separate "compare A and B" one** (that extra one overlapped the others and cost a fallback search and duplicate evidence); use only as many sub-questions as the question needs rather than padding to 3. The Writer falls back to the whole query (`SQ0`) if this is empty. Live check in `scripts/eval_planner.py`, before and after these rules on `gemini-3.5-flash-lite` (2 runs per case): comparison sub-questions [3,2] -> [2,2] with 0 naming both items, top-5 candidate overlap 5 and 3 -> 0 and 1, 40-56 candidates -> 8 per query |
| **Search agent** | `candidates` | not a separate agent: the KG agent with `use_kg=False` does the search (see 6.3) |
| **Reader** | `evidence`: list of `EvidenceSpan` | tool: `get_evidence`. **Must set `sq_id`** on every span (the sub-question it was retrieved for) and include the paper `title`, because the Writer has no tools to look anything up. **Built**: dedup, hybrid retrieval (Cloudflare embeddings + BM25, RRF, Cohere rerank), an LLM sufficiency loop, and paper re-ranking; eval in `scripts/eval_reader.py`. See `src/litreview/reader/README.md` |

Also from the proposal: the candidate list that reaches the Reader is what LitSearch scores, so it must be logged.

---

### 6.5 Pipeline runner and benchmark harness

**Status: done.** Folder: `src/litreview/pipeline/`, tests in `tests/pipeline/`. The RQ2 and RQ1 test runs are complete; results are in [RQ2 status](#rq2-status-2026-12-16) and [RQ1 status](#rq1-status-2026-12-16).

**What it covers:**

- The full LangGraph graph for the multi-agent arms (`build_pipeline`); the single-agent arms run through `SingleAgentRunner` (6.6). `bench.py@answer` builds either one from `-S variant=`.
- Budget accounting: every agent adds its tokens and tool calls to `budget_used`, and each sample logs the total. No per-task cap is enforced (5.4, rule 3).
- Caching: a disk cache of successful Semantic Scholar and arXiv responses, plus a per-query planner cache, shared by all arms.
- One run per task and arm. The planned 3 runs per task were not done (see 7).
- API errors (rate limits, timeouts): the HTTP clients retry, and failed requests are counted per sample.
- AstaBench, which runs on the Inspect framework: ScholarQA-CS2 answers come from `to_sqa_json(state["draft"])`, and PaperFindingBench gets the PFB adapter's `{"output": ...}` envelope.

**Building the graph** (as `bench.build_answer_graph` does):

```python
from litreview.pipeline import build_pipeline
from litreview.pipeline.cache import make_cached_planner_node

pipeline = build_pipeline(
    planner_node=make_cached_planner_node(llm, "data/cache/plans"),
    kg_node=make_kg_node(build_kg_graph(llm, kg, s2, arxiv, use_kg=use_kg)),     # see 6.3
    reader_node=make_reader_node(build_reader_graph(llm)),
    writer_node=make_writer_node(build_writer_graph(make_llm_generator(llm))),  # see 6.1
    checker_node=make_checker_node(CitationChecker(LLMVerifier(get_judge_model()))),
    s2=s2,                                       # used by the date filter
)
# planner -> kg -> date_filter -> reader -> writer -> checker --revise--> writer (once) / END
```

#### Benchmark setup and smoke tests (2026-12-15)

The harness is installed and its plumbing is verified. There are two solvers: `answer` runs all four arms on ScholarQA-CS2, and `find_papers` runs the multi-agent retrieval for PaperFindingBench and LitSearch.

**Pipeline skeleton** (`src/litreview/pipeline/`). `build_pipeline` composes Planner → KG agent → date filter → Reader → Writer → checker with the checker's one-revision conditional edge (6.2). Node functions are passed in, so tests use stand-ins and the KG/non-KG difference stays inside the KG graph. The date filter runs between the KG agent and the Reader: `S2Client.dates` fetches every candidate's publication date in one batch call, `drop_after_cutoff` drops papers published on/after `state["insertion_date"]`, and undated papers are kept and counted in `date_filter_counts`. Tests in `tests/pipeline/`.

`bench.py@answer` runs one RQ1 arm on ScholarQA-CS2: `-S variant=multi_kg` (default), `multi_nokg`, `single_kg` or `single_nokg` (the single-agent arms also take `-S recursion_limit=N`, see 6.6). It reads the question from `metadata["initial_prompt"]` (or `raw_query`) and the cutoff from `metadata["insertion_date"]`, runs the graph or the single agent in a worker thread, and renders `to_sqa_json`. It never reads `state.target`. The sample metadata logs `candidates`, `budget_used`, `date_filter_counts`, `validation_round0` (the round-0 draft's `ValidationReport`) and `check_round0` (the round-0 `CheckReport`) for every arm, so the citation-faithfulness metrics can be read from the logs. The Reader's default `hybrid+rerank` needs `CLOUDFLARE_API_TOKEN` and `COHERE_API_KEY`.

`bench.py@find_papers` runs Planner → KG agent → PFB adapter for PaperFindingBench and LitSearch: dedupe, the same date filter, one depth cap (default 30, set on PFB validation), then `{"output": {"results": [...]}}` with title + year + abstract evidence in both arms. No cutoff means no date lookup. A pipeline failure returns an empty envelope and logs the error. Both solvers share the disk request cache in `kg/apis._BaseClient._request` (successful responses only; hit/miss/failed counts are in the sample metadata) and a per-query planner cache; both live under `data/cache/` and `LITREVIEW_CACHE_DIR` overrides the directory. `LITREVIEW_S2_MIN_INTERVAL` (default 1.1 s) and `LITREVIEW_S2_RETRIES` (default 3) pace Semantic Scholar when the key is rate-limited.

`litsearch.py@litsearch` is the standalone LitSearch task: 597 public queries (config `query`, split `full`; 155 broad / 442 specific), scored as recall@5 and recall@20 after dropping ids outside the 64,183-paper corpus (`data/litsearch_corpus_ids.txt`). It runs with the same solver:

```bash
inspect eval src/litreview/pipeline/litsearch.py@litsearch \
  --solver src/litreview/pipeline/bench.py@find_papers -S use_kg=true --max-samples 1
```

**Install and access.**

- `pip install -e ".[bench]"` installs `astabench==0.5.4`, which pins `inspect-ai 0.3.203` and `httpx 0.28.x`. Run `python -m pytest` afterwards: with the `dev`, `google`, `reader`, `kg` and `bench` extras installed, all 279 tests pass and `tests/writer/test_renderer.py` stops skipping.
- Both datasets are gated. Accept <https://huggingface.co/datasets/allenai/asta-bench> and set `HF_TOKEN` and `HF_ACCESS_TOKEN` in `.env`. PaperFindingBench reads `HF_ACCESS_TOKEN`; the ScholarQA-CS2 rubrics read `HF_TOKEN`. PaperFindingBench scoring also downloads `tasks/paper_finder_bench/normalizer_reference.json` from the same repo, so a missing gate fails scoring, not just loading.
- The judge model is set by the scorer, not by `--model`. Pin the ScholarQA-CS2 judge with `-T scorer_model=google/gemini-3.5-flash`: the task default `google/gemini-3-flash-preview` returns 404 on API v1 for our key, and the paper's `gemini-2.5-flash` is retired for new users. Inspect treats a 404 as retryable and makes 21 attempts with backoff, so a default ScholarQA-CS2 run sits idle instead of failing.

**Smoke tests.** `scripts/bench_smoke.py` returns fixed output and calls no model. It checks that a task loads and that its scorer runs in this environment; it says nothing about answer quality.

```bash
inspect eval astabench/paper_finder_validation -T with_search_tools=false \
  --solver scripts/bench_smoke.py@fixed_pfb -S paper_id=204960716 \
  --sample-id specific_7 --model mockllm/model

inspect eval astabench/sqa -T split=dev -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver scripts/bench_smoke.py@fixed_sqa --limit 1 --model mockllm/model
```

The first scores `specific_f1 = 1.000` and `adjusted_f1_micro_avg = 1.000`; the second finishes in 5 seconds with `global_avg = 0.500` on the fake answer. Verified against `astabench 0.5.4`: PaperFindingBench's headline is `adjusted_f1_micro_avg`; `recall@20` is LitSearch's metric, as recorded in 1. With `with_search_tools=false` no `ASTA_TOOL_KEY` is needed to solve. Scoring still makes one Semantic Scholar date call with that key, and without it every returned id is logged as `invalid_corpusids`; the score is unaffected.

**Coverage.** `scripts/bench_coverage.py` counts how many gold corpus ids exist as `:Paper` nodes in the KG:

| Benchmark | Split | Gold ids in KG | Queries with no gold in KG |
|---|---|---|---|
| PaperFindingBench | validation | 50/319 (15.7%) | 60/66 (90.9%) |
| PaperFindingBench | test | 94/910 (10.3%) | 236/267 (88.4%) |
| LitSearch | full | 114/639 (17.8%) | 485/597 (81.2%) |

The graph is 200,000 English CS papers from S2ORC with a DBLP or ACL id (see 6.3), and PaperFindingBench gold skews to recent arXiv-heavy work that those indexes miss. The LitSearch corpus overlaps the graph on 10,674 of 64,183 papers (16.6%); `data/litsearch_corpus_ids.txt` holds those corpus ids for the LitSearch scorer. Semantic PaperFindingBench gold is `known_to_be_good`, which is non-exhaustive, so its share is a lower bound.

**Implication for RQ2.** 88–91% of PaperFindingBench queries have no gold paper in the KG at all, and the KG condition still runs the Semantic Scholar fallback, so the KG can only change the result on the covered slice. A small KG-minus-non-KG effect, with a paired interval that includes 0, is the expected outcome on this graph. Report the coverage numbers next to the result instead of reading a null as a pipeline bug. The 2026-12-16 validation run confirmed this (below).

#### Analysis scripts

All three read Inspect `.eval` logs and need the `bench` extra.

| Script | What it prints |
|---|---|
| `scripts/bench_summary.py <log>.eval ...` | task metrics, sample errors, and per-sample scores, list lengths, date-filter counts and cache hit rates |
| `scripts/bench_bootstrap.py --kg <a>.eval --nokg <b>.eval` | paired bootstrap of `--kg` minus `--nokg` per query: PaperFindingBench `adjusted_f1_micro_avg` overall and per query type; LitSearch recall@5 and recall@20 overall and by specificity; ScholarQA-CS2 `global_avg` (it reports whichever two logs it gets, so for RQ1 pass the single-agent log as `--kg`) |
| `scripts/paper_numbers.py` | every reported number in one pass: the PaperFindingBench and LitSearch comparisons with the KG-covered and uncovered slices, per-arm cost and path statistics, and with `--sqa-multi`/`--sqa-single` the RQ1 comparison and the single agent's tool use. It also reads the KG's `:Paper` ids from Neo4j and the PaperFindingBench test JSON (`--pfb-json`) |

Both bootstraps resample queries with 10,000 resamples, seed 0, and report a 95% percentile interval.

```bash
python scripts/paper_numbers.py \
  --pfb-kg <pfb_kg>.eval --pfb-nokg <pfb_nokg>.eval \
  --ls-kg <litsearch_kg>.eval --ls-nokg <litsearch_nokg>.eval \
  --pfb-json <asta-bench>/tasks/paper_finder_bench/test_2025_05.json \
  --sqa-multi <sqa_multi_kg>.eval --sqa-single <sqa_single_kg>.eval
```

#### RQ2 status (2026-12-16)

RQ2 stays as framed in 1: KG condition versus non-KG condition on paper finding, on the two multi-agent arms only (`multi_kg`, `multi_nokg`; the single-agent arms belong to RQ1). A null is a valid result and is reported with the coverage table above, not reframed after seeing it.

**Done.** `find_papers`, PFB adapter, request and planner caches, LitSearch task and scorer are merged. Ran all 66 validation queries in both arms at depth 30 (the maximum number of results per query in the PFB envelope), then the test splits and the paired bootstrap.

| Arm | `adjusted_f1_micro_avg` | semantic | specific | metadata |
|---|---|---|---|---|
| non-KG | 0.0569 | 0.070 | 0.038 | 0.000 |
| KG | 0.0574 | 0.066 | 0.061 | 0.000 |

Paired over the 66 queries, KG minus non-KG is +0.0005 with a 95% normal interval of [-0.013, +0.014]: no effect. The KG arm trades semantic (-0.004) for specific (+0.023), and neither arm answers metadata queries. Depth 30 binds on 11/66 non-KG and 14/66 KG samples, so it stays. The run had 0 sample errors and 5 failed Semantic Scholar requests out of 370 (1 non-KG, 4 KG), all counted in the sample metadata. The target for the test run was `failed: 0`.

**Decision rule.** The primary result is supported if the 95% paired bootstrap interval for `adjusted_f1_micro_avg` (KG minus non-KG) over the 267 test queries excludes 0. Report it with the per-type means, `estimated_recall_at_30`, mean list length, the share of candidates found through the KG (`paths`), the count of queries scored 0 by the nDCG quirk, and the coverage table above. LitSearch is secondary and cannot overturn the PaperFindingBench result.

**Test run (2026-12-16).** PaperFindingBench test, 267 queries per arm: KG 0.0574 vs non-KG 0.0545, delta +0.0029, 95% CI [-0.0043, +0.0097]. Per type: semantic -0.0035 [-0.0115, +0.0039], specific +0.0385 [+0.0193, +0.0602], metadata -0.0009 [-0.0226, +0.0200]. LitSearch, 597 queries per arm: recall@20 KG 0.312 vs non-KG 0.296, delta +0.0157, 95% CI [-0.0157, +0.0469]; broad +0.0055 [-0.0584, +0.0694], specific +0.0192 [-0.0158, +0.0543]. Both arms had 0 sample errors. The `failed: 0` target was missed: 9–10 failed S2 requests per arm in PFB and 2–6 in LitSearch, each counted in the sample metadata. LitSearch had about 400 zero-recall queries per arm. Depth 30 bound on 41/267 and 35/267 PFB queries. **RQ2 is not supported:** the primary interval includes 0, and the specific-query slice is reported as a per-type finding only. The LitSearch corpus overlaps the KG on 10,674 of 64,183 papers (16.6%).

#### RQ1 status (2026-12-16)

RQ1 asks whether the multi-agent pipeline beats the single agent on ScholarQA-CS2 at the same budget. The test run compared the two KG arms only.

**What ran.**

- **Test:** `multi_kg` and `single_kg` on all 100 ScholarQA-CS2 test questions, one run each, scored with `-T scorer_model=google/gemini-3.5-flash`. `multi_nokg` and `single_nokg` were not run on test, so the planned four-arm comparison averaged over the KG levels was not made.
- **Dev:** `multi_kg` 0.763 and `multi_nokg` 0.726 `global_avg` on the 100 dev questions; `single_kg` 0.898 on a 2-question live check. `single_nokg` was not run on dev.
- `recursion_limit` stayed at its default of 50; it was not tuned on dev for token parity. No test question reached it.

**Result** (paired over the 100 questions, single minus multi):

| Metric | `multi_kg` | `single_kg` | Difference | 95% CI |
|---|---|---|---|---|
| `global_avg` (primary) | 0.783 | 0.793 | +0.010 | [−0.027, +0.047] |
| `ingredient_recall` | 0.412 | 0.352 | −0.060 | [−0.105, −0.016] |
| `answer_precision` | 0.832 | 0.965 | +0.133 | [+0.072, +0.198] |
| `citation_precision` | 0.947 | 0.941 | −0.006 | [−0.066, +0.056] |
| `citation_recall` | 0.940 | 0.912 | −0.028 | [−0.090, +0.035] |

**Cost and behaviour.** Neither arm had sample errors.

| | `multi_kg` | `single_kg` |
|---|---|---|
| Tokens per question | 23,421 | 84,911 (71,535 in agent turns) |
| Tool calls per question | 31.6 | 21.5 |
| Seconds per question | 58 | 57 |
| Sub-questions per question | Planner: 1 on 18, 2 on 49, 3 on 33 questions | agent: 1 on 95, 2 on 5 questions |

The single agent took 9.4 turns on average (at most 24). Per question it called `verify_citation` 4.06 times, `get_evidence` 1.78, `search_kg` 1.43 and `search_semantic_scholar` 1.22 times; 4 questions never called `get_evidence`.

**RQ1 is not supported:** the `global_avg` interval includes 0, so the multi-agent pipeline does not beat the single agent on this test. The budgets were not equal: the single agent used 3.6× the multi-agent arm's tokens. So this compares the two architectures at their natural cost; it is not the same-budget comparison RQ1 asks for. Per metric, the multi-agent pipeline covered more rubric ingredients (`ingredient_recall`), and the single agent's answers were more precise (`answer_precision`); both intervals exclude 0.

---

### 6.6 Single agent (RQ1 single-agent arms)

**Status: done** (code and offline tests). `single_kg` ran on the 100 ScholarQA-CS2 test questions; results are in [RQ1 status](#rq1-status-2026-12-16), and what did not run is listed under [Status](#status). Folder: `src/litreview/single/`, tests in `tests/single/`. More detail: [`src/litreview/single/README.md`](src/litreview/single/README.md).

**What it does:** answers a ScholarQA-CS2 question alone. One ReAct agent (LangGraph's `create_react_agent`) plans, searches, grades, reads, writes and checks its own citations, choosing the order and the number of tool calls itself. RQ1 compares it with the multi-agent pipeline (6.1–6.5) at a comparable token budget. There are two arms: `single_kg` and `single_nokg`.

#### How it works

```
question -> ReAct agent loop (the tools below; at most recursion_limit steps)
         -> final structured call: the research log as text -> LLMDraft (the Writer's schema)
         -> validate_draft (the Writer's citation validator) -> Draft -> to_sqa_json
```

1. **System prompt** (`prompts.py`): a short preamble and a step-by-step workflow, then every role's instructions, imported verbatim: `PLANNER_INSTRUCTIONS`, `PARSE_INSTRUCTIONS`, `GRADE_INSTRUCTIONS`, `SUFFICIENCY_INSTRUCTIONS`, `WRITER_INSTRUCTIONS`, `REVISION_INSTRUCTIONS` and `CHECKER_INSTRUCTIONS` (rule 5.4.2). The KG and non-KG prompts differ only in the search step, just as `use_kg` changes only the KG agent's routing: KG search first, plus Semantic Scholar for sub-questions with fewer than 3 relevant papers; or Semantic Scholar only.
2. **Agent loop** (`agent.py`): `create_react_agent` with the backbone from `get_chat_model()`. The agent's last message is its answer in plain text, with evidence IDs in brackets.
3. **Final answer:** one structured call turns the research log into an `LLMDraft`, with one retry. The log is passed as plain text, so no provider has to accept a tool-call history it did not issue, and a run cut off by the step limit still gets an answer. If both attempts fail, the draft is empty and marked `WRITER_ERROR`, as in the Writer.
4. **Validation and rendering:** the Writer's `validate_draft` and `to_sqa_json`, so citations are formatted identically in all four arms and RQ1 does not measure formatting differences.

#### Tools

| Tool | Arms | Runs this multi-agent code | Returns |
|---|---|---|---|
| `search_kg(sub_question, keywords, entities)` | `single_kg` | KG agent: `kg_search_node` → `enrich_node` → `format_node` | ranked papers: corpus ID, title, abstract preview (full text is kept for reading) |
| `search_semantic_scholar(sub_question, keywords)` | both | KG agent: `api_search_node` → `enrich_node` → `format_node` | ranked papers (abstract only) |
| `get_evidence(sub_question, corpus_ids, extra_queries)` | both | Reader: `get_evidence` + `cap_per_paper` (5 passages, at most 3 per paper); with `extra_queries`, the Reader's stronger search (rerank pool doubled) | passages, each with an evidence ID (`E1`, `E2`, ...) |
| `verify_citation(claim, evidence_ids)` | both | Citation checker: `CitationChecker(LLMVerifier(get_judge_model()))` | supported / partial / unsupported, overall and per citation, with a rationale |

- Sub-questions get IDs (`SQ1`, ...) the first time a tool sees their text; later calls may use the ID.
- Evidence IDs are stable: a passage returned twice keeps its ID. The final answer may cite only these IDs; any other ID is dropped and counted by the validator (`invalid_reference_rate`).
- Both search tools apply the pipeline's date filter (`drop_after_cutoff`) before the agent sees any result.
- A Semantic Scholar request that fails (429 after retries, or an outage) is reported to the agent as a failure, not as "no papers found", so it does not keep retrying with other keywords. Failures are counted in `failed_searches`.
- One lock serialises the tools, because the model can request several tools in one turn and the tool node runs them in threads.

#### What is shared with the multi-agent arms

| | Multi-agent arms | Single-agent arms |
|---|---|---|
| Backbone model and decoding | `get_chat_model()` | same |
| Instructions | one constant per role | all of them, merged |
| Search, enrichment, ranking | KG agent nodes | the same functions, as tools |
| Date cutoff | date-filter node | the same function, inside the search tools |
| Passage retrieval | Reader's `get_evidence` | the same call and settings |
| Citation judge | checker's `LLMVerifier(get_judge_model())` | the same, behind `verify_citation` |
| Output | `validate_draft` → `to_sqa_json` | the same |
| Request cache, S2 pacing | shared `S2Client` / `ArxivClient` | the same clients |

What differs is the architecture under test: who decides the steps (a fixed graph or the agent), what the writing step sees (the Reader's selected spans or everything in the agent's context), and how citations are checked (every claim checked, then one revision; or the agent calling `verify_citation` itself).

#### Budget, step limit and logging

- `budget_used["tokens"]` = agent turns + the final structured call + `verify_citation` judge tokens. `tool_calls` is counted the way the multi-agent nodes count it: Cypher queries, HTTP requests, `get_evidence` calls and judge calls.
- `recursion_limit` (default 50) bounds the loop; each tool round is about two graph steps. It was not tuned: the test run used 50, and no question reached it. Near the limit, `create_react_agent` stops by itself with "Sorry, need more steps to process this request."; that message is dropped, the run is marked `hit_recursion_limit`, and the final call answers from the evidence found so far. A `GraphRecursionError` is handled the same way.
- Every agent turn re-sends the merged system prompt (about 3,000 tokens), so tokens grow with the number of turns. A first live run (non-KG, with Semantic Scholar rate-limited) used about 3,500 tokens per turn. On the test run, `single_kg` averaged 9.4 turns and 84,911 tokens per question, 3.6× `multi_kg`.
- `bench.py@answer` logs, per sample: `budget_used`, `date_filter_counts`, `candidates`, `single_agent` (arm, step limit, `hit_recursion_limit`, agent turns, tool calls by name, sub-questions, number of evidence IDs, `failed_searches`, tokens by part, latency) and `validation_round0`.
- **Faithfulness metrics.** After the agent finishes, the citation checker judges the final answer once and logs it as `check_round0`. This check does not change the answer and is **not** in `budget_used` (its tokens are logged as `metrics_check_tokens`). The multi-agent arms log `check_round0` and `validation_round0` from `check_history[0]` and `draft_history[0]`, so the metrics are read the same way for all four arms.

#### Running it

```bash
pip install -e ".[dev,google,reader,bench]"    # add kg for single_kg
python scripts/try_single.py --variant single_nokg
python scripts/try_single.py "question" --variant single_kg --limit 60 --cutoff 2025-05

inspect eval astabench/sqa -T split=dev -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver src/litreview/pipeline/bench.py@answer -S variant=single_nokg -S recursion_limit=50 \
  --limit 2 --max-samples 1
```

It needs the same `.env` keys as the multi-agent arms: the backbone's key, `S2_API_KEY` (strongly recommended; without it, searches are rate-limited), `CLOUDFLARE_API_TOKEN` and `COHERE_API_KEY` for passage retrieval, the judge model, and `NEO4J_PASSWORD` (plus `NEO4J_URI` if the graph is not local) for `single_kg`. Semantic Scholar allows 1 request per second per key across everyone using it, so do not run two evals on the same key at the same time.

#### Files

| File | Purpose |
|---|---|
| `src/litreview/single/prompts.py` | `ROLE_INSTRUCTIONS`, the merged system prompt (`build_system_prompt`), the final-answer instructions |
| `src/litreview/single/session.py` | per-question state: sub-question IDs, papers found, evidence IDs, counters |
| `src/litreview/single/tools.py` | the four tools, each wrapping the multi-agent code above |
| `src/litreview/single/agent.py` | `SingleAgentRunner`: the ReAct loop, step-limit handling, the final structured call, validation and budget; `check` for the metrics-only check |
| `src/litreview/single/README.md` | more detail |
| `src/litreview/pipeline/bench.py` | `answer` accepts `single_kg` / `single_nokg` and `-S recursion_limit=N`; `run_single_answer`; round-0 logging for all arms |
| `scripts/try_single.py` | run one question and print what the agent did |
| `tests/single/` | offline tests: a scripted agent driving the real tools, and the real `create_react_agent` with a fake chat model |

#### Status

| Work | Status |
|---|---|
| Single agent and offline tests | done |
| Live check on 2 SQA dev questions | done for `single_kg` (`global_avg` 0.898); not run for `single_nokg` |
| All 100 SQA dev questions per arm; tune `recursion_limit` for token parity with the multi-agent arms | not done; `recursion_limit` stayed at 50 |
| SQA test, paired bootstrap | done for `single_kg` vs `multi_kg` (100 questions each, see [RQ1 status](#rq1-status-2026-12-16)); the non-KG arms were not run on test |

---

## 7. Decisions

How each decision stood when the final runs were made. "Not implemented" means the repository has no code for it.

| Decision | Who | Status |
|---|---|---|
| Backbone model | whole team | `google_genai:gemini-3.5-flash-lite` for every agent in every reported run |
| Temperature | whole team | the provider's default (`LITREVIEW_TEMPERATURE` empty); the judge runs at 0. One run per task, not the planned 3 |
| Owners of Planner, Search, Reader, pipeline runner | whole team | resolved: every component is built and integrated (6.5) |
| Whether `partial` triggers a revision | Writer + checker | yes |
| Keeping the round-0 check report (`check_history`) | checker + pipeline | added (PR "Extend shared contracts") |
| Fixed judge model separate from the backbone | whole team | supported (`LITREVIEW_JUDGE_MODEL`) but not set in the reported runs, so the judge was the backbone at temperature 0 |
| Candidate paper model in `schemas.py` | Reader + KG | **agreed** (2026-12-14): one `CandidatePaper` per paper with `sq_ids`, `paths` and full-text `sections`; `Candidate`/`CandidatePassage` removed. Known limitation, not addressed: only KG papers carry full text. Papers from Semantic Scholar (every paper in the non-KG condition, and cited works resolved through Semantic Scholar) reach the Reader as abstracts only. Recall (RQ2) is scored on the candidate list and is unaffected, but answer quality can differ between conditions because of the text the Reader gets |
| What `similar_to` means (the graph has coupling and themes, no embedding similarity) | KG | decided: the `COUPLED` edge (bibliographic coupling). Theme expansion is deferred until it shows a recall gain on the dev split |
| Caching API results (rule 5.4.4) | KG + pipeline | **implemented** (2026-12-16): `_BaseClient._request` caches successful S2/arXiv responses under `data/cache/http`, and `plan()` is cached per query under `data/cache/plans`. Failed requests are not cached and are counted in the sample metadata |
| PaperFindingBench depth cap | pipeline | decided 30 (2026-12-16, on validation); it bound on 17–21% of validation queries and 13–15% of test queries |
| How `kg_upsert` and the per-task overlay work on a frozen Neo4j graph | KG + pipeline | not implemented; the agents only read the graph |
| Which extractor `extract_concepts` uses for overlay papers at run time | KG | not implemented |
| `max_evidence_tokens` | Writer | 12,000 (the default) in every run; not tuned |
| Gap notes in the final answer | Writer + team | off in every run |
| Single agent's `recursion_limit` | single agent + pipeline | 50 (the default) in every run; not tuned for token parity |
| How close "same budget" must be for RQ1 | whole team | never settled, and the RQ1 test did not match budgets: `single_kg` used 3.6× the tokens of `multi_kg`. Tokens per question are reported for both arms (6.5) |

---

## 8. Change log

| Date | Change |
|---|---|
| 2026-12-16 | Final state. Recorded the RQ1 test result (`single_kg` vs `multi_kg`, 100 ScholarQA-CS2 questions: `global_avg` +0.010, 95% CI [−0.027, +0.047], with the single agent at 3.6× the tokens; RQ1 not supported) and a results summary and run configuration in 1. Documented the analysis scripts (`bench_summary.py`, `bench_bootstrap.py` with its new ScholarQA-CS2 mode, `paper_numbers.py`). Recorded what did not run: the non-KG arms on SQA test, `recursion_limit` tuning, 3 runs per task, the token cap, the KG overlay and the 100-pair judge validation. Turned 7 into final decisions. Updated the contents, 1–3, 5.2, 5.4, 6.1–6.6 and 7. |
| 2026-12-16 | Added the single-agent arms (`src/litreview/single/`): one `create_react_agent` with the multi-agent arms' tools (KG search, Semantic Scholar search, the Reader's `get_evidence`, the checker's judge as `verify_citation`) and every role's instructions merged into one prompt; its answer goes through the Writer's validator and `to_sqa_json`. `bench.py@answer` accepts `single_kg` / `single_nokg` and `-S recursion_limit`, and now logs `check_round0` and `validation_round0` for all four arms. Added `scripts/try_single.py` and `tests/single/`. Updated the contents, 1, 2, 3, 5.4, 6.5, 6.6 (new) and 7. |
| 2026-12-16 | RQ2 test results: PFB test 267 × 2 (KG 0.0574 vs non-KG 0.0545, delta +0.0029, 95% CI [-0.0043, +0.0097]; specific +0.0385 [+0.0193, +0.0602]); LitSearch 597 × 2 (recall@20 +0.0157, 95% CI [-0.0157, +0.0469]). RQ2 not supported. Updated 6.5. |
| 2026-12-16 | RQ2 validation status: added the `find_papers`/LitSearch solvers, request and planner caches, PFB adapter, and the validation results (66 queries per arm: 0.0569 non-KG vs 0.0574 KG; paired delta +0.0005, 95% CI [-0.013, +0.014]); depth fixed at 30. Updated 1 (RQ2 metric and benchmark table), 6.5 (status, graph note, RQ2 status), and 7 (caching decided, depth added). |
| 2026-12-16 | Added the LitSearch task and scorer (`src/litreview/pipeline/litsearch.py`): 597 queries from Hugging Face, corpus-filtered recall@5 and recall@20, with specificity and query_set in the sample metadata. `--limit 5` runs scored for both arms (0.100 recall each); the 155 broad / 442 specific split was confirmed at load. Tests in `tests/pipeline/test_litsearch.py`. Updated 6.5. |
| 2026-12-15 | Added the disk request cache at `kg/apis._BaseClient._request` (successful responses only, hit/miss counters), the per-query planner cache (`pipeline/cache.py`), and the PFB adapter (`pipeline/pfb.py`) with the `find_papers` solver. The adapter dedupes, applies the shared date filter, caps depth and emits the AstaBench envelope with title + year + abstract evidence. Tests in `tests/pipeline/` and `tests/kg/test_apis.py`. Updated 6.5. |
| 2026-12-15 | Added the ScholarQA-CS2 `answer` solver (`src/litreview/pipeline/bench.py`): builds one multi-agent graph per eval from the Planner, KG agent, Reader, Writer and checker, reads the question and cutoff from sample metadata (never `state.target`), runs the pipeline in a worker thread, renders `to_sqa_json`, and logs `candidates`, `budget_used` and `date_filter_counts`. Single-agent variants raised an error until the single agent was added. Tests in `tests/pipeline/test_bench.py`. Updated 6.5. |
| 2026-12-15 | Added the pipeline skeleton (`src/litreview/pipeline/`): `build_pipeline` composes Planner → KG agent → date filter → Reader → Writer → checker with one revision; `make_date_filter_node` drops candidates published on/after `PipelineState.insertion_date` from one `S2Client.dates` batch call, keeps undated papers and records `date_filter_counts`. Added `insertion_date` and `date_filter_counts` to `PipelineState`, and tests in `tests/pipeline/`. Updated 5.2 and 6.5. |
| 2026-12-15 | Benchmark harness verified (6.5): added the `bench` extra (`astabench==0.5.4`, Inspect, `httpx 0.28.1`); recorded gated-dataset access (`HF_TOKEN`, `HF_ACCESS_TOKEN`); added fixed-output smoke tests (`scripts/bench_smoke.py`) for PaperFindingBench and ScholarQA-CS2 scoring; added gold-in-KG coverage for PaperFindingBench and LitSearch (`scripts/bench_coverage.py`) with the RQ2 implication. Recorded that the ScholarQA-CS2 judge default 404s and must be pinned to `gemini-3.5-flash`. Updated 2 and 6.5. |
| 2026-12-15 | Added the Planner (`src/litreview/planner/`): one structured-output LLM call that decomposes the query into at most 3 sub-questions (`SQ1`..`SQn`, IDs assigned in code), with no retry; an empty result falls back to `SQ0` downstream. The prompt requires each sub-question to name the query's subject, because the KG grader and the Reader read sub-questions without the query, and gives a comparison question one sub-question per compared item instead of an extra "compare A and B" one. Offline tests in `tests/planner/`; live check in `scripts/eval_planner.py` (before/after on the comparison and survey cases). Updated the contents, 3 and 6.4. |
| 2026-12-15 | KG agent: relevance grading now requires the paper to study the same kind of system, domain or population as the sub-question (a live run had admitted vision-language papers for an LLM query); `format` merges candidates whose normalised titles match (preprint and published versions under different ids); `parse` warns when the reply's sub-question ids do not match, instead of falling back silently. Updated 6.3. |
| 2026-12-14 | Merged the candidate models into one `CandidatePaper` per paper (`sq_ids`, `score`, `paths`, `abstract`, full-text `sections`); removed `Candidate`, `CandidatePassage` and `ranked_candidates`. The KG agent now fetches full text with one `sections` query instead of `chunk_ft` keyword passages; the Reader reads `candidates`. Updated 5.1, 5.2, 6.3, 6.4 and 7. |
| 2026-12-13 | Added the KG agent (`src/litreview/kg/`): KG search, LLM coverage grading, Semantic Scholar/arXiv fallback and reciprocal rank fusion into `list[Candidate]`. Added `Candidate` and `CandidatePassage` to `schemas.py` and the `kg` extra. Documented it in 1, 2, 3, 5.1, 5.2, 6.3–6.5 and 7; the Search-agent takeover and the Reader handoff are still open. |
| 2026-12-09 | Full 200k-paper graph built and imported; recorded its size, integrity checks and the builder fixes from the full run (6.3). |
| 2026-11-30 | Added `kg_builder/` (offline S2ORC → Neo4j KG builder) as a standalone subproject; documented its graph and how the Graph agent should use it (6.3). |
| 2026-11-30 | Added the Citation checker (`src/litreview/checker/`); `check_history` in `PipelineState`; documented it in 6.2. |