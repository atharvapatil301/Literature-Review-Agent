# Project Documentation

**Group 13: Multi-Agent Literature-Review Assistant with Knowledge-Graph Retrieval**

This document explains how the repository is organised, what everyone must know before building their part, and the status and interface of each component. Read Sections 1–5 before you start. Then read your own component's section in Part 6, plus the sections of the components yours connects to.

---

## Contents

1. [Project summary](#1-project-summary)
2. [Getting started](#2-getting-started)
3. [Repository structure](#3-repository-structure)
4. [Team workflow](#4-team-workflow)
5. [Shared foundations (everyone)](#5-shared-foundations-everyone)
6. [Components](#6-components)
   - 6.1 [Writer agent](#61-writer-agent): done
   - 6.2 [Citation checker](#62-citation-checker): done (code and tests); judge validation on the hand-labelled set pending
   - 6.3 [Knowledge graph and Graph agent](#63-knowledge-graph-and-graph-agent): builder done, full 200k-paper graph built and imported, Graph agent not started
   - 6.4 [Planner, Search agent, Reader](#64-planner-search-agent-reader): Reader built (branch `reader-agent`); Planner and Search unassigned
   - 6.5 [Pipeline runner and benchmark harness](#65-pipeline-runner-and-benchmark-harness): unassigned
7. [Open decisions](#7-open-decisions)
8. [Change log](#8-change-log)

---

## 1. Project summary

We are building a multi-agent literature-review system and testing two research questions:

- **RQ1:** At the same budget, does a multi-agent system beat a single agent? (primary metric: ScholarQA-CS2 score)
- **RQ2:** Does a knowledge-graph (KG) tool improve paper-finding recall? (primary metric: PaperFindingBench recall@20)

We run **four variants**: single-agent or multi-agent, each with or without the KG. Within each pair, only one thing changes.

**Pipeline (multi-agent version):**

```
research query
   -> Planner        splits the query into sub-questions
   -> Search agent   hybrid keyword + dense search over S2ORC (fallbacks: Semantic Scholar API, arXiv API)
   -> Graph agent    KG condition only: adds papers to the KG, traverses it, re-ranks candidates
   -> Reader         extracts evidence passages tied to paper IDs
   -> Writer         writes a cited answer
   -> Citation checker  verifies each claim against its cited passage
        -> if claims are flagged: back to the Writer for ONE revision
   -> answer
```

**Benchmarks and where each one reads from:**

| Benchmark | What it scores | Read from |
|---|---|---|
| PaperFindingBench | ranked paper list | Search agent / Graph agent output (the Writer does **not** run) |
| LitSearch | retrieval stage only | candidate list passed to the Reader |
| ScholarQA-CS2 | final cited answer | Writer output, rendered with `to_sqa_json` |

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

**Optional:** `pip install astabench` lets the renderer test validate output against AstaBench's official schema. You will need it later to run the benchmarks anyway.

**Only if you build the knowledge graph:** `kg_builder/` is a separate project with its own environment (uv, Python 3.12, an NVIDIA GPU, Docker for Neo4j). It does not use the `.venv` above, and the root `python -m pytest` does not run its tests. See [6.3](#63-knowledge-graph-and-graph-agent) and `kg_builder/DOCUMENTATION.md`.

---

## 3. Repository structure

```
.
├── DOCUMENTATION.md          this file
├── README.md                 short setup guide and status table
├── pyproject.toml            package definition, dependencies, pytest config
├── .env.example              template for .env (copy it; never commit .env)
├── .gitignore                keeps .env, .venv, data/ and *.parquet out of git
├── src/litreview/
│   ├── schemas.py            SHARED: data contracts between all agents
│   ├── state.py              SHARED: LangGraph pipeline state
│   ├── llm.py                SHARED: model factory (one model for every agent)
│   ├── writer/               Writer agent (done)
│   ├── checker/              Citation checker
│   ├── kg/                   Graph agent (to be added); reads the graph kg_builder builds
│   ├── planner/              to be added
│   ├── search/               to be added
│   ├── reader/               Reader agent (see src/litreview/reader/README.md)
│   └── pipeline/             full graph + benchmark runner (to be added)
├── tests/
│   ├── writer/               one test folder per component
│   └── <component>/
├── scripts/                  small scripts to try components by hand
└── kg_builder/               offline KG builder: S2ORC -> Neo4j (separate uv project, see 6.3)
```

`kg_builder/` is the one exception to the rules below: it is a standalone batch pipeline with GPU-only dependencies (torch for CUDA 12.8, GLiNER), so it keeps its own `pyproject.toml`, `uv.lock`, tests and `.gitignore`, and is not part of the `litreview` package. Code that runs during a task (the Graph agent and its tools) goes in `src/litreview/kg/` as usual and talks to the finished graph through Neo4j, never by importing `kg_builder`.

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
| `SubQuestion` | Planner | Search, Reader, Writer | `sq_id`, `text` |
| `CandidatePaper`, `PaperSection` | Search / Graph agent | Reader | one paper per (paper, sub-question), with full text; **proposal** from the Reader, to be agreed with the Search and Graph agent owners |
| `Passage` | Reader's `get_evidence` tool | Reader, (checker) | one scored passage: `corpus_id`, `title`, `section`, `text`, `offsets`, `score` |
| `RankedPaper` | Reader | metrics | deduplicated candidates re-ranked against the main query |
| `EvidenceSpan` | Reader | Writer | one passage: `corpus_id`, `title`, `section`, `text`, `offsets`, `sq_id` |
| `Draft` | Writer | Citation checker, renderer | the cited answer, claim by claim (see 6.1) |
| `Claim`, `Section`, `EvidenceRef` | Writer | Citation checker | parts of a `Draft` |
| `ValidationReport`, `RevisionReport` | Writer | metrics | structural checks and what a revision changed |
| `Usage` | every LLM-using agent | budget, metrics | `input_tokens`, `output_tokens`, `latency_s` |
| `CheckReport`, `CheckResult`, `CitationCheck` | Citation checker | Writer, metrics | verdicts per claim and per citation |
| `PackedSpan`, `PackedEvidence`, `LLMDraft`, `LLMRevision`, ... | Writer (internal) | Writer | internal to the Writer; others can ignore them |

The **candidate paper** model (`CandidatePaper`) was proposed by the Reader; the Search and Graph agent owners should confirm or amend it, in particular whether full text travels in the candidate (`sections`) or is fetched by the Reader.

### 5.2 `state.py`: pipeline state

`PipelineState` is the shared LangGraph state, one record per query.

| Field | Written by | Notes |
|---|---|---|
| `query_id`, `query` | runner | input |
| `budget_used` | every agent | each agent returns **only its own** usage, e.g. `{"tokens": 812, "tool_calls": 3}`; a reducer sums them |
| `sub_questions` | Planner | |
| `candidates` | Search agent | cached per query (see 5.4) |
| `ranked_candidates` | Graph agent | KG condition only; the Reader reads this, falling back to `candidates` |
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
2. **Expose your agent's instructions as one constant** (for example, the Writer's `WRITER_INSTRUCTIONS`). The single-agent variant merges all role instructions into one prompt, so it needs to import them.
3. **Report every token and tool call** through `budget_used`. All conditions run under the same per-task cap.
4. **Search results are cached per query** in the non-KG runs and replayed in the KG runs, so the KG comparison sees identical candidate papers.
5. **The KG is built once and frozen** before any run. During a task, new papers go to a per-task overlay that is discarded afterwards.
6. **Be deterministic wherever possible**: same input, same output order, same IDs. The Writer's packer relies on this.
7. **Develop on validation splits and freeze everything** before running test splits once.

---

## 6. Components

### 6.1 Writer agent

**Status: done** (code and tests). Remaining: integration with the real Reader, Citation checker and pipeline, then tuning on the ScholarQA-CS2 dev split.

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
| `max_evidence_tokens` | `build_writer_graph(...)` | 12,000 | placeholder; set during the dev pilot, then identical in all conditions |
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
                                 token_budget=None)        # per-query token cap, once decided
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

#### Things to decide or add

- Whether `partial` triggers a revision (`revise_labels` in the Writer; currently yes, and the checker flags it too).
- A separate, fixed judge model (`LITREVIEW_JUDGE_MODEL`): the judge is also the evaluation instrument, so it should not change when the backbone does.
- Validate the judge against 100 hand-labelled claim–passage pairs with Cohen's κ (`scripts/validate_judge.py`). Before labelling, agree whether an overstated number counts as `partial` or `unsupported`.

---

### 6.3 Knowledge graph and Graph agent

**Status:** the **KG builder is done** (code and tests, in `kg_builder/`), and the **full graph is built**: 200,000 papers, imported into Neo4j on 2026-12-09 with every constraint and full-text index online and all six sanity checks at 0 (see [The current graph](#the-current-graph-full-build-2026-12-09)). The builder fixes made during the full run are on branch `kg/add-builder`, not yet merged into `main`. The **Graph agent is not started** (folder `src/litreview/kg/`, tests in `tests/kg/`). Remaining: merge `kg/add-builder`, freeze this build before any experiment run (keep its `out/*.csv.gz`, 2.7 GB; `./import.sh` rebuilds the database from them), then the Graph agent and its tools on top of it.

**What it must do (from the proposal):** build a graph of papers and concepts from S2ORC, linked by citation, shared-concept and similarity edges. In the KG condition, the Graph agent takes the Search agent's candidates, adds them to the graph, traverses it to find more papers, and re-ranks the candidates.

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
| `similar_to` | `(seed:Paper)-[:COUPLED]-(p:Paper)` or a shared fine `:Theme` | **there is no embedding-similarity edge**; see open decisions |

For `kg_rank`, the full-text indexes give query relevance (`CALL db.index.fulltext.queryNodes('paper_ft', $query)`).

#### Tools in the proposal

| Tool | Read/Write | Input | Returns |
|---|---|---|---|
| `extract_concepts` | read | `corpus_id`, abstract | list of `{concept, type}` (methods, datasets, tasks) |
| `kg_upsert` | write (Graph agent only) | paper records with concepts and references | counts of nodes and edges added, new IDs |
| `kg_expand` | read | `seed_ids`, `edge_types` (`cites`, `cited_by`, `shares_concept`, `similar_to`), `hops`, `limit` | candidate papers **with the edge path that reached each** |
| `kg_rank` | read | `seed_ids`, `candidate_ids`, query | ranked list of `{corpus_id, score}` |

The proposal exposes `kg_upsert`, `kg_expand` and `kg_rank` over MCP; `extract_concepts` stays internal to the Graph agent.

#### Requirements from the rest of the system

- **Output:** write `ranked_candidates` to the state. Define a candidate model in `schemas.py` together with the Search agent owner, since both produce candidate lists. It should include `corpus_id`, `score`, and where the paper came from (`search_corpus` or `kg_expand`, plus the edge path).
- **Log edge paths.** The "KG-sourced share" metric counts papers that entered through `kg_expand`, computed from the logged paths.
- **Freeze the KG** before any run. Use a per-task overlay for new papers and discard it after each task, so results don't depend on task order.
- **Use the cached search results** as input, so KG and non-KG runs start from identical candidates.
- Use paper IDs that match S2ORC `corpus_id` (PaperFindingBench gold papers use the same IDs).
- Report token and tool-call usage through `budget_used`.
- Connect to Neo4j with the official `neo4j` Python driver (add it as an optional dependency of `litreview`), with the URI and password in the root `.env`. Do not import `kg_builder` code at runtime: it pulls in torch and GPU models.

#### Gaps between the builder and the proposal

- **No write path.** The builder bulk-imports a frozen database; nothing yet implements `kg_upsert` or the per-task overlay.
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

---

### 6.4 Planner, Search agent, Reader

**Status: unassigned.** These need owners. The Writer depends directly on the Reader.

| Agent | Must produce | Notes |
|---|---|---|
| **Planner** | `sub_questions`: list of `SubQuestion` with IDs `SQ1`, `SQ2`, ... | no tools. **Decompose each query into at most 3 sub-questions** (the prompt must say so): the Reader retrieves and checks evidence per sub-question, so each extra one costs rerank calls and judge tokens. The Writer falls back to the whole query (`SQ0`) if this is empty |
| **Search agent** | `candidates` | tools: `search_corpus`, `get_paper`, `s2_fetch`, `arxiv_fetch`. Results cached per query via `cache_results` (harness) |
| **Reader** | `evidence`: list of `EvidenceSpan` | tool: `get_evidence`. **Must set `sq_id`** on every span (the sub-question it was retrieved for) and include the paper `title`, because the Writer has no tools to look anything up. **Built** on branch `reader-agent`: dedup, hybrid retrieval (Cloudflare embeddings + BM25, RRF, Cohere rerank), an LLM sufficiency loop, and paper re-ranking; eval in `scripts/eval_reader.py`. See `src/litreview/reader/README.md` |

Also from the proposal: the candidate list that reaches the Reader is what LitSearch scores, so it must be logged.

---

### 6.5 Pipeline runner and benchmark harness

**Status: unassigned.** Folder: `src/litreview/pipeline/`.

**Responsibilities:**

- Build the full LangGraph graph from the agent nodes, for all four variants.
- Hold the per-task budget cap (tokens and tool calls across all agents).
- Cache search results in the non-KG runs and replay them in the KG runs.
- Run each task 3 times per variant and save all outputs and traces.
- Handle API errors (rate limits, timeouts) with retries. Agents currently let these errors through.
- Connect to AstaBench, which runs on the Inspect framework: ScholarQA-CS2 answers come from `to_sqa_json(state["draft"])`, and PaperFindingBench answers come from the ranked candidate list.

**Graph sketch** (not in the repo yet; other agents' node functions don't exist yet):

```python
from langgraph.graph import END, START, StateGraph
from litreview.state import PipelineState
from litreview.writer import should_revise

g = StateGraph(PipelineState)
g.add_node("planner", planner_node)
g.add_node("search", search_node)
g.add_node("graph_agent", graph_node)        # KG condition only
g.add_node("reader", reader_node)
g.add_node("writer", writer_node)            # see 6.1
g.add_node("checker", checker_node)

g.add_edge(START, "planner")
g.add_edge("planner", "search")
g.add_conditional_edges("search", lambda s: "graph_agent" if USE_KG else "reader",
                        {"graph_agent": "graph_agent", "reader": "reader"})
g.add_edge("graph_agent", "reader")
g.add_edge("reader", "writer")
g.add_edge("writer", "checker")
g.add_conditional_edges("checker", lambda s: "writer" if should_revise(s) else END,
                        {"writer": "writer", END: END})
pipeline = g.compile()
```

---

## 7. Open decisions

| Decision | Who | Status |
|---|---|---|
| Backbone model | whole team | open (the Writer is tested with Gemini) |
| Temperature | whole team | open. Each task runs 3 times; at temperature 0 those runs would be nearly identical |
| Owners of Planner, Search, Reader, pipeline runner | whole team | open; blocks integration |
| Whether `partial` triggers a revision | Writer + checker | currently yes |
| Keeping the round-0 check report (`check_history`) | checker + pipeline | added (PR "Extend shared contracts") |
| Fixed judge model separate from the backbone | whole team | proposed |
| Candidate paper model in `schemas.py` | Search + KG | to do |
| What `similar_to` means (the graph has coupling and themes, no embedding similarity) | KG | open |
| How `kg_upsert` and the per-task overlay work on a frozen Neo4j graph | KG + pipeline | open |
| Which extractor `extract_concepts` uses for overlay papers at run time | KG | open |
| `max_evidence_tokens` | Writer | set during the dev pilot |
| Gap notes in the final answer | Writer + team | currently off |

---

## 8. Change log

| Date | Change |
|---|---|
| 2026-12-09 | Full 200k-paper graph built and imported; recorded its size, integrity checks and the builder fixes from the full run (6.3). |
| 2026-11-30 | Added `kg_builder/` (offline S2ORC → Neo4j KG builder) as a standalone subproject; documented its graph and how the Graph agent should use it (6.3). |
| 2026-11-30 | Added the Citation checker (`src/litreview/checker/`); `check_history` in `PipelineState`; documented it in 6.2. |

