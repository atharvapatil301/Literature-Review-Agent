# Results

Raw experimental outputs, execution traces and evaluation results of the final runs (2026-12-16). Every number here comes from the Inspect evaluation logs of the runs listed in [section 1](#1-runs), using the computations of `scripts/paper_numbers.py` (README, step 7). How the system works is in [DOCUMENTATION.md](DOCUMENTATION.md); how to rerun everything is in [README.md](README.md).

**Configuration of every run.** Backbone `google_genai:gemini-3.5-flash-lite` for every agent, at the provider's default temperature; citation judge = the same model at temperature 0 (`LITREVIEW_JUDGE_MODEL` unset); one run per task and arm; `--max-samples 1`; arms run one after another on a shared request cache and Planner cache. Scorers: ScholarQA-CS2 `google/gemini-3.5-flash` (`-T scorer_model`); PaperFindingBench AstaBench's grader `openai/gpt-4o-2024-11-20`; LitSearch corpus-filtered recall (no model). Paired differences are bootstrapped over queries (10,000 resamples, seed 0, 95% percentile interval).

## Contents

- [1. Runs](#1-runs)
- [2. Evaluation results](#2-evaluation-results)
- [3. Execution traces](#3-execution-traces)
- [4. Raw outputs](#4-raw-outputs)

## 1. Runs

Test runs (the reported results):

| Benchmark | Split | Arm (solver) | Samples | Sample errors | Started (UTC) | Wall clock | Code commit | Inspect task id | Scorer tokens (in / out) |
|---|---|---|---|---|---|---|---|---|---|
| PaperFindingBench | test | `multi_nokg` (`find_papers -S use_kg=false -S depth=30`) | 267 | 0 | 2026-12-16 16:09 | 97 min | `c7c161e` | `9tMkn2zU3PEPcSPHTDGocz` | `openai/gpt-4o-2024-11-20` 3,035,377 / 611,342 |
| PaperFindingBench | test | `multi_kg` (`find_papers -S use_kg=true -S depth=30`) | 267 | 0 | 2026-12-16 17:55 | 67 min | `c7c161e` | `6LVMJKjc7jE2QpXTLXYijJ` | `openai/gpt-4o-2024-11-20` 1,477,572 / 295,131 |
| LitSearch | full (597 queries) | `multi_nokg` (`find_papers -S use_kg=false`) | 597 | 0 | 2026-12-16 19:10 | 90 min | `c7c161e` | `dbFDNzq9i8njwnRya3nP5K` | none |
| LitSearch | full (597 queries) | `multi_kg` (`find_papers -S use_kg=true`) | 597 | 0 | 2026-12-16 20:45 | 58 min | `c7c161e` | `TfoVNr2crgawmFLZwEfUaH` | none |
| ScholarQA-CS2 | test | `multi_kg` (`answer -S variant=multi_kg`) | 100 | 0 | 2026-12-16 22:01 | 97 min | `cfa82d2` | `G9tma7U2mTXDYuyZffzQCt` | `google/gemini-3.5-flash` 555,287 / 176,163 |
| ScholarQA-CS2 | test | `single_kg` (`answer -S variant=single_kg -S recursion_limit=50`) | 100 | 0 | 2026-12-16 23:54 | 95 min | `c7c2cd9` | `Jmj6z3dm6Uui4rUYGe7r3E` | `google/gemini-3.5-flash` 439,062 / 139,595 |

Development runs (validation and dev splits; not used for the test results):

| Benchmark | Split | Arm (solver) | Samples | Sample errors | Started (UTC) | Wall clock | Code commit | Inspect task id | Scorer tokens (in / out) |
|---|---|---|---|---|---|---|---|---|---|
| PaperFindingBench | validation | `multi_nokg`, depth 30 | 66 | 0 | 2026-12-16 04:59 | 22 min | `e75752a` | `TNTjLj4vGGiKEnb5EfdmaP` | `openai/gpt-4o-2024-11-20` 674,641 / 142,309 |
| PaperFindingBench | validation | `multi_kg`, depth 30 | 66 | 0 | 2026-12-16 05:22 | 20 min | `e75752a` | `DnpZ4Rn6AWCm248oU4nHwN` | `openai/gpt-4o-2024-11-20` 342,880 / 71,911 |
| ScholarQA-CS2 | dev | `multi_kg` | 100 | 0 | 2026-12-16 01:07 | 78 min | `e36e86b` | `DvHu4sHEBJ4vQhHzBABEqw` | `google/gemini-3.5-flash` 520,818 / 154,862 |
| ScholarQA-CS2 | dev | `multi_nokg` | 100 | 0 | 2026-12-16 02:25 | 72 min | `e36e86b` | `UL3YSoGvto3vHJDEsM6vWm` | `google/gemini-3.5-flash` 518,993 / 150,960 |
| ScholarQA-CS2 | dev (`--limit 2`) | `single_kg`, recursion_limit 50 | 2 | 0 | 2026-12-16 23:41 | 3 min | `c7c2cd9` | `NbF79qeQamPjBBWBrM6nqz` | `google/gemini-3.5-flash` 7,910 / 2,087 |

Not reported: fixed-output smoke tests, short `--limit` checks, and cancelled or aborted attempts (one LitSearch KG start and two `single_kg` test starts, each rerun in full above; two SQA dev reruns).

## 2. Evaluation results

### 2.1 RQ1: ScholarQA-CS2 test, `single_kg` vs `multi_kg`

Paired over the 100 test questions; difference = `single_kg` − `multi_kg`.

| Metric | n | `multi_kg` | `single_kg` | Difference | 95% CI |
|---|---|---|---|---|---|
| `global_avg` (primary) | 100 | 0.783 | 0.793 | +0.010 | [−0.027, +0.047] |
| `ingredient_recall` | 100 | 0.412 | 0.352 | −0.060 | [−0.105, −0.016] |
| `answer_precision` | 100 | 0.832 | 0.965 | +0.133 | [+0.072, +0.198] |
| `citation_precision` | 100 | 0.947 | 0.941 | −0.006 | [−0.066, +0.056] |
| `citation_recall` | 100 | 0.940 | 0.912 | −0.028 | [−0.090, +0.035] |

Scorer-reported means with standard errors:

| Metric | `multi_kg` | `single_kg` |
|---|---|---|
| `global_avg` | 0.7829 ± 0.0154 | 0.7926 ± 0.0139 |
| `ingredient_recall` | 0.4122 ± 0.0218 | 0.3518 ± 0.0181 |
| `answer_precision` | 0.8317 ± 0.0289 | 0.9650 ± 0.0178 |
| `citation_precision` | 0.9472 ± 0.0219 | 0.9413 ± 0.0219 |
| `citation_recall` | 0.9405 ± 0.0219 | 0.9125 ± 0.0231 |

**Verdict: RQ1 not supported.** The `global_avg` interval includes 0. The budgets were not matched: `single_kg` used 3.6× the tokens of `multi_kg` (section 3.2).

### 2.2 RQ2: PaperFindingBench test, `multi_kg` vs `multi_nokg`

Paired over the 267 test queries; difference = KG − non-KG. *Covered* queries have at least one gold paper that is a `:Paper` node in the graph.

| Slice | n | non-KG | KG | Difference | 95% CI |
|---|---|---|---|---|---|
| `adjusted_f1_micro_avg` (primary) | 267 | 0.0545 | 0.0574 | +0.0029 | [−0.0043, +0.0097] |
| adjusted F1, semantic | 194 | 0.0576 | 0.0541 | −0.0035 | [−0.0115, +0.0039] |
| adjusted F1, specific | 38 | 0.0624 | 0.1009 | +0.0385 | [+0.0193, +0.0602] |
| adjusted F1, metadata | 35 | 0.0293 | 0.0284 | −0.0009 | [−0.0226, +0.0200] |
| adjusted F1, covered | 31 | 0.0294 | 0.0393 | +0.0099 | [−0.0170, +0.0344] |
| adjusted F1, uncovered | 236 | 0.0578 | 0.0598 | +0.0019 | [−0.0057, +0.0088] |
| recall@30 (all) | 267 | 0.0916 | 0.1240 | +0.0324 | [+0.0118, +0.0564] |
| recall@30, semantic | 194 | 0.0345 | 0.0331 | −0.0014 | [−0.0068, +0.0033] |
| recall@30, specific | 38 | 0.4342 | 0.6711 | +0.2368 | [+0.1053, +0.3684] |
| recall@30, metadata | 35 | 0.0361 | 0.0340 | −0.0020 | [−0.0261, +0.0200] |
| recall@30, covered | 31 | 0.0820 | 0.1461 | +0.0640 | [−0.0106, +0.1632] |
| recall@30, uncovered | 236 | 0.0929 | 0.1211 | +0.0283 | [+0.0081, +0.0520] |

Coverage of the test queries: semantic 8/194, specific 4/38, metadata 19/35; total 31/267.

Gold papers returned by only one arm: 21 only by KG (10 via Semantic Scholar search only, 6 via `cites` only, 5 via several paths; 17 not a graph node, 4 a graph node), 14 only by non-KG.

Scorer-reported metrics:

| Metric | non-KG | KG |
|---|---|---|
| `score_paper_finder` / `semantic_f1` | 0.0576 | 0.0541 |
| `score_paper_finder` / `specific_f1` | 0.0624 | 0.1009 |
| `score_paper_finder` / `metadata_f1` | 0.0293 | 0.0284 |
| `score_paper_finder` / `adjusted_f1_micro_avg` | 0.0545 | 0.0574 |
| `score_paper_finder` / `stderr` | 0.0051 | 0.0049 |

**Verdict: RQ2 not supported.** The primary interval includes 0. The specific-query slice (adjusted F1 and recall@30) is a per-type finding only.

### 2.3 RQ2 secondary: LitSearch, `multi_kg` vs `multi_nokg`

Paired over the 597 queries; recall is computed after dropping returned papers outside the 64,183-paper LitSearch corpus.

| Slice | n | non-KG | KG | Difference | 95% CI |
|---|---|---|---|---|---|
| recall@20 (all) | 597 | 0.296 | 0.312 | +0.016 | [−0.016, +0.047] |
| recall@5 (all) | 597 | 0.296 | 0.312 | +0.016 | [−0.016, +0.047] |
| recall@20, broad | 155 | 0.272 | 0.278 | +0.005 | [−0.058, +0.069] |
| recall@20, specific | 442 | 0.304 | 0.324 | +0.019 | [−0.016, +0.054] |
| recall@20, covered | 112 | 0.253 | 0.465 | +0.212 | [+0.127, +0.297] |
| recall@20, uncovered | 485 | 0.306 | 0.276 | −0.030 | [−0.061, +0.001] |

recall@5 equals recall@20 on 597/597 queries in both arms: after the corpus filter, few returned papers remain (mean 1.23 in non-KG, 1.51 in KG). Zero recall@20: 414 non-KG, 403 KG. Covered queries: 112/597.

### 2.4 Knowledge-graph coverage of the benchmarks

Gold corpus ids that are `:Paper` nodes in the 200,000-paper graph (`scripts/bench_coverage.py`):

| Benchmark | Split | Gold ids in KG | Queries with no gold in KG |
|---|---|---|---|
| PaperFindingBench | validation | 50/319 (15.7%) | 60/66 (90.9%) |
| PaperFindingBench | test | 94/910 (10.3%) | 236/267 (88.4%) |
| LitSearch | full | 114/639 (17.8%) | 485/597 (81.2%) |

### 2.5 Development runs

| Run | Metric | Value |
|---|---|---|
| PaperFindingBench validation, `multi_nokg`, depth 30 | `score_paper_finder` / `semantic_f1` | 0.0703 |
| PaperFindingBench validation, `multi_nokg`, depth 30 | `score_paper_finder` / `specific_f1` | 0.0379 |
| PaperFindingBench validation, `multi_nokg`, depth 30 | `score_paper_finder` / `metadata_f1` | 0.0000 |
| PaperFindingBench validation, `multi_nokg`, depth 30 | `score_paper_finder` / `adjusted_f1_micro_avg` | 0.0569 |
| PaperFindingBench validation, `multi_nokg`, depth 30 | `score_paper_finder` / `stderr` | 0.0109 |
| PaperFindingBench validation, `multi_kg`, depth 30 | `score_paper_finder` / `semantic_f1` | 0.0663 |
| PaperFindingBench validation, `multi_kg`, depth 30 | `score_paper_finder` / `specific_f1` | 0.0609 |
| PaperFindingBench validation, `multi_kg`, depth 30 | `score_paper_finder` / `metadata_f1` | 0.0000 |
| PaperFindingBench validation, `multi_kg`, depth 30 | `score_paper_finder` / `adjusted_f1_micro_avg` | 0.0574 |
| PaperFindingBench validation, `multi_kg`, depth 30 | `score_paper_finder` / `stderr` | 0.0113 |
| ScholarQA-CS2 dev, `multi_kg` | `global_avg` | 0.7630 |
| ScholarQA-CS2 dev, `multi_kg` | `ingredient_recall` | 0.3272 |
| ScholarQA-CS2 dev, `multi_kg` | `answer_precision` | 0.8167 |
| ScholarQA-CS2 dev, `multi_kg` | `citation_precision` | 0.9572 |
| ScholarQA-CS2 dev, `multi_kg` | `citation_recall` | 0.9508 |
| ScholarQA-CS2 dev, `multi_nokg` | `global_avg` | 0.7260 |
| ScholarQA-CS2 dev, `multi_nokg` | `ingredient_recall` | 0.3106 |
| ScholarQA-CS2 dev, `multi_nokg` | `answer_precision` | 0.8350 |
| ScholarQA-CS2 dev, `multi_nokg` | `citation_precision` | 0.8871 |
| ScholarQA-CS2 dev, `multi_nokg` | `citation_recall` | 0.8712 |
| ScholarQA-CS2 dev (`--limit 2`), `single_kg`, recursion_limit 50 | `global_avg` | 0.8981 |
| ScholarQA-CS2 dev (`--limit 2`), `single_kg`, recursion_limit 50 | `ingredient_recall` | 0.5923 |
| ScholarQA-CS2 dev (`--limit 2`), `single_kg`, recursion_limit 50 | `answer_precision` | 1.0000 |
| ScholarQA-CS2 dev (`--limit 2`), `single_kg`, recursion_limit 50 | `citation_precision` | 1.0000 |
| ScholarQA-CS2 dev (`--limit 2`), `single_kg`, recursion_limit 50 | `citation_recall` | 1.0000 |

PaperFindingBench validation, paired KG − non-KG over 66 queries: +0.0005 [−0.0134, +0.0145] (percentile bootstrap). The depth cap of 30 was fixed on these runs.

## 3. Execution traces

### 3.1 What is logged per sample

| Run | Logged trace |
|---|---|
| PaperFindingBench, LitSearch | the returned list; every candidate with its sub-question ids, fused score and `paths` (how it was found: `s2_search`, `paper_ft`, `entity_ft`, `cites`, `cited_by`, `coupled`, `concept`); `budget_used` (LLM tokens; tool calls = Cypher queries + HTTP requests); request-cache hits, misses and failed requests; date-filter counts; the scorer's per-query precision, recall and id checks |
| ScholarQA-CS2 `multi_kg` | the rendered answer, candidates with paths, `budget_used`, date-filter counts, and the scorer's full grading (rubric items with reasoning, irrelevant paragraphs, claim-citation support). The Planner's sub-questions are in the Planner cache. This run predates the per-claim checker logging, so it has no `check_round0` |
| ScholarQA-CS2 `single_kg` | the same, plus `single_agent` (turns, tool calls by name, sub-questions, evidence count, failed searches, tokens by part, latency, step-limit flag), `validation_round0` and `check_round0` (the citation checker's verdict per claim and per citation) |

### 3.2 Aggregate trace statistics

Retrieval runs (per query unless stated):

| | PFB non-KG | PFB KG | LitSearch non-KG | LitSearch KG |
|---|---|---|---|---|
| LLM tokens | 491 | 4,715 | 489 | 4,428 |
| Tool calls (Cypher + HTTP) | 1.7 | 12.9 | 1.6 | 12.0 |
| Seconds | 21.9 | 15.1 | 9.0 | 5.8 |
| Candidates | 28.7 | 26.4 | 27.3 | 25.3 |
| Returned papers | 17.7 | 16.8 | 23.4 | 22.1 |
| Depth cap of 30 reached (queries) | 41 | 35 | 246 | 200 |
| Request cache hits / misses / failed (total) | 1 / 716 / 10 | 195 / 522 / 9 | 74 / 887 / 6 | 413 / 511 / 2 |
| Date filter kept / dropped / unknown (total) | 5,044 / 2,616 / 215 | 4,771 / 2,272 / 175 | no cutoff, not applied | no cutoff, not applied |
| Candidate path entries (total) | `s2_search` 7,660 | `s2_search` 6,554, `concept` 1,223, `cites` 641, `coupled` 459, `paper_ft` 209, `cited_by` 184, `entity_ft` 40 | `s2_search` 16,326 | `s2_search` 14,136, `concept` 4,182, `coupled` 1,461, `cites` 1,119, `paper_ft` 484, `cited_by` 476, `entity_ft` 95 |
| Share of returned papers found only through the graph | 0.000 | 0.153 | 0.000 | 0.117 |
| Queries scoring 0 | 111 | 108 | 414 | 403 |

PaperFindingBench scorer diagnostics: the scorer's own publication-date lookup marked 9,199 of 9,199 returned ids `invalid_corpusids`. That check only fills diagnostic fields in the score metadata; it does not enter the F1.

ScholarQA-CS2 test (per question unless stated):

| | `multi_kg` | `single_kg` |
|---|---|---|
| Tokens (mean / median / max) | 23,421 / 21,315 / 69,665 | 84,911 / 80,048 / 278,334 |
| Tool calls | 31.6 | 21.5 |
| Seconds | 58 | 57 |
| Candidates | 21.0 | 34.4 |
| Candidate path entries (total) | `s2_search` 1,749, `concept` 1,192, `coupled` 418, `cites` 275, `paper_ft` 175, `cited_by` 97, `entity_ft` 44 | `concept` 4,896, `cites` 1,848, `coupled` 1,763, `s2_search` 983, `paper_ft` 750, `cited_by` 511, `entity_ft` 3 |
| Date filter kept / dropped / unknown (total) | 2,100 / 1,268 / 24 | 3,814 / 778 / 142 |
| Sub-questions (questions with 1 / 2 / 3) | 18 / 49 / 33 | 95 / 5 / 0 |
| Sample errors | 0 | 0 |

`single_kg` agent trace, over the 100 test questions:

- Agent turns: mean 9.4, median 9, max 24. Step limit (50) reached: 0.
- Tool calls per question: `verify_citation` 4.06, `get_evidence` 1.78, `search_kg` 1.43, `search_semantic_scholar` 1.22, `revision` 0.01. Questions without `get_evidence`: 4. (`revision` is not one of the four tools: the model requested it once and the call failed.)
- Evidence ids handed out: mean 6.1. Failed Semantic Scholar searches: 3.
- Tokens per question by part: agent 71,535, final_answer 7,495, verify_citation 5,881. The metrics-only citation check (not in `budget_used`) used 6,024.
- Agent latency: mean 36.2 s.

`single_kg` citation check of the final answers (`check_round0`, the project's own judge) and structural validation (`validation_round0`):

- Claims judged: 456: supported 417 (91.4%), partial 29 (6.4%), unsupported 10 (2.2%). Per citation: supported 423, partial 163, unsupported 20. Judge calls 653, judge errors 0.
- Citations in the raw answers: 615; invalid ids dropped: 9; uncited factual claims: 9; transitions turned into claims: 0; mean invalid-reference rate 0.0100.

### 3.3 Example trace: PaperFindingBench `specific_13`

Chosen as the first specific query (by id) where the KG arm returned a gold paper that the non-KG arm missed, through a graph path. It illustrates the mechanism; it is not typical (see section 2.2).

**Query:** SciGLM paper

**Cutoff:** `2025-06-01`. **Gold papers:** 1 (0 in the graph).

**Planner sub-questions** (shared by both arms through the Planner cache):

- `SQ1`: What is the architecture and training methodology of the SciGLM model?

| Arm | adjusted F1 | recall@30 | Returned | Candidates | LLM tokens | Tool calls | Cache hits / misses / failed | Date filter kept / dropped / unknown | Seconds |
|---|---|---|---|---|---|---|---|---|---|
| non-KG | 0.0000 | 0.0000 | 12 | 15 | 380 | 1 | 0 / 2 / 0 | 12 / 3 / 0 | 15.7 |
| KG | 0.1429 | 1.0000 | 13 | 16 | 2,588 | 9 | 1 / 2 / 0 | 13 / 3 / 0 | 20.1 |

Top 10 returned by the KG arm (★ = gold):

| Rank | Corpus id | Title | Sub-questions | Paths | Fused score |
|---|---|---|---|---|---|
| 1 | `266999634` ★ | SciGLM: Training scientific language models with self-reflective instruction annotation a… | SQ1 | cites<-s2:270440374, cites<-s2:272827663 | 0.0164 |
| 2 | `278904636` | Transforming jet flavour tagging at ATLAS | SQ1 | s2_search | 0.0161 |
| 3 | `278166127` | Leveraging Modified Ex Situ Tomography Data for Segmentation of In Situ Synchrotron X-Ray… | SQ1 | s2_search | 0.0159 |
| 4 | `273482158` | How Do Multilingual Language Models Remember Facts? | SQ1 | s2_search | 0.0154 |
| 5 | `59600431` | From Detection of Individual Metastases to Classification of Lymph Node Status at the Pat… | SQ1 | s2_search | 0.0152 |
| 6 | `268666984` | Comprehensive Reassessment of Large-Scale Evaluation Outcomes in LLMs: A Multifaceted Sta… | SQ1 | s2_search | 0.0149 |
| 7 | `259120020` | Automatic UAV-based airport pavement inspection using mixed real and virtual scenarios | SQ1 | s2_search | 0.0147 |
| 8 | `271957128` | Foundation Models for Music: A Survey | SQ1 | s2_search | 0.0145 |
| 9 | `270440431` | GluPredKit: Development and User Evaluation of a Standardization Software for Blood Gluco… | SQ1 | s2_search | 0.0141 |
| 10 | `222133313` | Learning the Step-size Policy for the Limited-Memory Broyden-Fletcher-Goldfarb-Shanno Alg… | SQ1 | s2_search | 0.0139 |

Top 10 returned by the non-KG arm (★ = gold):

| Rank | Corpus id | Title | Sub-questions | Paths | Fused score |
|---|---|---|---|---|---|
| 1 | `278904636` | Transforming jet flavour tagging at ATLAS | SQ1 | s2_search | 0.0161 |
| 2 | `278166127` | Leveraging Modified Ex Situ Tomography Data for Segmentation of In Situ Synchrotron X-Ray… | SQ1 | s2_search | 0.0159 |
| 3 | `273482158` | How Do Multilingual Language Models Remember Facts? | SQ1 | s2_search | 0.0154 |
| 4 | `59600431` | From Detection of Individual Metastases to Classification of Lymph Node Status at the Pat… | SQ1 | s2_search | 0.0152 |
| 5 | `268666984` | Comprehensive Reassessment of Large-Scale Evaluation Outcomes in LLMs: A Multifaceted Sta… | SQ1 | s2_search | 0.0149 |
| 6 | `259120020` | Automatic UAV-based airport pavement inspection using mixed real and virtual scenarios | SQ1 | s2_search | 0.0147 |
| 7 | `271957128` | Foundation Models for Music: A Survey | SQ1 | s2_search | 0.0145 |
| 8 | `270440431` | GluPredKit: Development and User Evaluation of a Standardization Software for Blood Gluco… | SQ1 | s2_search | 0.0141 |
| 9 | `222133313` | Learning the Step-size Policy for the Limited-Memory Broyden-Fletcher-Goldfarb-Shanno Alg… | SQ1 | s2_search | 0.0139 |
| 10 | `3690972` | Covariate-modulated local false discovery rate for genome-wide association studies | SQ1 | s2_search | 0.0137 |

The gold paper `266999634` is not a graph node. The KG arm reached it through `cites<-s2:270440374`, `cites<-s2:272827663`: graph papers that cite it, whose reference was resolved to a corpus id through Semantic Scholar. The non-KG arm's search did not return it.
Gold papers missing from the KG arm's list: 0 of 1.

### 3.4 Example trace: ScholarQA-CS2 question `0`, `multi_kg`

The first test question, shown for both arms. **Question:** Teach me about all latest progress on diagnosis, such as counterfactual explanation, of VLM models like CLIP

**Cutoff:** `2025-05`. Scores: `global_avg` 0.692, `ingredient_recall` 0.269, `answer_precision` 0.500, `citation_precision` 1.000, `citation_recall` 1.000.

Pipeline trace (Planner → KG agent → date filter → Reader → Writer → checker):

- Planner `SQ1`: What is the latest progress on diagnosis of VLM models like CLIP?
- Planner `SQ2`: What is the latest progress on counterfactual explanation of VLM models like CLIP?
- KG agent: 22 candidates after the date filter; paths `s2_search` 22. Date filter: `{"kept": 22, "dropped": 18, "unknown": 0}`.
- Budget for the whole pipeline: `{"tokens": 19593, "tool_calls": 28}`. Wall clock 73 s.
- Final answer: 2 sections (“Diagnosis and Robustness of Vision-Language Models”, 5 citations; “Counterfactual Explanation and Interpretability of Vision-Language Models”, 3 citations). Full text in section 4.1.

Top 5 candidates the Reader received:

| Rank | Corpus id | Title | Sub-questions | Paths | Full text from KG |
|---|---|---|---|---|---|
| 1 | `265257476` | Improving Visual Counterfactual Explanation Models for Image Classification via CLIP | SQ2 | s2_search | no (abstract only) |
| 2 | `275757940` | KPL: Training-Free Medical Knowledge Mining of Vision-Language Models | SQ1 | s2_search | no (abstract only) |
| 3 | `271939908` | Unlocking The Potential Of Vision-Language Models For Mammography Analysis | SQ1 | s2_search | no (abstract only) |
| 4 | `259991729` | Identifying Interpretable Subspaces in Image Representations | SQ2 | s2_search | no (abstract only) |
| 5 | `237386023` | Learning to Prompt for Vision-Language Models | SQ2 | s2_search | no (abstract only) |

ScholarQA-CS2 grading:

| Rubric item | Weight | Score | Criterion | Grader's reasoning |
|---|---|---|---|---|
| `answer_critical_0` | 0.154 | 0.0 | Introduce Vision-Language Models (VLMs) and CLIP, explaining their capabilities and significance | The response jumps straight into listing recent research literature without providing a foundational introduction to VLMs or CLIP, nor explaining their core architecture, zero-shot capabilities, or general significance. |
| `answer_critical_1` | 0.154 | 0.0 | Explain what counterfactual explanations are and their importance for VLM diagnosis | The response mentions counterfactual explanation models and counterfactual images in context of specific papers, but fails to define what a counterfactual explanation actually is (e.g., 'what-if' scenarios, minimal inpu… |
| `answer_critical_2` | 0.154 | 0.5 | Discuss specific frameworks and methods for generating counterfactual explanations in VLMs | The response briefly summarizes a couple of methods (such as using CLIP as an auxiliary model in visual counterfactual explanation models and Automatic Feature Explanation using Contrasting Concepts), but does not discu… |
| `answer_critical_3` | 0.154 | 0.5 | Provide applications and case studies demonstrating how counterfactual explanations diagnose specific issues… | The response briefly mentions using counterfactual interpretation to 'eliminate spurious concepts', but does not provide detailed applications or case studies (such as bias detection or robustness testing). |
| `answer_critical_4` | 0.154 | 0.5 | List other diagnostic approaches beyond counterfactual explanations for VLMs | The response touches upon other interpretability/diagnostic techniques, such as using Sparse Autoencoders to enhance monosemanticity of neurons for visual encoder steering, as well as prompt distillation. |
| `valuable_0` | 0.077 | 0.0 | Discuss challenges and limitations in implementing VLM diagnostic techniques | The response does not explicitly discuss the challenges or limitations associated with implementing diagnostic techniques for VLMs (e.g., high computational cost, coarse-grained explanations, logical inconsistency). |
| `valuable_1` | 0.077 | 0.0 | Provide medical/healthcare applications of counterfactual explanations for VLMs | While the response lists several medical applications of VLMs in the first paragraph (such as Mammo-CLIP and CT interpretation), none of these medical applications incorporate counterfactual explanations. The counterfac… |
| `valuable_2` | 0.077 | 0.5 | Describe recent advances and evaluation metrics in VLM diagnosis | The response references recent papers (with citation markers) and mentions specific evaluation metrics relevant to counterfactual diagnosis, such as Near-KP and number of edits. |

Answer precision: 1 of 2 paragraphs judged irrelevant: “Four state-of-the-art vision-language models, namely CLIP, BiomedCLIP, PubMedCLIP, and ALIGN, have been evaluated on br…”.
Citation grading: 6 claims extracted, 6 fully supported by their cited excerpts.

### 3.5 Example trace: ScholarQA-CS2 question `0`, `single_kg`

Scores: `global_avg` 0.827, `ingredient_recall` 0.308, `answer_precision` 1.000, `citation_precision` 1.000, `citation_recall` 1.000.

Agent trace (`single_agent`):

```json
{
  "arm": "single_kg",
  "recursion_limit": 50,
  "hit_recursion_limit": false,
  "agent_turns": 11,
  "tool_calls_by_name": {
    "search_kg": 2,
    "search_semantic_scholar": 1,
    "get_evidence": 2,
    "verify_citation": 5
  },
  "sub_questions": [
    {
      "sq_id": "SQ1",
      "text": "latest progress on diagnosis and counterfactual explanation of VLM models like CLIP"
    }
  ],
  "evidence_ids": 5,
  "failed_searches": 0,
  "tokens": {
    "agent": 95817,
    "final_answer": 8408,
    "verify_citation": 4501
  },
  "latency_s": 52.929
}
```

Budget `{"tokens": 108726, "tool_calls": 28}`; date filter `{"kept": 49, "dropped": 11, "unknown": 0}`; 48 papers seen by the agent; metrics-only check 4,552 tokens; wall clock 69 s.

Structural validation (`validation_round0`): `{"raw_citation_count": 5, "dropped_ids": [], "uncited_claims": [], "reclassified_transitions": [], "invalid_reference_rate": 0.0}`

Citation check of the final answer (`check_round0`):

| Claim | Label | Per citation | Judge's rationale |
|---|---|---|---|
| C1 | supported | E2: supported | The evidence explicitly states that Grad-ECLIP is a gradient-based visual and textual explanation method for CLIP that generates heat maps by applying channel and spatial weights to token features, specifically noting that it avoids relying on sparse self-attention maps like previous Transformer me… |
| C2 | partial | E4: partial | The evidence supports that FALCON uses contrastive interpretation with lowly activating counterfactual images and CLIP to eliminate spurious concepts. However, the claim states it uses these to "explain and eliminate spurious concepts from image representations" (implying it eliminates the concepts… |
| C3 | supported | E5: supported | The evidence describes a framework that integrates vision-language models, graph neural networks, and counterfactual reasoning (along with prototype learning) to explain medical decisions and support diagnosis. Therefore, the claim is fully supported by the evidence. |
| C4 | supported | E1: supported | The evidence explicitly states that the proposed method introduces Contrastive Language-Image Pretraining (CLIP) as an auxiliary model to improve visual counterfactual explanations for the image classification task, which directly supports the claim. |
| C5 | supported | E3: supported | The evidence explicitly states that the framework interprets latent tokens of vision models using natural language ('interpreting vision transformer's latent tokens with natural language') and allows model editing to control reasoning behaviors and reduce spurious correlations ('allows for model ed… |

ScholarQA-CS2 grading:

| Rubric item | Weight | Score | Criterion | Grader's reasoning |
|---|---|---|---|---|
| `answer_critical_0` | 0.154 | 0.0 | Introduce Vision-Language Models (VLMs) and CLIP, explaining their capabilities and significance | The response jumps directly into describing diagnostic frameworks without providing an introduction to Vision-Language Models (VLMs) or CLIP, nor explaining their baseline capabilities or significance. |
| `answer_critical_1` | 0.154 | 0.0 | Explain what counterfactual explanations are and their importance for VLM diagnosis | The response mentions counterfactual explanations in passing (e.g., 'lowly activating counterfactual images', 'counterfactual reasoning') but fails to define what a counterfactual explanation actually is (such as 'what-… |
| `answer_critical_2` | 0.154 | 0.5 | Discuss specific frameworks and methods for generating counterfactual explanations in VLMs | The response names specific methods and frameworks involving counterfactuals (such as FALCON using contrastive interpretation with counterfactual images, and GNNs combined with counterfactual reasoning), though the desc… |
| `answer_critical_3` | 0.154 | 0.5 | Provide applications and case studies demonstrating how counterfactual explanations diagnose specific issues… | The response briefly notes applications like eliminating spurious concepts from image representations, explaining medical decisions, and reducing spurious correlations, but does not provide detailed case studies or conc… |
| `answer_critical_4` | 0.154 | 0.5 | List other diagnostic approaches beyond counterfactual explanations for VLMs | The response lists other diagnostic methods such as Grad-ECLIP (gradient-based spatial/channel heatmaps) and interpreting latent tokens using natural language for model editing. |
| `valuable_0` | 0.077 | 0.0 | Discuss challenges and limitations in implementing VLM diagnostic techniques | The response does not discuss the challenges or limitations associated with implementing VLM diagnostic techniques (e.g., computational overhead, coarse explanations, etc.). |
| `valuable_1` | 0.077 | 0.5 | Provide medical/healthcare applications of counterfactual explanations for VLMs | The response briefly mentions combining vision-language models with graph neural networks and counterfactual reasoning to explain medical decisions. |
| `valuable_2` | 0.077 | 0.5 | Describe recent advances and evaluation metrics in VLM diagnosis | The response describes several recent advances (Grad-ECLIP, FALCON, latent token interpretation), but completely omits evaluation metrics (such as mIoU, accuracy improvements, etc.). |

Answer precision: 0 of 1 paragraph judged irrelevant.
Citation grading: 5 claims extracted, 5 fully supported by their cited excerpts.

## 4. Raw outputs

Complete per-sample outputs (every answer and candidate list) are in the Inspect logs; this section has the full outputs of the example question and query, and every per-sample score.

### 4.1 Full answer: ScholarQA-CS2 question `0`, `multi_kg`

<details><summary>ScholarQA-CS2 JSON as submitted to the scorer</summary>

```json
{
  "sections": [
    {
      "title": "Diagnosis and Robustness of Vision-Language Models",
      "text": "Four state-of-the-art vision-language models, namely CLIP, BiomedCLIP, PubMedCLIP, and ALIGN, have been evaluated on breast density and BI-RADS assessment tasks using mammography datasets [1]. Fine-tuning pre-trained models on mammography-specific data enhances model performance with varying degrees of improvement across different tasks and models [1]. To address the vulnerability of CLIP to adversarial attacks in safety-critical applications, Adversarial Prompt Distillation optimizes prompts for both visual and textual modalities while distilling knowledge from a clean pre-trained teacher model [2]. Mammo-CLIP is a vision-language foundation model pre-trained on screening mammogram-report pairs to address dataset diversity and size constraints in computer-aided diagnosis for breast cancer [3]. A fine-grained vision-language model approach matches anatomical regions of CT images with corresponding report descriptions to perform contrastive pre-training for anatomy-level interpretation [4]. Knowledge Proxy Learning mines knowledge from CLIP for medical image classification through text proxy optimization and multimodal proxy learning to overcome issues with single category names and the modal gap [5].",
      "citations": [
        {
          "id": "[1]",
          "title": "Unlocking The Potential Of Vision-Language Models For Mammography Analysis",
          "snippets": [
            "Mammography is the most important diagnostic tool for early detection of breast cancer, which accounts for a significant proportion of cancer-related mortality in women. Computer-aided diagnosis systems, especially those empowered by deep neural networks, offer promising advancements in mammographic analysis. This paper evaluates four state-of-the-art Vision-Language Models (VLMs), namely CLIP, BiomedCLIP, PubMedCLIP, and ALIGN, on two essential tasks: Breast Density and BI-RADS Assessment. Leveraging VinDr-Mammo and EMBED datasets, our experiments investigate both zero-shot and fine-tuning approaches, as well as the impact of dataset distribution, data efficiency, and under-sampling techniques. Our findings indicate that fine-tuning pre-trained models on mammography-specific data significantly enhanced model performance with varying degrees of improvement across different tasks and models."
          ]
        },
        {
          "id": "[2]",
          "title": "Adversarial Prompt Distillation for Vision-Language Models",
          "snippets": [
            "Large pre-trained Vision-Language Models (VLMs) such as Contrastive Language-Image Pre-training (CLIP) have been shown to be susceptible to adversarial attacks, raising concerns about their deployment in safety-critical applications like autonomous driving and medical diagnosis. One promising approach for robustifying pre-trained VLMs is Adversarial Prompt Tuning (APT), which applies adversarial training during the process of prompt tuning. However, existing APT methods are mostly single-modal methods that design prompt(s) for only the visual or textual modality, limiting their effectiveness in either robustness or clean accuracy. In this work, we propose Adversarial Prompt Distillation (APD), a bimodal knowledge distillation framework that enhances APT by integrating it with multi-modal knowledge transfer. APD optimizes prompts for both visual and textual modalities while distilling knowledge from a clean pre-trained teacher CLIP model. Extensive experiments on multiple benchmark datasets demonstrate the superiority of our APD method over the current state-of-the-art APT methods in terms of both adversarial robustness and clean accuracy. The effectiveness of APD also validates the possibility of using a non-robust teacher to improve the generalization and robustness of fine-tuned VLMs."
          ]
        },
        {
          "id": "[3]",
          "title": "Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography",
          "snippets": [
            "The lack of large and diverse training data on Computer-Aided Diagnosis (CAD) in breast cancer detection has been one of the concerns that impedes the adoption of the system. Recently, pre-training with large-scale image text datasets via Vision-Language models (VLM) (\\eg CLIP) partially addresses the issue of robustness and data efficiency in computer vision (CV). This paper proposes Mammo-CLIP, the first VLM pre-trained on a substantial amount of screening mammogram-report pairs, addressing the challenges of dataset diversity and size. Our experiments on two public datasets demonstrate strong performance in classifying and localizing various mammographic attributes crucial for breast cancer detection, showcasing data efficiency and robustness similar to CLIP in CV. We also propose Mammo-FActOR, a novel feature attribution method, to provide spatial interpretation of representation with sentence-level granularity within mammography reports. Code is available publicly: \\url{https://github.com/batmanlab/Mammo-CLIP}."
          ]
        },
        {
          "id": "[4]",
          "title": "Large-scale and Fine-grained Vision-language Pre-training for Enhanced CT Image Understanding",
          "snippets": [
            "Artificial intelligence (AI) shows great potential in assisting radiologists to improve the efficiency and accuracy of medical image interpretation and diagnosis. However, a versatile AI model requires large-scale data and comprehensive annotations, which are often impractical in medical settings. Recent studies leverage radiology reports as a naturally high-quality supervision for medical images, using contrastive language-image pre-training (CLIP) to develop language-informed models for radiological image interpretation. Nonetheless, these approaches typically contrast entire images with reports, neglecting the local associations between imaging regions and report sentences, which may undermine model performance and interoperability. In this paper, we propose a fine-grained vision-language model (fVLM) for anatomy-level CT image interpretation. Specifically, we explicitly match anatomical regions of CT images with corresponding descriptions in radiology reports and perform contrastive pre-training for each anatomy individually. Fine-grained alignment, however, faces considerable false-negative challenges, mainly from the abundance of anatomy-level healthy samples and similarly diseased abnormalities. To tackle this issue, we propose identifying false negatives of both normal and abnormal samples and calibrating contrastive learning from patient-level to disease-aware pairing. We curated the largest CT dataset to date, comprising imaging and report data from 69,086 patients, and conducted a comprehensive evaluation of 54 major and important disease diagnosis tasks across 15 main anatomies. Experimental results demonstrate the substantial potential of fVLM in versatile medical image interpretation. In the zero-shot classification task, we achieved an average AUC of 81.3% on 54 diagnosis tasks, surpassing CLIP and supervised methods by 12.9% and 8.0%, respectively."
          ]
        },
        {
          "id": "[5]",
          "title": "KPL: Training-Free Medical Knowledge Mining of Vision-Language Models",
          "snippets": [
            "Visual Language Models such as CLIP excel in image recognition due to extensive image-text pre-training. However, applying the CLIP inference in zero-shot classification, particularly for medical image diagnosis, faces challenges due to: 1) the inadequacy of representing image classes solely with single category names; 2) the modal gap between the visual and text spaces generated by CLIP encoders. Despite attempts to enrich disease descriptions with large language models, the lack of class-specific knowledge often leads to poor performance. In addition, empirical evidence suggests that existing proxy learning methods for zero-shot image classification on natural image datasets exhibit instability when applied to medical datasets. \nTo tackle these challenges, we introduce the Knowledge Proxy Learning (KPL) to mine knowledge from CLIP. \nKPL is designed to leverage CLIP's multimodal understandings for medical image classification through Text Proxy Optimization and Multimodal Proxy Learning.\nSpecifically, KPL retrieves image-relevant knowledge descriptions from the constructed knowledge-enhanced base to enrich semantic text proxies.\nIt then harnesses input images and these descriptions, encoded via CLIP, to stably generate multimodal proxies that boost the zero-shot classification performance.\nExtensive experiments conducted on both medical and natural image datasets demonstrate that KPL enables effective zero-shot image classification, outperforming all baselines. These findings highlight the great potential in this paradigm of mining knowledge from CLIP for medical image classification and broader areas."
          ]
        }
      ]
    },
    {
      "title": "Counterfactual Explanation and Interpretability of Vision-Language Models",
      "text": "Integrating CLIP as an auxiliary model in visual counterfactual explanation models helps obtain better feature pairs of query and distractor classes, improving metrics like Near-KP and number of edits [6]. Automatic Feature Explanation using Contrasting Concepts uses CLIP and a large captioning dataset to rank words into shared human-understandable concepts and applies contrastive interpretation using lowly activating counterfactual images to eliminate spurious concepts [7]. Sparse autoencoders applied to vision-language models like CLIP enhance the monosemanticity of individual neurons, allowing for interventions on the vision encoder that steer multimodal large language model outputs [8].",
      "citations": [
        {
          "id": "[6]",
          "title": "Improving Visual Counterfactual Explanation Models for Image Classification via CLIP",
          "snippets": [
            "Deep learning models have achieved remarkable success in the field of computer vision. However, improving the quality of visual counterfactual results continues to be a significant challenge. Visual counterfactual explanation, a task that highlights image regions that need alterations to reclassify them into a different category, allows for explanations that are more intuitively understandable to humans. In this paper, we propose a method that introduces Contrastive Language-overview Image Pretraining (CLIP) as an auxiliary model to obtain a better feature pair of the query class and the distractor class, leading to more accurate visual counterfactual explanations. Experimental results on CUB-200-2011 Dataset demonstrate that our method yields a 3% improvement in Near-KP and a 0.1 increase in the \"number of edits\" metric when generating explanations, outperforming existing state-of-the-art methods in the image classification task."
          ]
        },
        {
          "id": "[7]",
          "title": "Identifying Interpretable Subspaces in Image Representations",
          "snippets": [
            "We propose Automatic Feature Explanation using Contrasting Concepts (FALCON), an interpretability framework to explain features of image representations. For a target feature, FALCON captions its highly activating cropped images using a large captioning dataset (like LAION-400m) and a pre-trained vision-language model like CLIP. Each word among the captions is scored and ranked leading to a small number of shared, human-understandable concepts that closely describe the target feature. FALCON also applies contrastive interpretation using lowly activating (counterfactual) images, to eliminate spurious concepts. Although many existing approaches interpret features independently, we observe in state-of-the-art self-supervised and supervised models, that less than 20% of the representation space can be explained by individual features. We show that features in larger spaces become more interpretable when studied in groups and can be explained with high-order scoring concepts through FALCON. We discuss how extracted concepts can be used to explain and debug failures in downstream tasks. Finally, we present a technique to transfer concepts from one (explainable) representation space to another unseen representation space by learning a simple linear transformation. Code available at https://github.com/NehaKalibhat/falcon-explain."
          ]
        },
        {
          "id": "[8]",
          "title": "Sparse Autoencoders Learn Monosemantic Features in Vision-Language Models",
          "snippets": [
            "Sparse Autoencoders (SAEs) have recently gained attention as a means to improve the interpretability and steerability of Large Language Models (LLMs), both of which are essential for AI safety. In this work, we extend the application of SAEs to Vision-Language Models (VLMs), such as CLIP, and introduce a comprehensive framework for evaluating monosemanticity at the neuron-level in visual representations. To ensure that our evaluation aligns with human perception, we propose a benchmark derived from a large-scale user study. Our experimental results reveal that SAEs trained on VLMs significantly enhance the monosemanticity of individual neurons, with sparsity and wide latents being the most influential factors. Further, we demonstrate that applying SAE interventions on CLIP's vision encoder directly steers multimodal LLM outputs (e.g., LLaVA), without any modifications to the underlying language model. These findings emphasize the practicality and efficacy of SAEs as an unsupervised tool for enhancing both interpretability and control of VLMs. Code and benchmark data are available at https://github.com/ExplainableML/sae-for-vlm."
          ]
        }
      ]
    }
  ]
}
```

</details>

### 4.2 Full answer: ScholarQA-CS2 question `0`, `single_kg`

<details><summary>ScholarQA-CS2 JSON as submitted to the scorer</summary>

```json
{
  "sections": [
    {
      "title": "Diagnosis and Counterfactual Explanation of Vision-Language Models Like CLIP",
      "text": "Recent advances in diagnosing and explaining vision-language models like CLIP include gradient-based visual and textual explanation frameworks such as Grad-ECLIP, which uses channel and spatial weights to generate heat maps without relying on sparse self-attention maps [1]. Frameworks like FALCON use contrastive interpretation with lowly activating counterfactual images and pre-trained models such as CLIP to explain and eliminate spurious concepts from image representations [2]. Other approaches integrate vision-language models into diagnostic frameworks that combine graph neural networks with counterfactual reasoning to explain medical decisions [3]. Auxiliary usage of CLIP has also been explored to improve visual counterfactual explanations for image classification tasks [4]. Additionally, frameworks can interpret latent tokens of vision foundation models using natural language and allow model editing to control reasoning behaviors and reduce spurious correlations [5].",
      "citations": [
        {
          "id": "[1]",
          "title": "Grad-ECLIP: Gradient-Based Visual and Textual Explanations for CLIP",
          "snippets": [
            "Significant progress has been made in the improvement and downstream applications of the Contrastive Language-Image Pre-training (CLIP) vision-language model, while less attention has been paid to the interpretation of CLIP. We propose a Gradient-based visual and textual Explanation method for CLIP (Grad-ECLIP), which interprets the matching result of CLIP for a specific input image-text pair. By decomposing the encoder’s architecture and identifying the relationship between matching similarity and intermediate spatial features, Grad-ECLIP generates effective heat maps that reveal the impact of image regions or words on the CLIP results. Unlike previous Transformer interpretation methods that focus on utilizing self-attention maps, which are typically extremely sparse in CLIP, we produce high-quality visual explanations by applying channel and spatial weights to token features. Qualitative and quantitative evaluations verify the effectiveness and superiority of Grad-ECLIP compared with the state-of-the-art methods. Finally, a series of analyses are conducted based on our visual and textual explanation results, from which we explore the working mechanism of image-text matching, the strengths and limitations in attribution identification of CLIP, and the relationship between the concreteness/abstractness of a word and its usage in CLIP."
          ]
        },
        {
          "id": "[2]",
          "title": "Identifying Interpretable Subspaces in Image Representations",
          "snippets": [
            "We propose Automatic Feature Explanation using Contrasting Concepts (FALCON), an interpretability framework to explain features of image representations. For a target feature, FALCON captions its highly activating cropped images using a large captioning dataset (like LAION-400m) and a pre-trained vision-language model like CLIP. Each word among the captions is scored and ranked leading to a small number of shared, human-understandable concepts that closely describe the target feature. FALCON also applies contrastive interpretation using lowly activating (counterfactual) images, to eliminate spurious concepts. Although many existing approaches interpret features independently, we observe in state-of-the-art self-supervised and supervised models, that less than 20% of the representation space can be explained by individual features. We show that features in larger spaces become more interpretable when studied in groups and can be explained with high-order scoring concepts through FALCON. We discuss how extracted concepts can be used to explain and debug failures in downstream tasks. Finally, we present a technique to transfer concepts from one (explainable) representation space to another unseen representation space by learning a simple linear transformation. Code available at https://github.com/NehaKalibhat/falcon-explain."
          ]
        },
        {
          "id": "[3]",
          "title": "Interpretable Pulmonary Disease Diagnosis with Graph Neural Network and Counterfactual Explanations",
          "snippets": [
            "With recent fast development of artificial intelligence and related techniques, computer-aided diagnosis is increasingly emerging. During the process of automated diagnosis, the importance of explainable decision making has grown significantly. Traditional black-box models have often hindered the practical implementation of automated diagnosis algorithms. To address these challenges, we propose a novel framework that seamlessly integrates prototype learning with Graph Neural Networks (GNN) while also providing post-hoc explanations. On one hand, our model achieves intrinsic interpretability by reasoning based on the similarity calculations with prototypes for each disease. On the other hand, it employs counterfactual reasoning on graphs to pinpoint the most significant features for post-hoc explanations, supporting the diagnosis process. Building on these strengths, we integrate vision-language models to effectively harness multimodal patient information, thereby capturing a more detailed understanding of their medical condition. Our experiments on real Chinese EMRs of Pulmonary diseases demonstrate that our method not only delivers precise diagnoses but also accurately identifies medical findings substantiating the diagnoses."
          ]
        },
        {
          "id": "[4]",
          "title": "Improving Visual Counterfactual Explanation Models for Image Classification via CLIP",
          "snippets": [
            "Deep learning models have achieved remarkable success in the field of computer vision. However, improving the quality of visual counterfactual results continues to be a significant challenge. Visual counterfactual explanation, a task that highlights image regions that need alterations to reclassify them into a different category, allows for explanations that are more intuitively understandable to humans. In this paper, we propose a method that introduces Contrastive Language-overview Image Pretraining (CLIP) as an auxiliary model to obtain a better feature pair of the query class and the distractor class, leading to more accurate visual counterfactual explanations. Experimental results on CUB-200-2011 Dataset demonstrate that our method yields a 3% improvement in Near-KP and a 0.1 increase in the \"number of edits\" metric when generating explanations, outperforming existing state-of-the-art methods in the image classification task."
          ]
        },
        {
          "id": "[5]",
          "title": "Interpreting and Controlling Vision Foundation Models via Text Explanations",
          "snippets": [
            "Large-scale pre-trained vision foundation models, such as CLIP, have become de facto backbones for various vision tasks. However, due to their black-box nature, understanding the underlying rules behind these models' predictions and controlling model behaviors have remained open challenges. We present a framework for interpreting vision transformer's latent tokens with natural language. Given a latent token, our framework retains its semantic information to the final layer using transformer's local operations and retrieves the closest text for explanation. Our approach enables understanding of model visual reasoning procedure without needing additional model training or data collection. Based on the obtained interpretations, our framework allows for model editing that controls model reasoning behaviors and improves model robustness against biases and spurious correlations."
          ]
        }
      ]
    }
  ]
}
```

</details>

### 4.3 Full output: PaperFindingBench `specific_13`, KG arm

<details><summary>The AstaBench envelope as submitted to the scorer</summary>

```json
{
  "output": {
    "results": [
      {
        "paper_id": "266999634",
        "markdown_evidence": "SciGLM: Training scientific language models with self-reflective instruction annotation and tuning (2024). Large Language Models (LLMs) have shown promise in assisting scientific discovery. However, such applications are currently limited by LLMs' deficiencies in understanding intricate scientific concepts, deriving symbolic equations, and solving advanced numerical calculations. To bridge these gaps, we introduce SciInstruct, a suite of scientific instructions for training scientific language models capable of college-level scientific reasoning. Central to our approach is a novel self-reflective instruction annotation framework to address the data scarcity challenge in the science domain. This framework leverages existing LLMs to generate step-by-step reasoning for unlabelled scientific questions, followed by a process of self-reflective critic-and-revise. Applying this framework, we curated a diverse and high-quality dataset encompassing physics, chemistry, math, and formal proofs. We analyze the curated SciInstruct from multiple interesting perspectives (e.g., domain, scale, source, question type, answer length, etc.). To verify the effectiveness of SciInstruct, we fine-tuned different language models with SciInstruct, i.e., ChatGLM3 (6B and 32B), Llama3-8B-Instruct, and Mistral-7B: MetaMath, enhancing their scientific and mathematical reasoning capabilities, without sacrificing the language understanding capabilities of the base model. We release all codes and SciInstruct at https://github.com/THUDM/SciGLM."
      },
      {
        "paper_id": "278904636",
        "markdown_evidence": "Transforming jet flavour tagging at ATLAS (2025). Jet flavour tagging enables the identification of jets originating from heavy-flavour quarks in proton–proton collisions at the Large Hadron Collider, playing a critical role in its physics programmes. This paper presents GN2, a transformer-based flavour tagging algorithm deployed by the ATLAS Collaboration that represents a different methodology compared to previous approaches. Designed to classify jets based on the flavour of their constituent particles, GN2 processes low-level tracking information in an end-to-end architecture and incorporates physics-informed auxiliary training objectives to enhance both interpretability and performance. Its performance is validated in both simulation and collision data. The measured c-jet (light-jet) rejection in data is improved by a factor of 3.5 (1.8) for a 70% b-jet tagging efficiency, compared to the previous algorithm. GN2 provides substantial benefits for physics analyses involving heavy-flavour jets, such as measurements of Higgs boson pair production and the couplings of bottom and charm quarks to the Higgs boson, and demonstrates the impact of advanced machine learning methods in experimental particle physics. Identifying jets originating from heavy quarks plays a fundamental role in hadronic collider experiments. In this work, the ATLAS Collaboration describes and tests a transformer-based neural network architecture for jet flavour tagging based on low-level input and physics-inspired constraints."
      },
      {
        "paper_id": "278166127",
        "markdown_evidence": "Leveraging Modified Ex Situ Tomography Data for Segmentation of In Situ Synchrotron X-Ray Computed Tomography (2025). In situ synchrotron X-ray computed tomography enables dynamic material studies. However, automated segmentation remains challenging due to complex imaging artefacts - like ring and cupping effects - and limited training data. We present a methodology for deep learning-based segmentation by transforming high-quality ex situ laboratory data to train models for segmentation of in situ synchrotron data, demonstrated through a metal oxide dissolution study. Using a modified SegFormer architecture, our approach achieves segmentation performance (94.7% IoU) that matches human inter-annotator reliability (94.6% IoU). This indicates the model has reached the practical upper bound for this task, while reducing processing time by 2 orders of magnitude per 3D dataset compared to manual segmentation. The method maintains robust performance over significant morphological changes during experiments, despite training only on static specimens. This methodology can be readily applied to diverse materials systems, enabling the efficient analysis of the large volumes of time-resolved tomographic data generated in typical in situ experiments across scientific disciplines."
      },
      {
        "paper_id": "273482158",
        "markdown_evidence": "How Do Multilingual Language Models Remember Facts? (2024). Large Language Models (LLMs) store and retrieve vast amounts of factual knowledge acquired during pre-training. Prior research has localized and identified mechanisms behind knowledge recall; however, it has only focused on English monolingual models. The question of how these mechanisms generalize to non-English languages and multilingual LLMs remains unexplored. In this paper, we address this gap by conducting a comprehensive analysis of three multilingual LLMs. First, we show that previously identified recall mechanisms in English largely apply to multilingual contexts, with nuances based on language and architecture. Next, through patching intermediate representations, we localize the role of language during recall, finding that subject enrichment is language-independent, while object extraction is language-dependent. Additionally, we discover that the last token representation acts as a Function Vector (FV), encoding both the language of the query and the content to be extracted from the subject. Furthermore, in decoder-only LLMs, FVs compose these two pieces of information in two separate stages. These insights reveal unique mechanisms in multilingual LLMs for recalling information, highlighting the need for new methodologies -- such as knowledge evaluation, fact editing, and knowledge acquisition -- that are specifically tailored for multilingual LLMs."
      },
      {
        "paper_id": "59600431",
        "markdown_evidence": "From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge (2019). Automated detection of cancer metastases in lymph nodes has the potential to improve the assessment of prognosis for patients. To enable fair comparison between the algorithms for this purpose, we set up the CAMELYON17 challenge in conjunction with the IEEE International Symposium on Biomedical Imaging 2017 Conference in Melbourne. Over 300 participants registered on the challenge website, of which 23 teams submitted a total of 37 algorithms before the initial deadline. Participants were provided with 899 whole-slide images (WSIs) for developing their algorithms. The developed algorithms were evaluated based on the test set encompassing 100 patients and 500 WSIs. The evaluation metric used was a quadratic weighted Cohen’s kappa. We discuss the algorithmic details of the 10 best pre-conference and two post-conference submissions. All these participants used convolutional neural networks in combination with pre- and postprocessing steps. Algorithms differed mostly in neural network architecture, training strategy, and pre- and postprocessing methodology. Overall, the kappa metric ranged from 0.89 to −0.13 across all submissions. The best results were obtained with pre-trained architectures such as ResNet. Confusion matrix analysis revealed that all participants struggled with reliably identifying isolated tumor cells, the smallest type of metastasis, with detection rates below 40%. Qualitative inspection of the results of the top participants showed categories of false positives, such as nerves or contamination, which could be targeted for further optimization. Last, we show that simple combinations of the top algorithms result in higher kappa metric values than any algorithm individually, with 0.93 for the best combination."
      },
      {
        "paper_id": "268666984",
        "markdown_evidence": "Comprehensive Reassessment of Large-Scale Evaluation Outcomes in LLMs: A Multifaceted Statistical Approach (2024). Amidst the rapid evolution of LLMs, the significance of evaluation in comprehending and propelling these models forward is increasingly paramount. Evaluations have revealed that factors such as scaling, training types, architectures and other factors profoundly impact the performance of LLMs. However, the extent and nature of these impacts continue to be subjects of debate because most assessments have been restricted to a limited number of models and data points. Clarifying the effects of these factors on performance scores can be more effectively achieved through a statistical lens. Our study embarks on a thorough re-examination of these LLMs, targeting the inadequacies in current evaluation methods. With the advent of a uniform evaluation framework, our research leverages an expansive dataset of evaluation results, introducing a comprehensive statistical methodology. This includes the application of ANOVA, Tukey HSD tests, GAMM, and clustering technique, offering a robust and transparent approach to deciphering LLM performance data. Contrary to prevailing findings, our results challenge assumptions about emergent abilities and the influence of given training types and architectures in LLMs. These findings furnish new perspectives on the characteristics, intrinsic nature, and developmental trajectories of LLMs. By providing straightforward and reliable methods to scrutinize and reassess LLM performance data, this study contributes a nuanced perspective on LLM efficiency and potentials."
      },
      {
        "paper_id": "259120020",
        "markdown_evidence": "Automatic UAV-based airport pavement inspection using mixed real and virtual scenarios (2023). Runway and taxiway pavements are exposed to high stress during their projected lifetime, which inevitably leads to a decrease in their condition over time. To make sure airport pavement condition ensure uninterrupted and resilient operations, it is of utmost importance to monitor their condition and conduct regular inspections. UAV-based inspection is recently gaining importance due to its wide range monitoring capabilities and reduced cost.In this work, we propose a vision-based approach to automatically identify pavement distress using images captured by UAVs. The proposed method is based on Deep Learning (DL) to segment defects in the image. The DL architecture leverages the low computational capacities of embedded systems in UAVs by using an optimised implementation of EfficientNet feature extraction and Feature Pyramid Network segmentation. To deal with the lack of annotated data for training we have developed a synthetic dataset generation methodology to extend available distress datasets. We demonstrate that the use of a mixed dataset composed of synthetic and real training images yields better results when testing the training models in real application scenarios."
      },
      {
        "paper_id": "271957128",
        "markdown_evidence": "Foundation Models for Music: A Survey (2024). In recent years, foundation models (FMs) such as large language models (LLMs) and latent diffusion models (LDMs) have profoundly impacted diverse sectors, including music. This comprehensive review examines state-of-the-art (SOTA) pre-trained models and foundation models in music, spanning from representation learning, generative learning and multimodal learning. We first contextualise the significance of music in various industries and trace the evolution of AI in music. By delineating the modalities targeted by foundation models, we discover many of the music representations are underexplored in FM development. Then, emphasis is placed on the lack of versatility of previous methods on diverse music applications, along with the potential of FMs in music understanding, generation and medical application. By comprehensively exploring the details of the model pre-training paradigm, architectural choices, tokenisation, finetuning methodologies and controllability, we emphasise the important topics that should have been well explored, like instruction tuning and in-context learning, scaling law and emergent ability, as well as long-sequence modelling etc. A dedicated section presents insights into music agents, accompanied by a thorough analysis of datasets and evaluations essential for pre-training and downstream tasks. Finally, by underscoring the vital importance of ethical considerations, we advocate that following research on FM for music should focus more on such issues as interpretability, transparency, human responsibility, and copyright issues. The paper offers insights into future challenges and trends on FMs for music, aiming to shape the trajectory of human-AI collaboration in the music realm."
      },
      {
        "paper_id": "270440431",
        "markdown_evidence": "GluPredKit: Development and User Evaluation of a Standardization Software for Blood Glucose Prediction (2024). Blood glucose prediction is an important component of biomedical technology for managing diabetes with automated insulin delivery systems. Machine learning and deep learning algorithms hold the potential to advance this technology. However, the lack of standardized methodologies impedes direct comparisons of emerging algorithms. This study addresses this challenge by developing GluPredKit, a software platform designed to standardize the training, testing, and comparison of blood glucose prediction algorithms. GluPredKit features a modular, open-source architecture, complemented by a command-line interface, comprehensive documentation, and a video tutorial to enhance usability. To ensure the platform's effectiveness and user-friendliness, we conducted preliminary testing and a user study. In this study, four participants interacted with GluPredKit and provided feedback through the System Usability Scale (SUS) and open-ended questions. The findings indicate that GluPredKit effectively addresses the standardization challenge and offers high usability, facilitating direct comparisons between different algorithms. Additionally, it serves an educational purpose by making advanced methodologies more accessible. Future directions include continuously enhancing the software based on user feedback. We also invite community contributions to further expand GluPredKit with state-of-the-art components and foster a collaborative effort in standardizing blood glucose prediction research, leading to more comparable studies."
      },
      {
        "paper_id": "222133313",
        "markdown_evidence": "Learning the Step-size Policy for the Limited-Memory Broyden-Fletcher-Goldfarb-Shanno Algorithm (2020). We consider the problem to learn a step-size policy for the Limited-Memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) algorithm. This is a limited computational memory quasi-Newton method widely used for deterministic unconstrained optimization. However, L-BFGS is currently avoided in large-scale problems for requiring step sizes to be provided at each iteration. Current methodologies for the step size selection for L-BFGS use heuristic tuning of design parameters and massive re-evaluations of the objective function and gradient to find appropriate step-lengths. We propose a neural network architecture with local information of the current iterate as the input. The step-length policy is learned from data of similar optimization problems, avoids additional evaluations of the objective function, and guarantees that the output step remains inside a pre-defined interval. The corresponding training procedure is formulated as a stochastic optimization problem using the backpropagation through time algorithm. The performance of the proposed method is evaluated on the training of image classifiers for the MNIST database for handwritten digits and for CIFAR-10. The results show that the proposed algorithm outperforms heuristically tuned optimizers such as ADAM, RMSprop, L-BFGS with a backtracking line search, and L-BFGS with a constant step size. The numerical results also show that a learned policy can be used as a warm-start to train new policies for different problems after a few additional training steps, highlighting its potential use in multiple large-scale optimization problems."
      },
      {
        "paper_id": "3690972",
        "markdown_evidence": "Covariate-modulated local false discovery rate for genome-wide association studies (2014)."
      },
      {
        "paper_id": "146802202",
        "markdown_evidence": "COMPUTER EXPERIMENTATION AND SCENARIO METHODOLOGIES TO SUPPORT INTEGRATION AND OPERATIONS PHASES OF MISSION ENGINEERING AND ANALYSIS (2018)."
      },
      {
        "paper_id": "53166686",
        "markdown_evidence": "Adaptive sensor drift counteraction by a modular neural network (2010)."
      }
    ]
  }
}
```

</details>

### 4.4 Per-question scores: ScholarQA-CS2 test

<details><summary>100 questions × 2 arms (M = <code>multi_kg</code>, S = <code>single_kg</code>)</summary>

| Id | Question | global M | global S | ingr. recall M | ingr. recall S | ans. prec. M | ans. prec. S | cit. prec. M | cit. prec. S | cit. recall M | cit. recall S | tokens M | tokens S | turns S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | Teach me about all latest progress on diagnosis, such as counterfactu… | 0.692 | 0.827 | 0.269 | 0.308 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19,593 | 108,726 | 11 |
| 1 | what are the challenges of digitalisation of sme globally, tabulate t… | 0.792 | 0.875 | 0.167 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 9,691 | 103,665 | 11 |
| 2 | Are there any articles focusing on the use of attention mechanisms in… | 0.829 | 0.854 | 0.458 | 0.417 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 1.000 | 28,865 | 93,013 | 9 |
| 3 | Predictive models in Computer-based health information services Usage | 0.870 | 0.880 | 0.813 | 0.646 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 26,314 | 41,201 | 5 |
| 4 | What vulnerabilities in software are most frequently explained in det… | 0.650 | 0.781 | 0.100 | 0.125 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 14,498 | 82,764 | 9 |
| 5 | currently the best llm? | 0.633 | 0.250 | 0.533 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 27,293 | 12,509 | 2 |
| 6 | The difference between cross-language summarization and multilingual… | 0.925 | 0.850 | 0.700 | 0.400 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 26,023 | 103,565 | 10 |
| 7 | Which 3D Gaussian Splatting methods exist that output mesh representa… | 0.900 | 0.900 | 0.600 | 0.600 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 22,742 | 79,023 | 9 |
| 8 | My goal is to have a large generative machine learning model be good… | 0.846 | 0.712 | 0.385 | 0.346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 24,556 | 37,388 | 5 |
| 9 | What are Flow Matching Models? | 0.917 | 0.908 | 0.667 | 0.633 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 10,615 | 82,068 | 10 |
| 10 | give me the best pretrained model for temporal action detection and v… | 0.863 | 0.869 | 0.452 | 0.476 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 23,191 | 278,334 | 21 |
| 11 | Recent advancements in software defined radio | 0.858 | 0.817 | 0.433 | 0.267 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 23,492 | 91,667 | 10 |
| 12 | Can you find me papers that discuss expert iteration for aligning lan… | 0.250 | 0.807 | 0.000 | 0.227 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 12,786 | 55,988 | 7 |
| 13 | How do people in the field of NLP assess the organization of generate… | 0.500 | 0.867 | 0.000 | 0.469 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 8,733 | 112,862 | 12 |
| 14 | what is mutual information and condition mutual information | 0.837 | 0.837 | 0.346 | 0.346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 15,433 | 105,901 | 12 |
| 15 | research on enhancing LLM reasoning ability via critique model | 0.900 | 0.908 | 0.600 | 0.633 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 26,777 | 112,484 | 12 |
| 16 | what are the current "Adaptive Risk-Based Propagation Models" in inte… | 0.650 | 0.512 | 0.600 | 0.350 | 0.000 | 0.000 | 1.000 | 0.900 | 1.000 | 0.800 | 22,414 | 112,989 | 12 |
| 17 | Please find papers on models and computer simulation of MRAM devices… | 0.734 | 0.885 | 0.438 | 0.542 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 24,114 | 40,966 | 5 |
| 18 | Identify relevant game theory models for blockchain adoption. | 0.831 | 0.831 | 0.324 | 0.324 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 10,384 | 94,687 | 9 |
| 19 | 3d gaussian splatting diffusion | 0.891 | 0.828 | 0.688 | 0.312 | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 22,694 | 122,008 | 11 |
| 20 | What is the state of the art in cross subject EEG emotion recognition? | 0.863 | 0.833 | 0.524 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | 0.929 | 1.000 | 32,704 | 115,491 | 11 |
| 21 | Downlink scheduling of satellite image data | 0.898 | 0.781 | 0.594 | 0.375 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 41,825 | 67,592 | 8 |
| 22 | find papers on topic about ambiguity and llm agent | 0.824 | 0.838 | 0.294 | 0.353 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 22,463 | 61,400 | 8 |
| 23 | Search for research about parameter-efficient fine-tuning method in c… | 0.839 | 0.818 | 0.357 | 0.357 | 1.000 | 1.000 | 1.000 | 0.917 | 1.000 | 1.000 | 16,946 | 29,271 | 4 |
| 24 | Summarize approaches to Cost Optimized Workflow Scheduling for AI wor… | 0.931 | 0.909 | 0.724 | 0.638 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 32,059 | 85,235 | 11 |
| 25 | What is the trend for image resolution number for vision transformer… | 0.938 | 0.525 | 0.750 | 0.100 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 17,054 | 75,415 | 8 |
| 26 | What are open challenges in fuzzing? | 0.894 | 0.887 | 0.575 | 0.550 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 35,114 | 87,909 | 10 |
| 27 | find papers on ray tracing nurbs | 0.875 | 0.837 | 0.500 | 0.346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 11,190 | 63,042 | 8 |
| 28 | what are faceted plots | 0.750 | 0.250 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 7,655 | 29,206 | 5 |
| 29 | I need a detailed introduction about the principle of Topological Aut… | 0.803 | 0.250 | 0.211 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 18,666 | 44,472 | 6 |
| 30 | what training sets have been shown to be useful for mmlu, math, or ar… | 0.902 | 0.760 | 0.792 | 0.042 | 1.000 | 1.000 | 0.909 | 1.000 | 0.909 | 1.000 | 27,341 | 66,970 | 8 |
| 31 | literature review on synthetic tabular data generation | 0.843 | 0.831 | 0.523 | 0.523 | 1.000 | 1.000 | 0.950 | 0.900 | 0.900 | 0.900 | 38,981 | 29,137 | 4 |
| 32 | what is sota about deep neural network with hebb rule in image recogn… | 0.758 | 0.867 | 0.033 | 0.467 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 13,896 | 121,331 | 12 |
| 33 | Are there articles on the fusion of coarse and fine granularity relat… | 0.614 | 0.875 | 0.455 | 0.500 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 20,669 | 46,994 | 7 |
| 34 | What are the state-of-the-art work for 3D Mesh Generation from Multi-… | 0.708 | 0.833 | 0.333 | 0.333 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 21,458 | 175,464 | 18 |
| 35 | What 2d barcode is resilient to compression? | 0.250 | 0.735 | 0.000 | 0.273 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 0.667 | 6,151 | 74,416 | 10 |
| 36 | If you are a researcher currently thinking about an approach to wheth… | 0.525 | 0.792 | 0.100 | 0.167 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 13,837 | 58,125 | 8 |
| 37 | Can LLMs learn new information when trained on supervised fine-tuning… | 0.858 | 0.808 | 0.433 | 0.233 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 10,720 | 161,201 | 13 |
| 38 | how do GNNs perform on graphs with billions of nodes? | 0.774 | 0.839 | 0.429 | 0.357 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 28,716 | 133,896 | 12 |
| 39 | Research on realizing highly compressible vae by creating vae that fu… | 0.739 | 0.807 | 0.455 | 0.227 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 15,380 | 38,849 | 5 |
| 40 | what are the latest methods to deal with temporal reasoning in llms? | 0.826 | 0.826 | 0.306 | 0.639 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | 0.833 | 14,002 | 38,755 | 5 |
| 41 | Are there any related research that evaluates the utility/effectivene… | 0.867 | 0.798 | 0.467 | 0.567 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.750 | 16,288 | 65,655 | 8 |
| 42 | is there a vad system designed with weighted finite state transducers… | 0.819 | 0.250 | 0.278 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 10,826 | 126,788 | 13 |
| 43 | planning with Large Language Models | 0.917 | 0.833 | 0.667 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 29,927 | 57,701 | 7 |
| 44 | give a literature review on digital twin and challenges of changing e… | 0.823 | 0.833 | 0.292 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 20,629 | 59,311 | 8 |
| 45 | Evaluating race biases in Large Language Models. | 0.799 | 0.868 | 0.529 | 0.471 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 27,558 | 138,932 | 13 |
| 46 | how is AI being used in academic advising | 0.950 | 0.942 | 0.800 | 0.767 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 39,364 | 122,237 | 13 |
| 47 | are there any diversity based coreset selection algorithm that minimi… | 0.773 | 0.818 | 0.091 | 0.273 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 7,294 | 85,466 | 9 |
| 48 | how to optimize a genetic algoirthm | 0.698 | 0.787 | 0.235 | 0.147 | 0.667 | 1.000 | 1.000 | 1.000 | 0.889 | 1.000 | 34,935 | 84,640 | 11 |
| 49 | Embedding for checking similarity of company names | 0.668 | 0.815 | 0.174 | 0.261 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 13,325 | 70,916 | 9 |
| 50 | I want to learn about the historical development of LLM and provide m… | 0.697 | 0.776 | 0.289 | 0.105 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 21,596 | 236,824 | 24 |
| 51 | generative ai competences framework | 0.765 | 0.831 | 0.559 | 0.324 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 35,945 | 35,220 | 5 |
| 52 | What benchmarks are there for language models reasoning and what is t… | 0.865 | 0.837 | 0.462 | 0.346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19,231 | 47,963 | 6 |
| 53 | learning to rank, debiasing , correct the bias in cliclk | 0.887 | 0.839 | 0.548 | 0.357 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 55,967 | 96,778 | 11 |
| 54 | what is grokking in the neural network field? | 0.893 | 0.845 | 0.571 | 0.381 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19,281 | 59,679 | 7 |
| 55 | Summarise for me how kubernetes works and its difference to containers | 0.917 | 0.914 | 0.667 | 0.800 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 23,392 | 105,163 | 11 |
| 56 | Neural network signal denoising | 0.792 | 0.818 | 0.500 | 0.273 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 69,665 | 61,233 | 8 |
| 57 | Did anyone worked on aligning legal judgement predictions to human ex… | 0.865 | 0.837 | 0.462 | 0.346 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 8,445 | 48,741 | 7 |
| 58 | Can you suggest researches that optimizes each agent's role in multi… | 0.950 | 0.887 | 0.800 | 0.550 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 17,587 | 57,808 | 7 |
| 59 | how the AI hallucination is linked to the AI bias | 0.702 | 0.804 | 0.143 | 0.214 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 35,285 | 75,714 | 8 |
| 60 | When performing the HHL algorithm how does the solution use previous… | 0.788 | 0.769 | 0.154 | 0.077 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 14,548 | 46,216 | 6 |
| 61 | how to improve chunk retrieval with contrastive learning? | 0.801 | 0.801 | 0.205 | 0.205 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19,947 | 76,773 | 9 |
| 62 | Multimedia document adaptation approach | 0.808 | 0.667 | 0.233 | 0.167 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 16,798 | 133,296 | 13 |
| 63 | Find papers on how weight evolve through training in a transformer | 0.808 | 0.784 | 0.231 | 0.135 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 14,489 | 121,358 | 12 |
| 64 | Can you tell me about research done on Reinforcement learning and mul… | 0.917 | 0.883 | 0.667 | 0.533 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 24,085 | 108,543 | 12 |
| 65 | reversible data hiding vector quantization | 0.895 | 0.862 | 0.579 | 0.447 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 31,980 | 19,939 | 3 |
| 66 | optimal search algorithm applied to people moving around a facility | 0.750 | 0.830 | 0.000 | 0.321 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18,338 | 115,758 | 12 |
| 67 | LLM to synthesize material recipe for quantum dot led | 0.705 | 0.839 | 0.321 | 0.357 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 22,992 | 115,351 | 14 |
| 68 | Please do some research on articles related to bones and 3D Gaussians. | 0.526 | 0.803 | 0.105 | 0.211 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 15,972 | 109,824 | 10 |
| 69 | An academic paper that defines the purpose of "dialogue" in dialogue… | 0.706 | 0.654 | 0.324 | 0.118 | 0.500 | 1.000 | 1.000 | 0.833 | 1.000 | 0.667 | 18,677 | 62,598 | 7 |
| 70 | Arc fault feature extraction method | 0.850 | 0.808 | 0.400 | 0.233 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 15,396 | 77,924 | 8 |
| 71 | I need a literature review that examines the intersection of blockcha… | 0.831 | 0.855 | 0.656 | 0.562 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 39,506 | 132,878 | 13 |
| 72 | What is the difference between normalizing flows and vae? | 0.824 | 0.904 | 0.294 | 0.618 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 20,069 | 114,064 | 13 |
| 73 | write a literature review on the topic of Spatial abilities in AI reg… | 0.868 | 0.831 | 0.471 | 0.324 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 25,238 | 90,370 | 10 |
| 74 | most important and recent papers about machine learning applied in fr… | 0.808 | 0.714 | 0.731 | 0.231 | 0.500 | 1.000 | 1.000 | 0.875 | 1.000 | 0.750 | 34,271 | 40,216 | 5 |
| 75 | What are the latest deep learning techniques and models being used in… | 0.875 | 0.838 | 0.600 | 0.350 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 1.000 | 24,154 | 99,014 | 10 |
| 76 | Activation Function in deep learning | 0.931 | 0.900 | 0.725 | 0.600 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 32,256 | 129,344 | 17 |
| 77 | What is design fabulation? | 0.250 | 0.917 | 0.000 | 0.667 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 6,721 | 81,072 | 9 |
| 78 | What is the state-of-the-art in automation of detecting road surface… | 0.770 | 0.794 | 0.412 | 0.176 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 43,607 | 96,083 | 11 |
| 79 | has anyone propose metric like to judge whether a coding LLM has some… | 0.805 | 0.812 | 0.219 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 13,204 | 74,737 | 9 |
| 80 | can you write a short literature review on the use of artifical intel… | 0.732 | 0.845 | 0.595 | 0.381 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 54,175 | 102,472 | 11 |
| 81 | potential methodologies for small dataset problems with classification | 0.833 | 0.833 | 0.333 | 0.333 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 50,593 | 108,145 | 12 |
| 82 | what best approach to compare research project descriptions for text… | 0.882 | 0.781 | 0.594 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 0.933 | 0.875 | 27,208 | 64,089 | 9 |
| 83 | What is Graph RAG? | 0.875 | 0.846 | 0.500 | 0.633 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 11,914 | 88,989 | 9 |
| 84 | Advantages of digital watermarking | 0.838 | 0.812 | 0.350 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 16,454 | 64,710 | 8 |
| 85 | How the variant effect prediction happen in proteomics and genomics d… | 0.861 | 0.840 | 0.444 | 0.361 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 57,036 | 179,038 | 21 |
| 86 | action chunking with transformers with goal condition | 0.696 | 0.812 | 0.286 | 0.250 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 15,543 | 55,525 | 8 |
| 87 | Explainable AI on Sentimental Analysis | 0.804 | 0.792 | 0.214 | 0.167 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 21,172 | 70,926 | 9 |
| 88 | Find papers on the topic that generative artificial intelligence tren… | 0.250 | 0.550 | 0.000 | 0.200 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1.000 | 4,453 | 76,747 | 11 |
| 89 | papers about the influence of model size on Sentiment analysis tasks | 0.702 | 0.779 | 0.308 | 0.115 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 31,800 | 49,049 | 6 |
| 90 | DRL for smart traffic management | 0.846 | 0.809 | 0.382 | 0.235 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 20,856 | 130,290 | 13 |
| 91 | Tell me about the DepthCrafter model | 0.250 | 0.881 | 0.000 | 0.523 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 | 17,199 | 18,353 | 4 |
| 92 | Find some existing work on LLM and inductive qualitative analysis. | 0.775 | 0.708 | 0.600 | 0.167 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 38,927 | 38,695 | 5 |
| 93 | what are the recent works on task vectors? | 0.892 | 0.858 | 0.567 | 0.433 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 32,839 | 105,639 | 11 |
| 94 | Can you find me works on evaluating reward models. Specifically, ones… | 0.903 | 0.847 | 0.611 | 0.389 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 33,520 | 26,208 | 4 |
| 95 | Indian biases in LLMs from pretraining data | 0.887 | 0.912 | 0.550 | 0.650 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18,151 | 105,440 | 11 |
| 96 | how are most neutral atom 2 qubit gates performed? | 0.866 | 0.830 | 0.464 | 0.571 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 13,790 | 48,898 | 6 |
| 97 | sampling methods for reasoning language models | 0.787 | 0.833 | 0.433 | 0.333 | 1.000 | 1.000 | 0.857 | 1.000 | 0.857 | 1.000 | 25,545 | 109,214 | 12 |
| 98 | How does 1 bit llm work | 0.776 | 0.388 | 0.605 | 0.553 | 0.500 | 1.000 | 1.000 | 0.000 | 1.000 | 0.000 | 25,044 | 29,217 | 4 |
| 99 | how to deal with inspection games with one inspector and several insp… | 0.891 | 0.805 | 0.562 | 0.219 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 20,058 | 61,348 | 6 |

</details>

### 4.5 Per-query scores: PaperFindingBench test

<details><summary>267 queries × 2 arms (N = non-KG, K = KG; covered = a gold paper is in the graph)</summary>

| Id | Query | Covered | adj. F1 N | adj. F1 K | recall@30 N | recall@30 K | returned N | returned K | tokens N | tokens K |
|---|---|---|---|---|---|---|---|---|---|---|
| metadata_1 | 2012 papers by David Harel | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 394 | 2,973 |
| metadata_2 | papers by David Harel from 2020 to 2022 | yes | 0.2642 | 0.0000 | 0.3043 | 0.0000 | 30 | 30 | 531 | 8,844 |
| metadata_3 | Journal articles by David Harel from 2020 to 2022 | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 545 | 8,294 |
| metadata_5 | A paper by David Harel with at least 200 citations | no | 0.0500 | 0.0500 | 0.0417 | 0.0417 | 16 | 16 | 427 | 3,087 |
| metadata_6 | a journal paper by david harel after 2000 with more than 100 citations | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 18 | 18 | 433 | 3,352 |
| metadata_8 | PADL 2012 with 20 citations or more | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 417 | 3,275 |
| metadata_10 | Journal papers co-authored by David Harel and Shahar Maoz | no | 0.7097 | 0.7097 | 0.9167 | 0.9167 | 19 | 19 | 602 | 7,794 |
| metadata_11 | Journal papers by any of the authors as the authors of ASE 2010 PlayG… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 608 | 8,914 |
| metadata_12 | Journal papers or conference papers authored by at least 3 of the aut… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 17 | 18 | 488 | 3,153 |
| metadata_13 | NAACL papers by at least 2 of the authors of the "BERT" paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 6 | 8 | 413 | 3,043 |
| metadata_16 | Papers published by Claire Cardie in NAACL at 2009 or later | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 18 | 18 | 423 | 2,657 |
| metadata_17 | Highly cited papers by Matthias Felleisen | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15 | 15 | 430 | 2,831 |
| metadata_18 | Highly cited POPL papers | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14 | 15 | 375 | 3,209 |
| metadata_19 | Papers from ASE or ICSE after 2015 with at least 250 citations | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21 | 21 | 549 | 5,879 |
| metadata_20 | Papers from ASE 2017 or ICSE 2018 with at least 300 citations | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 23 | 573 | 5,825 |
| metadata_21 | ICFP papers from after 2010 with at least 100 citations or after 2015… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 594 | 5,906 |
| metadata_22 | Papers by Achiya Elyasaf after 2024 including, or GECCO papers before… | yes | 0.0000 | 0.2333 | 0.0000 | 0.2333 | 14 | 30 | 542 | 3,905 |
| metadata_23 | NeurIPS papers after 2023 that cite the "RoBERTa" paper that are cite… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 547 | 5,044 |
| metadata_24 | EMNLP papers cited by the RoBERTa paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 395 | 2,873 |
| metadata_27 | papers by Sebastian Ruder cited by the T5 paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 1 | 429 | 2,952 |
| metadata_28 | Papers cited by the spider paper that cite the "Sequence to Sequence… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21 | 23 | 497 | 5,169 |
| metadata_29 | IEEE papers, 2020 or later, citing any paper by Gera Wiess | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11 | 3 | 463 | 3,388 |
| metadata_30 | Conference papers citing any paper by Gera Weiss, excluding self-cita… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 13 | 466 | 2,953 |
| metadata_32 | ECOOP papers after 2018, not including, with any citations, citing OO… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 593 | 6,096 |
| metadata_34 | papers from ASE from 2010 or 2015 with 100 citations or more | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 464 | 3,378 |
| metadata_35 | papers by Ashish Vaswani, the author of the "Attention is All you Nee… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 2 | 8 | 443 | 3,182 |
| metadata_36 | 1988 papers by the author of the Statecharts paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 5 | 19 | 450 | 2,602 |
| metadata_37 | papers by Andrej Karpathy with at least one co-author and more than 1… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 636 | 7,451 |
| metadata_38 | CHI 2001 papers only by authors that only published one paper in that… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12 | 30 | 613 | 5,615 |
| metadata_39 | papers that cite the Sentence-T5 paper but do not cite the Attention… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 568 | 8,179 |
| metadata_40 | Journal papers by Tomas Mikolov with at least 10 citations that do no… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 522 | 8,793 |
| metadata_41 | NeurIPS papers 2022-2023 that cite the "RoBERTa" paper that are cited… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 502 | 2,772 |
| metadata_43 | NeurIPS papers 2022-2023 that cite the "RoBERTa" paper that are cited… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 782 | 7,610 |
| metadata_44 | Papers by Furu Wei that cite the RoBERTa paper | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14 | 14 | 428 | 3,172 |
| metadata_45 | papers citing the T5 paper and the spider paper with more than 100 ci… | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 11 | 548 | 5,950 |
| semantic_1 | Are there any tools or studies that have focused on building a morpho… | no | 0.1879 | 0.0983 | 0.1071 | 0.0536 | 26 | 24 | 478 | 6,372 |
| semantic_3 | Could you recommend a contemporary research paper that has advanced n… | no | 0.0770 | 0.0449 | 0.0402 | 0.0230 | 14 | 6 | 443 | 3,077 |
| semantic_4 | Where can I find interdisciplinary research that investigates how cre… | no | 0.0510 | 0.0000 | 0.0263 | 0.0000 | 15 | 20 | 454 | 3,039 |
| semantic_5 | Have any new metrics been developed to assess the factual alignment o… | no | 0.0515 | 0.0349 | 0.0268 | 0.0179 | 11 | 3 | 437 | 3,052 |
| semantic_6 | Are there any large-scale and open-source text simplification dataset… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 24 | 521 | 5,858 |
| semantic_9 | Which papers derive online occupany estimation technique to get sqrt(… | no | 0.1780 | 0.0938 | 0.1000 | 0.1000 | 25 | 30 | 480 | 5,610 |
| semantic_10 | Which papers explore the online adaptation of neural MT metrics for u… | no | 0.0507 | 0.1030 | 0.0278 | 0.0556 | 20 | 26 | 511 | 4,615 |
| semantic_11 | Can you direct me to studies that explore techniques like question an… | no | 0.0303 | 0.0000 | 0.0156 | 0.0000 | 16 | 3 | 535 | 5,420 |
| semantic_12 | Could you direct me towards a study that explores the potential to pr… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12 | 17 | 463 | 2,982 |
| semantic_13 | Is there a Chinese hate speech paper that constructs an insulting lex… | no | 0.0322 | 0.0322 | 0.0167 | 0.0167 | 9 | 9 | 438 | 2,866 |
| semantic_14 | Is there a dialogue dataset where a speaker's utterance is grounded i… | no | 0.0795 | 0.0797 | 0.0417 | 0.0417 | 25 | 9 | 554 | 5,139 |
| semantic_15 | Is there a paper that takes a mixed machine learning and solver based… | no | 0.0742 | 0.1117 | 0.0417 | 0.0625 | 29 | 30 | 543 | 6,034 |
| semantic_16 | Is there any paper that studies a teacher AI inferring mental states… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 597 | 5,112 |
| semantic_17 | What is a paper studying data being collected in bundles in reinforce… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 13 | 16 | 404 | 2,925 |
| semantic_18 | Which papers aggregate statements to represent political actors and l… | no | 0.0511 | 0.0512 | 0.0263 | 0.0263 | 12 | 20 | 495 | 5,540 |
| semantic_19 | Which papers apply the chain-of-thought technique in the text summari… | yes | 0.0613 | 0.0613 | 0.0370 | 0.0370 | 7 | 7 | 417 | 3,100 |
| semantic_20 | Which papers publish a real-world Chinese-English text image translat… | no | 0.0157 | 0.0157 | 0.0079 | 0.0079 | 6 | 6 | 409 | 2,920 |
| semantic_21 | Which papers comprehensively review the progress of deep learning in… | no | 0.2741 | 0.2251 | 0.1667 | 0.1333 | 14 | 12 | 438 | 3,144 |
| semantic_23 | Which papers propose a learning-based data augmentation method for im… | no | 0.0510 | 0.0510 | 0.0263 | 0.0263 | 14 | 14 | 420 | 3,009 |
| semantic_24 | Are there papers which propose a general data selection method based… | yes | 0.0244 | 0.0244 | 0.0123 | 0.0123 | 17 | 17 | 435 | 3,024 |
| semantic_25 | Is there any paper about style transfer for stories? | no | 0.0909 | 0.0909 | 0.0476 | 0.0476 | 13 | 13 | 416 | 2,823 |
| semantic_26 | What papers use the technique of prompt engineering to generate adver… | no | 0.1108 | 0.1136 | 0.0606 | 0.0606 | 30 | 21 | 516 | 4,909 |
| semantic_27 | Which papers explore In-context learning in a cross lingual setup and… | no | 0.1926 | 0.2262 | 0.1071 | 0.1429 | 23 | 23 | 553 | 5,731 |
| semantic_28 | Are there any studies investigating example-based approaches to predi… | yes | 0.0131 | 0.0000 | 0.0066 | 0.0000 | 30 | 30 | 528 | 5,421 |
| semantic_29 | Has there been any recent work or competitions focused on the develop… | yes | 0.1106 | 0.1536 | 0.0588 | 0.0882 | 23 | 9 | 567 | 5,261 |
| semantic_30 | What research should I explore to understand methods for matching wor… | no | 0.1707 | 0.2312 | 0.1042 | 0.1354 | 30 | 30 | 477 | 5,396 |
| semantic_31 | Which paper considers both weights and activations when pruning large… | yes | 0.1226 | 0.1233 | 0.0667 | 0.0667 | 20 | 5 | 427 | 6,013 |
| semantic_32 | Which work should I explore to understand the techniques that expand… | no | 0.0801 | 0.1132 | 0.0426 | 0.0638 | 28 | 30 | 529 | 5,935 |
| semantic_34 | I'm using Local SGD with a decaying learning rate for distributed tra… | no | 0.0299 | 0.0299 | 0.0152 | 0.0152 | 7 | 7 | 475 | 3,055 |
| semantic_35 | Is there a paper that uses an app for a popular tabletop game to gath… | yes | 0.0000 | 0.0282 | 0.0000 | 0.0143 | 15 | 2 | 550 | 5,538 |
| semantic_36 | Is there any paper that performs adversarial training on frame level… | no | 0.0601 | 0.0601 | 0.0312 | 0.0312 | 10 | 10 | 437 | 3,140 |
| semantic_37 | What are some scholarly articles that explore scaling laws for parame… | no | 0.1155 | 0.1154 | 0.0625 | 0.0625 | 23 | 22 | 498 | 4,936 |
| semantic_38 | What are the key advantages of coupling neural SDEs with neural CDEs… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15 | 19 | 585 | 5,590 |
| semantic_39 | Which backdoor papers use the CLIP to suppress benign features and en… | no | 0.0000 | 0.2115 | 0.0000 | 0.1250 | 18 | 17 | 515 | 5,951 |
| semantic_40 | Which paper contains quantitative results demonstrating taking VQ tok… | no | 0.1818 | 0.0000 | 0.1000 | 0.0000 | 4 | 0 | 455 | 2,816 |
| semantic_41 | Which papers propose a memory-efficient optimizer considering the con… | no | 0.0377 | 0.0368 | 0.0192 | 0.0192 | 30 | 13 | 451 | 5,281 |
| semantic_42 | Is there any paper that proposes a new multimodal video dataset that… | no | 0.0322 | 0.0322 | 0.0167 | 0.0167 | 28 | 30 | 478 | 5,254 |
| semantic_44 | Could you suggest research that examines how strangers exchange infor… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 19 | 16 | 443 | 1,304 |
| semantic_45 | Could you suggest research that explores generating synthetic labels… | no | 0.0449 | 0.0895 | 0.0238 | 0.0476 | 14 | 12 | 450 | 2,808 |
| semantic_46 | In the context of simultaneous machine translation, which tool or tec… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 19 | 20 | 572 | 5,648 |
| semantic_47 | Is there a method for measuring the critical errors that a dialogue s… | no | 0.0000 | 0.0156 | 0.0000 | 0.0079 | 16 | 9 | 434 | 3,198 |
| semantic_48 | What approaches have been used to address the limitations of the beam… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 18 | 16 | 467 | 2,435 |
| semantic_49 | Which paper was the first to propose combining human spoken language… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10 | 10 | 458 | 2,866 |
| semantic_50 | Have any research papers investigated human capacity to distinguish A… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 8 | 10 | 428 | 2,886 |
| semantic_51 | What research has been conducted on determining the ideal segment len… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 547 | 5,714 |
| semantic_52 | Could you suggest research that tries to interpret how bi-directional… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 596 | 5,380 |
| semantic_53 | Have any research papers examined whether using language models for p… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11 | 11 | 423 | 3,096 |
| semantic_54 | Where can I find guidelines on standard practices for probing machine… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 5 | 6 | 481 | 3,106 |
| semantic_55 | Which paper first proposed shared adapter module across layers? | no | 0.0788 | 0.0788 | 0.0417 | 0.0417 | 8 | 8 | 390 | 2,740 |
| semantic_56 | Can you point me to a paper that discussed transformer-based sentence… | no | 0.0867 | 0.0743 | 0.0455 | 0.0390 | 17 | 18 | 435 | 5,114 |
| semantic_58 | Could you recommend scholarly articles that investigate the practice… | no | 0.0950 | 0.0980 | 0.0556 | 0.0556 | 20 | 16 | 431 | 3,163 |
| semantic_59 | Could you suggest research that concentrates on pinpointing sentence… | no | 0.0414 | 0.0416 | 0.0217 | 0.0217 | 12 | 12 | 523 | 4,663 |
| semantic_60 | What papers discuss the effect of false negatives among hard negative… | no | 0.0764 | 0.0766 | 0.0400 | 0.0400 | 16 | 9 | 506 | 5,291 |
| semantic_61 | Could you suggest a study that investigates the incorporation of huma… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 5 | 0 | 439 | 2,850 |
| semantic_62 | Can you recommend research that uses an LLM to generate better prompt… | no | 0.0157 | 0.0310 | 0.0079 | 0.0159 | 23 | 23 | 507 | 5,580 |
| semantic_63 | In the field of reinforcement learning models for multi-hop reasoning… | no | 0.2084 | 0.2458 | 0.1429 | 0.1429 | 5 | 12 | 567 | 5,190 |
| semantic_64 | What are the recent developments in evaluating the flow or 'streaming… | no | 0.0385 | 0.0000 | 0.0200 | 0.0000 | 24 | 13 | 589 | 5,927 |
| semantic_65 | Which paper first apply mixture of experts idea to large language mod… | no | 0.0000 | 0.0000 | 0.1667 | 0.1667 | 9 | 9 | 442 | 2,577 |
| semantic_66 | Could you recommend research that analyses prompt tuning as a method… | no | 0.0512 | 0.0000 | 0.0273 | 0.0000 | 25 | 20 | 538 | 5,283 |
| semantic_67 | What research should I consult regarding the application of continuou… | no | 0.0105 | 0.0472 | 0.0053 | 0.0266 | 24 | 24 | 543 | 4,898 |
| semantic_68 | In the context of Named Entity Recognition tasks across multiple lang… | no | 0.1704 | 0.1704 | 0.1000 | 0.1000 | 15 | 15 | 459 | 2,948 |
| semantic_69 | Could you recommend studies that concentrate on analyzing and constru… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15 | 15 | 549 | 5,538 |
| semantic_71 | Name a paper which proposes a probabilsitic formulation of retrosynth… | no | 0.0000 | 0.0000 | 0.0000 | 0.0208 | 2 | 3 | 401 | 2,931 |
| semantic_72 | What research is available on hybrid approaches that combine extracti… | no | 0.2371 | 0.1967 | 0.1389 | 0.1111 | 28 | 14 | 517 | 5,807 |
| semantic_73 | Is there a paper exploring the curse of multilinguality for similar l… | no | 0.0274 | 0.0274 | 0.0139 | 0.0139 | 4 | 5 | 427 | 3,361 |
| semantic_74 | Which paper first proposed to only update some original weights of se… | no | 0.0114 | 0.0000 | 0.0057 | 0.0000 | 7 | 6 | 465 | 3,034 |
| semantic_75 | Have any research papers investigated the creation of datasets throug… | no | 0.0306 | 0.0301 | 0.0156 | 0.0156 | 22 | 26 | 539 | 5,973 |
| semantic_76 | Which studies should I look into that have explored the task of factu… | no | 0.0734 | 0.0366 | 0.0385 | 0.0192 | 30 | 7 | 500 | 5,522 |
| semantic_78 | Are there any papers that use a world model for planning to ensure th… | no | 0.0215 | 0.0000 | 0.0109 | 0.0000 | 10 | 8 | 414 | 2,729 |
| semantic_79 | Could you recommend a study that investigates the implementation of s… | no | 0.1360 | 0.0400 | 0.0753 | 0.0205 | 30 | 8 | 537 | 5,322 |
| semantic_80 | Could you suggest a study that explores data annotation paradigms tha… | no | 0.0465 | 0.0475 | 0.0248 | 0.0248 | 23 | 20 | 544 | 5,513 |
| semantic_81 | Can you suggest some literature that evaluates the ability of context… | no | 0.1137 | 0.1263 | 0.0625 | 0.0703 | 21 | 24 | 533 | 5,596 |
| semantic_82 | What research has been conducted on the impact of intervening at inte… | no | 0.0115 | 0.0227 | 0.0058 | 0.0116 | 26 | 27 | 534 | 4,798 |
| semantic_83 | Could you recommend research that investigates applying conventional… | no | 0.0438 | 0.0000 | 0.0227 | 0.0000 | 17 | 1 | 485 | 2,694 |
| semantic_84 | Could you recommend a study that investigates how integrating model q… | no | 0.0480 | 0.0575 | 0.0248 | 0.0297 | 16 | 9 | 434 | 2,580 |
| semantic_85 | Could you suggest research that examines the challenges faced by neur… | no | 0.0465 | 0.0196 | 0.0250 | 0.0100 | 19 | 27 | 502 | 4,575 |
| semantic_86 | What research exists comparing adapter-based tuning and full fine-tun… | no | 0.0269 | 0.0269 | 0.0141 | 0.0141 | 29 | 30 | 516 | 5,538 |
| semantic_88 | Could you recommend research that explores how the loss of spatial in… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 25 | 30 | 553 | 7,801 |
| semantic_89 | Could you recommend research papers that investigate employing Transf… | no | 0.0656 | 0.0756 | 0.0349 | 0.0407 | 16 | 17 | 440 | 2,770 |
| semantic_90 | Could you suggest some work that develops multimodal models with cont… | no | 0.0509 | 0.0000 | 0.0262 | 0.0465 | 10 | 16 | 390 | 1,737 |
| semantic_92 | In researching metrics for human-interaction with computer-assisted t… | no | 0.0274 | 0.0536 | 0.0139 | 0.0278 | 14 | 24 | 607 | 5,490 |
| semantic_93 | Where might I find research on the evaluation of consistency in gener… | no | 0.0071 | 0.1438 | 0.0035 | 0.0780 | 16 | 30 | 522 | 8,462 |
| semantic_94 | Could you recommend studies which explore how to optimally select dem… | no | 0.1180 | 0.1197 | 0.0647 | 0.0647 | 22 | 22 | 533 | 5,520 |
| semantic_95 | Could you suggest research that includes an online community dataset… | no | 0.0597 | 0.1068 | 0.0312 | 0.0586 | 14 | 22 | 413 | 3,010 |
| semantic_96 | Hi everyone! I was wondering if anyone knows about work on how LLM fi… | no | 0.0336 | 0.0202 | 0.0171 | 0.0103 | 16 | 9 | 563 | 5,469 |
| semantic_97 | What are the latest works on finetuning an auto-regressive LM for den… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 26 | 550 | 6,100 |
| semantic_99 | In survey-based research, generating questions with different granula… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 29 | 531 | 5,593 |
| semantic_102 | In the domain of HCI or social science, there are many cases that res… | no | 0.1407 | 0.0882 | 0.0781 | 0.0469 | 21 | 13 | 543 | 5,390 |
| semantic_103 | Many papers study optimal scaling laws for training compute. Has anyo… | no | 0.1298 | 0.0680 | 0.0714 | 0.0357 | 12 | 11 | 602 | 5,392 |
| semantic_105 | What are papers that train multilmodal language models that can input… | no | 0.0452 | 0.0452 | 0.0238 | 0.0238 | 23 | 21 | 522 | 5,105 |
| semantic_106 | Data selection has emerged as an important problem for training good… | no | 0.0264 | 0.0253 | 0.0135 | 0.0135 | 20 | 18 | 595 | 5,469 |
| semantic_107 | would appreciate it if anyone can share papers on synthetic data gene… | no | 0.0258 | 0.0260 | 0.0133 | 0.0133 | 28 | 25 | 514 | 5,603 |
| semantic_109 | How to detect or extract pretraining data from language models? Are t… | no | 0.0406 | 0.0995 | 0.0211 | 0.0526 | 30 | 30 | 519 | 8,105 |
| semantic_111 | In real research reading, scholar will search for relavent work or fo… | no | 0.0103 | 0.0923 | 0.0052 | 0.0492 | 30 | 30 | 591 | 6,915 |
| semantic_113 | Any papers/articles recommendations on RAG and GenAI viz-a-viz fine t… | no | 0.0106 | 0.0105 | 0.0054 | 0.0054 | 12 | 14 | 519 | 5,239 |
| semantic_114 | Social bias in large language models is an endemic problem, as models… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 7 | 7 | 515 | 2,718 |
| semantic_115 | One desirable property for LMs is that they should be well-calibrated… | no | 0.1089 | 0.1091 | 0.0581 | 0.0581 | 20 | 22 | 569 | 4,889 |
| semantic_116 | Have anyone tried training with 4-bit quantization? Did you observe s… | no | 0.0192 | 0.0099 | 0.0100 | 0.0050 | 18 | 18 | 512 | 6,376 |
| semantic_117 | How can user modeling techniques be improved to capture and leverage… | no | 0.0863 | 0.0817 | 0.0457 | 0.0429 | 20 | 17 | 547 | 5,581 |
| semantic_118 | AI2 dataset from around 2020 for reading comprehension metrics as opp… | no | 0.1797 | 0.1797 | 0.1000 | 0.1000 | 19 | 19 | 636 | 5,601 |
| semantic_119 | Can you give an example of how statistical bootstrapping is used in p… | no | 0.0413 | 0.0106 | 0.0215 | 0.0054 | 17 | 17 | 392 | 3,036 |
| semantic_121 | Does anyone know of papers where a critique model (such as UltraCM) i… | no | 0.0000 | 0.2498 | 0.0000 | 0.1667 | 12 | 19 | 502 | 5,905 |
| semantic_122 | HCI works discussing starting an interaction with a chatbot through c… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10 | 21 | 518 | 5,600 |
| semantic_124 | What are the best methods for estimating wood loading in kg per squar… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 3 | 11 | 504 | 3,104 |
| semantic_126 | What is the state of the literature on data labor and AI, specificall… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 24 | 24 | 718 | 8,137 |
| semantic_127 | academic papers on sorting algorithms and their performance analysis | no | 0.1382 | 0.0571 | 0.0752 | 0.0294 | 30 | 13 | 393 | 5,428 |
| semantic_128 | academic papers on transfer learning methods for domain adaptation in… | no | 0.4859 | 0.0000 | 0.3333 | 0.0000 | 23 | 7 | 530 | 5,938 |
| semantic_129 | papers about neural network activation functions | no | 0.1464 | 0.0830 | 0.0839 | 0.0436 | 30 | 23 | 585 | 7,695 |
| semantic_130 | papers on the interrupting time of proactive agents, focusing on pred… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 13 | 14 | 685 | 8,588 |
| semantic_131 | papers studying the origin of loss spikes in pretraining, specificall… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 14 | 22 | 539 | 7,151 |
| semantic_132 | papers that have trained LLAMA on Winograd Schema | yes | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 2 | 428 | 2,860 |
| semantic_133 | recent papers describing methods to extract data-analysis pipelines f… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 18 | 21 | 520 | 5,755 |
| semantic_134 | research on generative document retrieval models that allow quick add… | no | 0.2949 | 0.2712 | 0.1818 | 0.1818 | 27 | 25 | 548 | 8,269 |
| semantic_135 | What is the best practice regarding the ratio of hard negative exampl… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 28 | 538 | 4,700 |
| semantic_136 | articles studying large language models (LLMs) used as tutors, specif… | no | 0.0503 | 0.0508 | 0.0263 | 0.0263 | 17 | 25 | 559 | 7,624 |
| semantic_139 | What are the methods to add new documents to a trained generative ret… | no | 0.1898 | 0.1429 | 0.1154 | 0.0769 | 12 | 14 | 444 | 3,103 |
| semantic_141 | publications about LLM-based paper reviewer systems | no | 0.0163 | 0.0161 | 0.0082 | 0.0082 | 13 | 6 | 393 | 2,881 |
| semantic_142 | Pooling Strategies for Sentence Representation | no | 0.0219 | 0.0147 | 0.0111 | 0.0074 | 30 | 30 | 488 | 8,405 |
| semantic_143 | What are some pretraining techniques to improve language model reason… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 23 | 24 | 536 | 5,648 |
| semantic_144 | What are the most popular video question-answering benchmarks, with p… | yes | 0.1091 | 0.1376 | 0.0577 | 0.0769 | 13 | 14 | 535 | 5,171 |
| semantic_146 | reasons for using batch normalization in neural networks | no | 0.1096 | 0.0571 | 0.0588 | 0.0294 | 30 | 12 | 573 | 7,161 |
| semantic_147 | recent papers on inference time LLM scaling | no | 0.1114 | 0.1027 | 0.0667 | 0.0556 | 23 | 23 | 515 | 5,980 |
| semantic_149 | What are all the pretraining techniques available to improve reasonin… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 17 | 17 | 431 | 3,319 |
| semantic_150 | What metrics are used to measure the energy efficiency of LLMs? | no | 0.0455 | 0.0455 | 0.0233 | 0.0233 | 5 | 5 | 400 | 2,972 |
| semantic_151 | papers that inject fillers like 'ummm' and 'uhhh' into speech to make… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 0 | 509 | 5,903 |
| semantic_153 | papers and datasets similar to DocBank or PubLayNet that include read… | no | 0.2791 | 0.3039 | 0.3000 | 0.4000 | 25 | 24 | 559 | 5,509 |
| semantic_154 | papers that use large language models (LLM) with chain of thought (Co… | no | 0.1488 | 0.0795 | 0.0833 | 0.0417 | 12 | 8 | 455 | 5,915 |
| semantic_156 | generate a text summary of an nba basketball game from game stats and… | no | 0.0247 | 0.0485 | 0.0128 | 0.0256 | 29 | 22 | 566 | 5,527 |
| semantic_157 | What are the latest advancements in super-resolution techniques for m… | no | 0.1049 | 0.1668 | 0.0577 | 0.0962 | 12 | 18 | 447 | 2,831 |
| semantic_158 | papers discussing methods for mitigating bias in natural language und… | no | 0.0495 | 0.0201 | 0.0255 | 0.0102 | 29 | 23 | 434 | 5,402 |
| semantic_159 | grouped query attention in large language models | no | 0.1883 | 0.1883 | 0.1094 | 0.1094 | 27 | 20 | 511 | 7,883 |
| semantic_161 | What computational accounts are there of theory of mind development? | no | 0.1104 | 0.1126 | 0.0606 | 0.0606 | 29 | 28 | 499 | 5,838 |
| semantic_162 | papers that run ablations for different configurations in recent lang… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 1 | 667 | 5,382 |
| semantic_163 | papers published in 2024 about deduplication for training datasets in… | no | 0.1161 | 0.0417 | 0.0638 | 0.0213 | 19 | 20 | 456 | 3,064 |
| semantic_164 | papers related to embedding morality into large language models, incl… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 574 | 7,620 |
| semantic_166 | What is the state-of-the-art 3D segmentation model for lightsheet mic… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9 | 11 | 453 | 2,503 |
| semantic_167 | evaluations and metrics for safety tuning methods in large language m… | no | 0.0000 | 0.0208 | 0.0000 | 0.0105 | 30 | 5 | 568 | 5,836 |
| semantic_168 | language modeling and coding data that discusses grounded data, or da… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 8 | 476 | 3,206 |
| semantic_169 | transformer architectures for processing long sequences with efficien… | no | 0.0524 | 0.0673 | 0.0271 | 0.0349 | 26 | 12 | 449 | 5,407 |
| semantic_171 | papers focusing on Open-Domain Question Answering (ODQA) Applications | no | 0.0825 | 0.0000 | 0.0455 | 0.0000 | 19 | 9 | 450 | 3,265 |
| semantic_173 | papers that use retrieval to improve large language models (LLMs) in-… | no | 0.1100 | 0.0939 | 0.0586 | 0.0495 | 21 | 23 | 576 | 6,013 |
| semantic_175 | datasets containing unscripted dialogue between two speakers in Engli… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 23 | 25 | 545 | 5,490 |
| semantic_176 | papers about implementing efficient immutable data structures | no | 0.0441 | 0.0441 | 0.0227 | 0.0227 | 30 | 30 | 436 | 5,681 |
| semantic_177 | Can hyperspectral imagery be useful for shallow marine ecosystem clas… | no | 0.0627 | 0.0627 | 0.0328 | 0.0328 | 28 | 28 | 594 | 8,871 |
| semantic_178 | language models with open weights such as LLaMA, Mistral, and others,… | no | 0.0892 | 0.1210 | 0.0484 | 0.0645 | 14 | 13 | 532 | 5,093 |
| semantic_179 | papers about natural language interfaces using large language models… | no | 0.0227 | 0.0227 | 0.0125 | 0.0125 | 22 | 22 | 517 | 5,414 |
| semantic_180 | What are the most important or widely cited safety benchmarks for lar… | no | 0.0844 | 0.0440 | 0.0449 | 0.0225 | 18 | 6 | 460 | 5,068 |
| semantic_181 | recent key papers about claim extraction from technical papers | no | 0.0717 | 0.0000 | 0.0490 | 0.0098 | 9 | 2 | 409 | 3,102 |
| semantic_182 | How to choose a small subset of instances from a benchmark dataset so… | no | 0.0577 | 0.0576 | 0.0300 | 0.0300 | 30 | 30 | 618 | 8,306 |
| semantic_183 | papers about language modeling and data selection and evaluation from… | no | 0.0718 | 0.0000 | 0.0385 | 0.0000 | 30 | 14 | 613 | 5,956 |
| semantic_184 | What are the recommended personalization techniques in scientific pap… | no | 0.0358 | 0.0075 | 0.0191 | 0.0038 | 13 | 16 | 415 | 2,374 |
| semantic_185 | memory synthesis and knowledge organization for llm agents | no | 0.0659 | 0.0345 | 0.0357 | 0.0179 | 12 | 14 | 481 | 4,384 |
| semantic_187 | What are the predicted effects of LLMs on web content? The way that a… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 13 | 551 | 5,803 |
| semantic_188 | Comparison of dense retrieval methods like DPR with traditional spars… | no | 0.0397 | 0.0576 | 0.0204 | 0.0306 | 17 | 23 | 763 | 8,906 |
| semantic_190 | research on step-level demonstration selection for in-context learnin… | no | 0.2462 | 0.2500 | 0.1429 | 0.1429 | 18 | 15 | 482 | 5,281 |
| semantic_191 | studies empirically comparing different sampling strategies for selec… | no | 0.0334 | 0.0438 | 0.0176 | 0.0226 | 13 | 19 | 585 | 5,499 |
| semantic_194 | ways to represent knowledge for RAG pipelines | no | 0.0699 | 0.0957 | 0.0368 | 0.0515 | 15 | 25 | 566 | 8,402 |
| semantic_195 | What are some examples of where the Prolog programming language is us… | no | 0.0540 | 0.0847 | 0.0287 | 0.0460 | 30 | 25 | 467 | 5,334 |
| semantic_197 | What is the latest wisdom on whether it's helpful to prompt an LLM wi… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 27 | 24 | 576 | 5,354 |
| semantic_198 | literature review about benchmarks of AI agents | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 13 | 13 | 457 | 4,788 |
| semantic_199 | papers studying how the pretraining data affects language model's beh… | no | 0.1169 | 0.1168 | 0.0636 | 0.0636 | 29 | 30 | 499 | 8,868 |
| semantic_200 | How can LLM agents be evaluated and benchmarked for financial tasks?… | no | 0.0351 | 0.0515 | 0.0179 | 0.0268 | 9 | 9 | 519 | 4,770 |
| semantic_201 | Provide papers explaining why the in-context learning performance of… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 23 | 23 | 585 | 5,664 |
| semantic_202 | Show me research on robot decision making and task planning, especial… | no | 0.0388 | 0.0389 | 0.0200 | 0.0200 | 15 | 9 | 475 | 5,418 |
| semantic_204 | Give me papers about LLM quantized pretraining. | no | 0.1168 | 0.1306 | 0.0714 | 0.0714 | 13 | 16 | 418 | 2,802 |
| semantic_206 | Find papers supporting the claim that knowledgeable LLMs have suffici… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 22 | 22 | 498 | 5,460 |
| semantic_207 | Show me code evaluation datasets with a mid-level hardness. It show b… | no | 0.0399 | 0.0000 | 0.0208 | 0.0000 | 13 | 0 | 459 | 3,235 |
| semantic_208 | Papers on solving common sense problems in machine translation. | no | 0.0660 | 0.0724 | 0.0385 | 0.0385 | 23 | 30 | 467 | 4,651 |
| semantic_209 | Show me all research papers on machine translation agents. | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 5 | 11 | 421 | 2,536 |
| semantic_210 | I would like to find some research papers about test time training to… | no | 0.2516 | 0.2254 | 0.1765 | 0.1471 | 28 | 30 | 506 | 8,288 |
| semantic_211 | Papers that apply RLHF to address the hallucination problem in image… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 20 | 485 | 5,854 |
| semantic_212 | AI for Science papers, especially protein design and DPO of antibody… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 18 | 19 | 474 | 5,320 |
| semantic_213 | Give me some papers showing that LLM agents can do schedule planning. | no | 0.0000 | 0.0665 | 0.0000 | 0.1000 | 6 | 22 | 428 | 2,380 |
| semantic_215 | Show me research on 3d scene understanding leveraging progress on 3D… | no | 0.0596 | 0.0568 | 0.0319 | 0.0319 | 14 | 18 | 684 | 8,830 |
| semantic_216 | Provide papers demonstrating that the self-correction of LLMs does no… | no | 0.0421 | 0.0463 | 0.0244 | 0.0244 | 30 | 18 | 523 | 7,181 |
| semantic_217 | Can LLMs detect LLM-generated text in a zero-shot manner? Do they per… | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12 | 13 | 573 | 5,419 |
| semantic_218 | Provide papers claiming that reinforcement learning can negatively im… | no | 0.0000 | 0.0513 | 0.0000 | 0.0294 | 30 | 15 | 558 | 8,183 |
| semantic_223 | Using synthesis data for scaling up sft data. | no | 0.0287 | 0.0000 | 0.0147 | 0.0000 | 24 | 17 | 415 | 4,877 |
| semantic_225 | Show me research on how to select frames when doing video understandi… | no | 0.0737 | 0.0731 | 0.0389 | 0.0389 | 12 | 13 | 500 | 8,130 |
| semantic_227 | Papers that explore using large language models for mining factors in… | no | 0.0136 | 0.0138 | 0.0069 | 0.0069 | 7 | 27 | 530 | 7,130 |
| semantic_228 | Show me research on image encoding distributions. | no | 0.0125 | 0.0249 | 0.0063 | 0.0127 | 18 | 18 | 392 | 2,931 |
| semantic_230 | Help me search for the work related to the synthetic data of large la… | no | 0.0000 | 0.0900 | 0.0500 | 0.0500 | 30 | 30 | 602 | 7,040 |
| semantic_231 | Give me papers that share some insights about how large language mode… | no | 0.0591 | 0.0756 | 0.0326 | 0.0435 | 20 | 27 | 540 | 5,361 |
| semantic_232 | Give me all visual-LLM models that are MoE architecture | no | 0.1361 | 0.0262 | 0.0733 | 0.0133 | 14 | 7 | 396 | 2,362 |
| semantic_234 | Provide me with all papers that discuss reinforcement learning traini… | no | 0.0634 | 0.0619 | 0.0339 | 0.0339 | 11 | 13 | 451 | 2,733 |
| semantic_235 | Find papers that use LLMs or LLM-based agents to automatically write… | no | 0.0000 | 0.0133 | 0.0000 | 0.0068 | 18 | 12 | 553 | 5,151 |
| semantic_236 | Show me some popular papers on generating textual adversarial example… | no | 0.1411 | 0.0417 | 0.0957 | 0.0213 | 19 | 3 | 422 | 2,515 |
| semantic_237 | Provide papers on methods that protect the generation quality of LLMs… | no | 0.0000 | 0.1091 | 0.0000 | 0.0580 | 6 | 9 | 444 | 3,102 |
| semantic_238 | All papers about controllability of video generation. | no | 0.0000 | 0.0000 | 0.0301 | 0.0113 | 8 | 3 | 412 | 2,965 |
| semantic_239 | Do you know some papers about using reward shaping methods to train l… | no | 0.0496 | 0.0495 | 0.0259 | 0.0259 | 15 | 23 | 456 | 4,943 |
| semantic_240 | Papers that propose methods based on large language models and evalua… | no | 0.0179 | 0.0522 | 0.0090 | 0.0270 | 12 | 12 | 432 | 3,010 |
| semantic_241 | Give me papers about how to rank search results by the use of LLM. | no | 0.0169 | 0.0412 | 0.0085 | 0.0214 | 8 | 6 | 403 | 2,237 |
| semantic_242 | Could you list research that demonstrates the advantages of Quantizat… | no | 0.0474 | 0.0836 | 0.0245 | 0.0441 | 17 | 12 | 592 | 6,015 |
| semantic_243 | What are the researches that have explored the application of Crypto-… | no | 0.0489 | 0.0297 | 0.0256 | 0.0154 | 30 | 26 | 650 | 7,695 |
| specific_1 | Find me the 'attention is all you need' paper | no | 0.1176 | 0.1333 | 1.0000 | 1.0000 | 16 | 14 | 411 | 2,545 |
| specific_2 | Find me the original transformers paper | no | 0.1250 | 0.1333 | 1.0000 | 1.0000 | 15 | 14 | 364 | 3,102 |
| specific_3 | Find me the original GPT 3 paper | yes | 0.1000 | 0.1000 | 1.0000 | 1.0000 | 19 | 19 | 433 | 2,985 |
| specific_4 | Find me the original RoBERTa paper | no | 0.0000 | 0.2000 | 0.0000 | 1.0000 | 0 | 9 | 417 | 2,996 |
| specific_5 | Find me a 2020 paper by Dan Weld about extracting visual content from… | no | 0.4000 | 0.4000 | 1.0000 | 1.0000 | 4 | 4 | 413 | 2,889 |
| specific_6 | the Agreesum pang2021agreesum paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 12 | 12 | 432 | 2,582 |
| specific_8 | the paper that introduced the LEGOBench dataset | no | 0.1053 | 0.1053 | 1.0000 | 1.0000 | 18 | 18 | 417 | 2,286 |
| specific_12 | the S2ORC paper | no | 0.1053 | 0.1333 | 1.0000 | 1.0000 | 18 | 14 | 397 | 2,717 |
| specific_13 | SciGLM paper | no | 0.0000 | 0.1429 | 0.0000 | 1.0000 | 12 | 13 | 380 | 2,588 |
| specific_14 | The paper that introduced the concept of attention in neural networks | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20 | 13 | 414 | 2,516 |
| specific_16 | the BART paper by Lewis et al. | no | 0.1429 | 0.1333 | 1.0000 | 1.0000 | 13 | 14 | 403 | 2,945 |
| specific_17 | the OlympiadBench paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9 | 8 | 414 | 2,957 |
| specific_18 | the albert paper | yes | 0.0000 | 0.1176 | 0.0000 | 1.0000 | 15 | 16 | 411 | 2,631 |
| specific_19 | the bert paper | no | 0.1250 | 0.1250 | 1.0000 | 1.0000 | 15 | 15 | 400 | 2,960 |
| specific_21 | the distilbert paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15 | 15 | 389 | 2,141 |
| specific_22 | the elmo paper | no | 0.0000 | 0.2222 | 0.0000 | 1.0000 | 16 | 8 | 410 | 2,314 |
| specific_23 | the glue paper | yes | 0.0000 | 0.1333 | 0.0000 | 1.0000 | 14 | 14 | 379 | 3,026 |
| specific_25 | the gpt-3 paper | yes | 0.1053 | 0.1053 | 1.0000 | 1.0000 | 18 | 18 | 420 | 2,379 |
| specific_26 | the gru paper | no | 0.0000 | 0.1250 | 0.0000 | 1.0000 | 14 | 15 | 408 | 2,087 |
| specific_27 | the lstm paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 410 | 4,779 |
| specific_28 | the ms marco paper | no | 0.1429 | 0.2500 | 1.0000 | 1.0000 | 13 | 7 | 396 | 2,884 |
| specific_29 | the ms-marco paper | no | 0.0645 | 0.0645 | 1.0000 | 1.0000 | 30 | 30 | 503 | 8,339 |
| specific_30 | the rnn paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 17 | 16 | 361 | 2,348 |
| specific_31 | the roberta paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 9 | 10 | 383 | 2,900 |
| specific_32 | the snli paper | no | 0.1111 | 0.1176 | 1.0000 | 1.0000 | 17 | 16 | 356 | 2,959 |
| specific_34 | the superglue paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11 | 11 | 389 | 2,810 |
| specific_35 | the t5 paper | no | 0.0000 | 0.1429 | 0.0000 | 1.0000 | 14 | 13 | 424 | 2,474 |
| specific_36 | the transformer paper | no | 0.0000 | 0.1111 | 0.0000 | 1.0000 | 19 | 17 | 351 | 2,957 |
| specific_37 | the xlnet paper | no | 0.1111 | 0.1111 | 1.0000 | 1.0000 | 17 | 17 | 370 | 2,497 |
| specific_38 | the elman rnn paper | no | 0.0000 | 0.0952 | 0.0000 | 1.0000 | 9 | 20 | 381 | 2,195 |
| specific_40 | the NEMO^2 paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 30 | 30 | 591 | 8,752 |
| specific_41 | biorxiv paper describing nicheformer | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 | 16 | 395 | 2,875 |
| specific_42 | ATLANTIC paper about structure-aware retrieval | no | 0.1176 | 0.1176 | 1.0000 | 1.0000 | 16 | 16 | 582 | 7,868 |
| specific_43 | LIANA tool for comparing multiple methods of estimating cell-cell com… | no | 0.1818 | 0.2000 | 0.5000 | 0.5000 | 9 | 8 | 434 | 3,269 |
| specific_45 | paper about the model Geneformer from Hugging Face | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 22 | 19 | 455 | 5,052 |
| specific_46 | find the CoALA paper about Cognitive Architectures for Language Agents | no | 0.2500 | 0.2500 | 1.0000 | 1.0000 | 7 | 7 | 396 | 2,837 |
| specific_47 | Cognitive Architectures for Language Agents (CoALA) | no | 0.0645 | 0.0645 | 1.0000 | 1.0000 | 30 | 30 | 618 | 7,499 |
| specific_48 | the z-loss paper | no | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 13 | 10 | 402 | 2,656 |

</details>

### 4.6 Per-query scores: LitSearch

<details><summary>597 queries × 2 arms (N = non-KG, K = KG; recall@5 equals recall@20 on every query)</summary>

| Id | Query | Specificity | Covered | recall@20 N | recall@20 K | in-corpus returned N | in-corpus returned K |
|---|---|---|---|---|---|---|---|
| 1 | Are there any research papers on methods to compress large-scale lang… | broad | no | 0.000 | 0.000 | 1 | 2 |
| 2 | Are there any resources available for translating Tunisian Arabic dia… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 3 | Are there any studies that explore post-hoc techniques for hallucinat… | broad | no | 0.500 | 0.500 | 2 | 2 |
| 4 | Are there any tools or studies that have focused on building a morpho… | specific | no | 0.000 | 0.000 | 2 | 7 |
| 5 | Are there papers that propose contextualized calibration for the prob… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 6 | Are there studies that combine convolutional and recurrent neural net… | specific | yes | 0.000 | 1.000 | 5 | 7 |
| 7 | Can you direct me to research that explores methods for transforming… | broad | no | 1.000 | 0.000 | 6 | 4 |
| 8 | Can you direct me to studies that explore techniques like question an… | broad | no | 0.000 | 1.000 | 2 | 3 |
| 9 | Can you list some publications that discuss the evaluation metrics us… | broad | yes | 0.333 | 0.333 | 7 | 7 |
| 10 | Can you point me to a paper that discussed transformer-based sentence… | broad | no | 0.000 | 1.000 | 3 | 5 |
| 11 | Can you point me to a work that uses diagnostic tools to detect depre… | specific | no | 0.000 | 0.000 | 1 | 6 |
| 12 | Can you point me to studies discussing methods for evaluating text ge… | broad | yes | 0.000 | 0.000 | 0 | 4 |
| 13 | Can you point me to studies that explore the impact of different data… | specific | no | 0.500 | 0.500 | 1 | 3 |
| 14 | Can you point me towards research on contrastive learning methods use… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 15 | Can you point to studies or tasks focused on detecting patronizing an… | broad | no | 1.000 | 1.000 | 14 | 7 |
| 16 | Can you recommend a conversational QA dataset where the human questio… | specific | no | 0.000 | 0.000 | 3 | 0 |
| 17 | Can you recommend a foundational paper that provides a scalable frame… | specific | no | 1.000 | 0.000 | 5 | 2 |
| 18 | Can you recommend a paper that uses an NLI model for sentence-level r… | specific | no | 0.000 | 0.000 | 2 | 2 |
| 19 | Can you recommend some literature that focuses on dependency-based mo… | broad | yes | 0.000 | 0.250 | 2 | 6 |
| 20 | Can you refer me to research that adapts the concept of Word Mover's… | specific | no | 0.000 | 0.000 | 2 | 3 |
| 21 | Can you suggest a corpus that contains French encyclopedia documents… | specific | yes | 0.000 | 0.000 | 3 | 2 |
| 22 | Can you suggest any literature that explores the idea of training neu… | broad | no | 0.000 | 0.000 | 2 | 6 |
| 23 | Can you suggest literature on a dataset that categorizes various emot… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 24 | Can you suggest literature on enhanced semantic parsing methods that… | broad | yes | 0.000 | 0.000 | 7 | 4 |
| 25 | Can you suggest recent studies that have integrated prompt fine-tunin… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 26 | Can you suggest some literature that evaluates the ability of context… | specific | no | 0.000 | 0.000 | 2 | 2 |
| 27 | Can you suggest some recent datasets that have been used for studying… | specific | no | 0.000 | 0.000 | 2 | 2 |
| 28 | Could you direct me towards a study that explores the potential to pr… | specific | no | 1.000 | 0.000 | 1 | 2 |
| 29 | Could you point me to research on binary classification systems that… | specific | yes | 0.000 | 1.000 | 4 | 3 |
| 30 | Could you point me to studies that discuss the development of open in… | broad | yes | 1.000 | 1.000 | 4 | 3 |
| 31 | Could you point me to studies that have investigated dialectal variat… | broad | no | 0.000 | 0.000 | 2 | 0 |
| 32 | Could you point me toward some large-scale multilingual Amazon custom… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 33 | Could you provide me with a reference that discusses the development… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 34 | Could you recommend datasets that include SQL annotations over WikiTQ? | specific | no | 0.000 | 0.000 | 0 | 0 |
| 35 | Could you recommend studies that provide a baseline for experiments u… | specific | no | 0.000 | 0.000 | 0 | 3 |
| 36 | Could you suggest a paper that introduces an approach to relation ext… | specific | no | 0.000 | 0.000 | 1 | 4 |
| 37 | Could you suggest studies that employ novel methods for capturing dat… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 38 | Has there been any recent work or competitions focused on the develop… | specific | yes | 0.000 | 1.000 | 4 | 9 |
| 39 | I am exploring state-of-the-art techniques in language representation… | broad | no | 1.000 | 1.000 | 3 | 5 |
| 40 | I am looking for research that has explored topic and frame condition… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 41 | I am looking to understand more about sequence-to-sequence pre-traini… | broad | no | 1.000 | 1.000 | 8 | 4 |
| 42 | I would like to understand the theoretical basis for using the nuclea… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 43 | I'm conducting research on computational humor and looking at various… | specific | no | 0.500 | 0.500 | 5 | 5 |
| 44 | I'm exploring efficient transformer architectures for language embedd… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 45 | I'm exploring research that utilizes large datasets for the task of s… | specific | no | 0.000 | 0.000 | 1 | 2 |
| 46 | I'm exploring ways to enhance question answering systems through doma… | broad | no | 1.000 | 1.000 | 4 | 6 |
| 47 | I'm interested in understanding how perplexity is utilized in identif… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 48 | I'm looking for a comprehensive dataset that has been influential in… | specific | no | 1.000 | 0.000 | 3 | 2 |
| 49 | I'm looking for a paper that discusses improvements in constituency p… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 50 | I'm looking for innovative approaches to data annotation on platforms… | specific | yes | 0.000 | 0.000 | 1 | 4 |
| 51 | I'm looking into morphological embedding algorithms that build upon t… | specific | no | 0.000 | 0.000 | 4 | 6 |
| 52 | I'm looking into the distillation process of language models and woul… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 53 | I'm researching insertion-based decoding methods for semantic parsing… | broad | no | 1.000 | 1.000 | 1 | 1 |
| 54 | I'm researching on the efficacy of recurrent networks in language mod… | specific | yes | 0.000 | 0.500 | 0 | 1 |
| 55 | I'm searching for studies that explore advancements in dependency par… | specific | no | 1.000 | 1.000 | 2 | 4 |
| 56 | In discourse parsing literature, which works have explored parser per… | specific | yes | 0.000 | 0.000 | 7 | 11 |
| 57 | In researching metrics for human-interaction with computer-assisted t… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 58 | In the area of argument mining, could you point to literature that us… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 59 | In the context of Named Entity Recognition tasks across multiple lang… | specific | yes | 0.000 | 0.000 | 4 | 5 |
| 60 | In the context of machine translation, can you point me towards liter… | broad | no | 0.000 | 0.000 | 2 | 5 |
| 61 | In the context of natural language processing, I am looking for resea… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 62 | In the context of simultaneous machine translation, which tool or tec… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 63 | In the field of reinforcement learning models for multi-hop reasoning… | specific | no | 0.000 | 0.000 | 1 | 2 |
| 64 | What approaches have been used to address the limitations of the beam… | specific | no | 0.000 | 0.000 | 3 | 4 |
| 65 | What are some approaches to generating sports news reports from event… | specific | no | 1.000 | 0.000 | 1 | 2 |
| 66 | What are some good datasets for conversational question answering? | specific | yes | 0.000 | 0.500 | 2 | 3 |
| 67 | What are some of the key papers to look at for understanding how atte… | specific | no | 0.000 | 0.000 | 2 | 3 |
| 68 | What are some recent advancements in training systems to parse comple… | broad | no | 0.000 | 0.000 | 1 | 9 |
| 69 | What are some soft-constrained methods proposed in the literature for… | specific | no | 0.500 | 0.000 | 8 | 3 |
| 70 | What are some studies that leverage statistical machine translation m… | specific | no | 1.000 | 0.000 | 5 | 4 |
| 71 | What are some techniques or tools used in machine learning for matchi… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 72 | What are the recent developments in evaluating the flow or 'streaming… | specific | no | 0.000 | 0.000 | 3 | 1 |
| 73 | What paper should I look at if I am interested in the challenges of c… | specific | no | 0.000 | 0.000 | 10 | 7 |
| 74 | What papers should I refer to if I want to explore datasets and share… | specific | no | 0.000 | 0.000 | 5 | 2 |
| 75 | What prior works suggested that exposure bias could lead to hallucina… | specific | no | 0.500 | 0.500 | 5 | 5 |
| 76 | What research could I reference to understand the methodology for bin… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 77 | What research has been done on annotating user comments with claim ve… | specific | yes | 0.000 | 1.000 | 2 | 3 |
| 78 | What research has been done on improving named entity recognition tas… | broad | no | 1.000 | 1.000 | 1 | 1 |
| 79 | What research should I explore to understand methods for matching wor… | specific | no | 0.000 | 0.000 | 7 | 4 |
| 80 | When using pretrained transformer models for generating sentence embe… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 81 | Where can I find a corpus of CCG annotations for natural language pro… | broad | yes | 0.000 | 0.500 | 4 | 2 |
| 82 | Where can I find a detailed discussion on automating the assessment o… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 83 | Where can I find a discourse treebank tailored to Chinese newswire ar… | specific | no | 0.000 | 0.000 | 12 | 13 |
| 84 | Where can I find a large corpus of annotated social media posts conce… | specific | no | 0.000 | 1.000 | 1 | 2 |
| 85 | Where can I find a multilingual corpus that includes reviews on DVDs,… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 86 | Where can I find a paper that discusses annotating events in text wit… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 87 | Where can I find guidelines on standard practices for probing machine… | broad | no | 0.000 | 0.000 | 1 | 2 |
| 88 | Where can I find information on self-attentive parsers that have been… | broad | no | 0.000 | 0.000 | 2 | 0 |
| 89 | Where can I find interdisciplinary research that investigates how cre… | broad | no | 1.000 | 1.000 | 3 | 3 |
| 90 | Where can I find multilingual datasets used for the task of intended… | specific | no | 1.000 | 1.000 | 8 | 8 |
| 91 | Where can I find research about automatic evaluation metrics in summa… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 92 | Where might I find a dataset annotated specifically for patronizing a… | broad | no | 0.000 | 1.000 | 0 | 2 |
| 93 | Where might I find research on the evaluation of consistency in gener… | broad | yes | 0.000 | 0.000 | 0 | 1 |
| 94 | Which corpora are frequently used in research to benchmark English re… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 95 | Which paper specifies the typical configurations used in fine-tuning… | specific | no | 1.000 | 0.000 | 1 | 1 |
| 96 | Which papers should I refer to for learning about the application of… | broad | yes | 0.000 | 0.000 | 1 | 2 |
| 97 | Which studies should I look into that have explored the task of factu… | broad | no | 0.400 | 0.000 | 9 | 3 |
| 98 | Which work should I explore to understand the techniques that expand… | specific | no | 0.000 | 1.000 | 4 | 5 |
| 99 | *Could you suggest a dataset with legally or ethically contentious co… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 100 | Are there any papers on training video-language models with contrasti… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 101 | Are there any recent papers investigating the use of expert and anti-… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 102 | Are there any research papers investigating the improvement of radiol… | specific | no | 0.000 | 0.000 | 4 | 4 |
| 103 | Are there any studies investigating example-based approaches to predi… | specific | yes | 0.500 | 0.500 | 1 | 1 |
| 104 | Are there any studies investigating sentiment analysis through text-t… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 105 | Are there any studies on incorporating external commonsense knowledge… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 106 | Are there studies examining how well question answering systems perfo… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 107 | Are there studies that investigate debiasing language models automati… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 108 | Can you give me a paper that does self-supervised contrastive learnin… | broad | no | 0.000 | 1.000 | 4 | 5 |
| 109 | Can you recommend a dialogue summarization dataset mined from broadca… | broad | no | 1.000 | 1.000 | 1 | 1 |
| 110 | Can you recommend research that uses an LLM to generate better prompt… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 111 | Can you show me a paper that built a large structured knowledge base… | broad | no | 0.000 | 0.000 | 4 | 4 |
| 112 | Can you suggest research that deals with the multiple input sources i… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 113 | Could you direct me to research that evaluates few-shot slot tagging… | specific | yes | 1.000 | 0.000 | 2 | 0 |
| 114 | Could you direct me to studies investigating the enhancement of bi-en… | broad | no | 0.000 | 0.000 | 0 | 3 |
| 115 | Could you point me to research that tackles the issue of disambiguati… | specific | yes | 1.000 | 1.000 | 8 | 5 |
| 116 | Could you recommend a contemporary research paper that has advanced n… | broad | no | 1.000 | 0.000 | 1 | 0 |
| 117 | Could you recommend a paper that builds a writing assistant with auto… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 118 | Could you recommend a study that does data-augmentation for biomedica… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 119 | Could you recommend a study that examines how cross project code summ… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 120 | Could you recommend a study that examines how incorporating external… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 121 | Could you recommend a study that examines the intricacies of few-shot… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 122 | Could you recommend a study that explores a pre-trained multilingual… | specific | yes | 0.000 | 1.000 | 1 | 2 |
| 123 | Could you recommend a study that explores employing variational autoe… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 124 | Could you recommend a study that explores how language models are not… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 125 | Could you recommend a study that explores mitigating bias in natural… | specific | no | 0.000 | 0.000 | 2 | 2 |
| 126 | Could you recommend a study that explores strategies for improving mu… | broad | yes | 1.000 | 1.000 | 1 | 1 |
| 127 | Could you recommend a study that explores the difficulties in creatin… | specific | no | 0.000 | 0.000 | 2 | 3 |
| 128 | Could you recommend a study that explores the improvement of Chinese… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 129 | Could you recommend a study that initializes embeddings in multilingu… | specific | no | 0.000 | 0.000 | 2 | 2 |
| 130 | Could you recommend a study that investigates employing graph neural… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 131 | Could you recommend a study that investigates employing prefix vector… | broad | yes | 1.000 | 1.000 | 4 | 4 |
| 132 | Could you recommend a study that investigates enhancing prompt engine… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 133 | Could you recommend a study that investigates enhancing token alignme… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 134 | Could you recommend a study that investigates graph-based modeling of… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 135 | Could you recommend a study that investigates guiding abstractive sum… | broad | yes | 1.000 | 1.000 | 4 | 4 |
| 136 | Could you recommend a study that investigates how a subset with clean… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 137 | Could you recommend a study that investigates how contrastive learnin… | broad | no | 0.000 | 0.000 | 5 | 3 |
| 138 | Could you recommend a study that investigates how integrating model q… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 139 | Could you recommend a study that investigates incorporating a fact me… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 140 | Could you recommend a study that investigates knowledge transfer from… | specific | no | 1.000 | 0.000 | 3 | 4 |
| 141 | Could you recommend a study that investigates representing entities i… | specific | yes | 0.000 | 0.000 | 1 | 1 |
| 142 | Could you recommend a study that investigates text generation from ta… | broad | no | 1.000 | 0.000 | 3 | 1 |
| 143 | Could you recommend a study that investigates the implementation of s… | broad | no | 0.000 | 0.000 | 1 | 0 |
| 144 | Could you recommend a study that investigates the improvement of know… | broad | yes | 1.000 | 1.000 | 2 | 2 |
| 145 | Could you recommend a study that investigates the use of trainable pr… | broad | no | 0.000 | 0.000 | 0 | 4 |
| 146 | Could you recommend a study that uses feedback-driven decoding for pr… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 147 | Could you recommend articles that explore the role of late interactio… | broad | yes | 0.000 | 1.000 | 1 | 3 |
| 148 | Could you recommend research articles that explore the application of… | broad | no | 0.000 | 0.000 | 7 | 4 |
| 149 | Could you recommend research papers that explore applying knowledge d… | specific | yes | 0.000 | 1.000 | 0 | 2 |
| 150 | Could you recommend research papers that investigate employing Transf… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 151 | Could you recommend research that analyses prompt tuning as a method… | broad | no | 0.000 | 0.000 | 1 | 2 |
| 152 | Could you recommend research that assesses how well language learning… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 153 | Could you recommend research that assesses how well large language mo… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 154 | Could you recommend research that assesses techniques to mitigate int… | broad | yes | 0.000 | 1.000 | 0 | 1 |
| 155 | Could you recommend research that employs a relaxed l0 regularization… | specific | no | 0.000 | 0.000 | 2 | 3 |
| 156 | Could you recommend research that evaluates the performance decline i… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 157 | Could you recommend research that examines how an annotator's individ… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 158 | Could you recommend research that examines how decoding strategies li… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 159 | Could you recommend research that examines how multihead attention ne… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 160 | Could you recommend research that examines how optimized continuous p… | specific | yes | 0.000 | 0.000 | 3 | 3 |
| 161 | Could you recommend research that examines how syntactic configuratio… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 162 | Could you recommend research that examines the challenges faced by pr… | specific | yes | 0.000 | 0.000 | 2 | 3 |
| 163 | Could you recommend research that examines the effect of example sequ… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 164 | Could you recommend research that explores how the loss of spatial in… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 165 | Could you recommend research that explores identifying excess and ins… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 166 | Could you recommend research that has introduced a dual-phase method… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 167 | Could you recommend research that improves knowledge base generation… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 168 | Could you recommend research that introduces a metric for assessing T… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 169 | Could you recommend research that investigates applying conventional… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 170 | Could you recommend research that investigates generative modeling ap… | specific | no | 0.000 | 0.000 | 2 | 1 |
| 171 | Could you recommend research that investigates how to use contrastive… | broad | yes | 1.000 | 1.000 | 2 | 5 |
| 172 | Could you recommend research that investigates how to use data augmen… | broad | yes | 0.500 | 0.500 | 2 | 1 |
| 173 | Could you recommend research that investigates merging speech and tex… | broad | no | 1.000 | 1.000 | 2 | 2 |
| 174 | Could you recommend research that investigates methods for fine-tunin… | broad | no | 0.000 | 1.000 | 0 | 1 |
| 175 | Could you recommend research that investigates techniques for creatin… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 176 | Could you recommend research that investigates the enhancement of neu… | broad | no | 0.000 | 1.000 | 1 | 4 |
| 177 | Could you recommend research that investigates the impact of randomly… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 178 | Could you recommend research that investigates the influence of cogni… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 179 | Could you recommend research that investigates using autoencoder arch… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 180 | Could you recommend research that proposed enhancing the RoBERTa mode… | broad | no | 1.000 | 1.000 | 1 | 1 |
| 181 | Could you recommend scholarly articles that investigate the practice… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 182 | Could you recommend studies on hierarchical modeling of user interest… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 183 | Could you recommend studies that concentrate on analyzing and constru… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 184 | Could you recommend studies that investigate fine-tuning pre-trained… | broad | no | 1.000 | 1.000 | 8 | 8 |
| 185 | Could you recommend studies that tackle the issue of popularity bias… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 186 | Could you recommend studies which explore how to optimally select dem… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 187 | Could you suggest a dataset containing diverse, intricate natural lan… | specific | no | 1.000 | 1.000 | 3 | 1 |
| 188 | Could you suggest a dataset for question-answering frameworks utilizi… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 189 | Could you suggest a research article that explores generative methods… | specific | no | 1.000 | 0.000 | 2 | 1 |
| 190 | Could you suggest a study examining how transformer models utilize fe… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 191 | Could you suggest a study that evaluates cross-encoder BERT rankers? | broad | no | 0.000 | 0.000 | 0 | 1 |
| 192 | Could you suggest a study that examines how well contrastive learning… | broad | no | 1.000 | 0.000 | 3 | 3 |
| 193 | Could you suggest a study that explores a cohesive pre-training metho… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 194 | Could you suggest a study that explores a compression method that mer… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 195 | Could you suggest a study that explores data annotation paradigms tha… | broad | no | 1.000 | 0.000 | 3 | 1 |
| 196 | Could you suggest a study that explores employing a beta distribution… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 197 | Could you suggest a study that explores improved training methods for… | broad | no | 1.000 | 0.000 | 4 | 4 |
| 198 | Could you suggest a study that explores the idea of using prompts to… | broad | no | 0.000 | 0.000 | 0 | 2 |
| 199 | Could you suggest a study that explores the use of multi-modal pre-tr… | broad | no | 0.000 | 0.000 | 0 | 2 |
| 200 | Could you suggest a study that investigates the incorporation of huma… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 201 | Could you suggest a study that proposes high-parameter efficeint fine… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 202 | Could you suggest a thorough comparative analysis or review of the pe… | specific | no | 1.000 | 0.000 | 4 | 3 |
| 203 | Could you suggest a triplet-formatted structured dataset suitable for… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 204 | Could you suggest an article that leverages the spatial information a… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 205 | Could you suggest datasets that can benchmark LLM performance in achi… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 206 | Could you suggest papers that tackle conversational search by using r… | broad | yes | 0.000 | 0.000 | 2 | 3 |
| 207 | Could you suggest research on detecting common errors like additions… | specific | no | 1.000 | 1.000 | 4 | 4 |
| 208 | Could you suggest research that assesses if language models use exten… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 209 | Could you suggest research that concentrates on pinpointing sentence… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 210 | Could you suggest research that examines a system for multimodal anno… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 211 | Could you suggest research that examines how coreference resolution a… | specific | no | 0.000 | 0.000 | 1 | 3 |
| 212 | Could you suggest research that examines how prompt tuning can be use… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 213 | Could you suggest research that examines how prompt tuning efficacy i… | specific | no | 1.000 | 1.000 | 1 | 2 |
| 214 | Could you suggest research that examines how strangers exchange infor… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 215 | Could you suggest research that examines how the order of in-context… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 216 | Could you suggest research that examines how well language models wor… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 217 | Could you suggest research that examines how well prompt tuning using… | broad | no | 0.000 | 1.000 | 0 | 5 |
| 218 | Could you suggest research that examines how well structured pruning… | specific | no | 0.000 | 0.000 | 4 | 1 |
| 219 | Could you suggest research that examines the application of specializ… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 220 | Could you suggest research that examines the challenges faced by neur… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 221 | Could you suggest research that examines the difficulties in employin… | broad | no | 1.000 | 1.000 | 1 | 3 |
| 222 | Could you suggest research that examines the effects of starting lang… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 223 | Could you suggest research that explores a pre-trained encoder-decode… | specific | no | 0.000 | 1.000 | 0 | 6 |
| 224 | Could you suggest research that explores employing independently samp… | specific | no | 1.000 | 1.000 | 4 | 4 |
| 225 | Could you suggest research that explores generating synthetic labels… | broad | yes | 0.000 | 0.000 | 0 | 2 |
| 226 | Could you suggest research that explores the drawbacks of dense retri… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 227 | Could you suggest research that explores the idea of training soft pr… | broad | yes | 0.000 | 0.000 | 0 | 4 |
| 228 | Could you suggest research that explores the improvement of Recurrent… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 229 | Could you suggest research that includes an online community dataset… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 230 | Could you suggest research that investigates a clustering-based effic… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 231 | Could you suggest research that investigates across multiple language… | specific | no | 0.000 | 0.000 | 2 | 5 |
| 232 | Could you suggest research that investigates applying combinatorial o… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 233 | Could you suggest research that investigates aspect-based sentiment a… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 234 | Could you suggest research that investigates efficient finetuning met… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 235 | Could you suggest research that investigates employing graph attentio… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 236 | Could you suggest research that investigates enhancing zero-shot ques… | specific | no | 0.500 | 0.500 | 2 | 2 |
| 237 | Could you suggest research that investigates expanding keyword collec… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 238 | Could you suggest research that investigates graph-based methods for… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 239 | Could you suggest research that investigates how cross-attention mech… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 240 | Could you suggest research that investigates how hierarchical structu… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 241 | Could you suggest research that investigates how many evidence senten… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 242 | Could you suggest research that investigates how neural language mode… | broad | no | 1.000 | 0.000 | 1 | 2 |
| 243 | Could you suggest research that investigates how undetectable backdoo… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 244 | Could you suggest research that investigates improving retrieval-base… | specific | yes | 1.000 | 1.000 | 2 | 2 |
| 245 | Could you suggest research that investigates the use of past dialogue… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 246 | Could you suggest research that investigates training BERT-based clas… | broad | yes | 0.000 | 0.000 | 2 | 3 |
| 247 | Could you suggest research that offers an in-depth examination of the… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 248 | Could you suggest research that shows multilingual language models ca… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 249 | Could you suggest research that trains language models specifically o… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 250 | Could you suggest research that tries to interpret how bi-directional… | broad | no | 0.000 | 0.000 | 1 | 2 |
| 251 | Could you suggest some work that develops multimodal models with cont… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 252 | Could you suggest studies focused on emotion-classification within gr… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 253 | Has any research explored using other off-the-shelf summarization tec… | specific | no | 0.000 | 0.000 | 6 | 6 |
| 254 | Has any research tried to mitigate overfitting in weakly-supervised s… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 255 | Has any study explored the zero-shot extraction of persona characteri… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 256 | Has there been any research that uses multiple models to learn the pr… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 257 | Has there been any work that improves the work on integrated gradient… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 258 | Have any new metrics been developed to assess the factual alignment o… | broad | no | 0.000 | 0.000 | 1 | 2 |
| 259 | Have any papers tried to address the background-shift problem in name… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 260 | Have any recent publications explored the use of neural network metho… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 261 | Have any research efforts been made to gather dialogue data via crowd… | broad | yes | 0.000 | 0.000 | 0 | 1 |
| 262 | Have any research papers been published on models for representing se… | specific | no | 0.000 | 0.000 | 0 | 4 |
| 263 | Have any research papers collected feedback from real users who were… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 264 | Have any research papers critically analyzed the performance speed of… | specific | no | 0.000 | 0.000 | 3 | 5 |
| 265 | Have any research papers examined the efficacy of multilingual text-t… | broad | yes | 0.000 | 1.000 | 0 | 1 |
| 266 | Have any research papers examined whether using language models for p… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 267 | Have any research papers explored methods to improve BERT's efficienc… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 268 | Have any research papers introduced a dedicated pre-training architec… | broad | no | 1.000 | 1.000 | 2 | 2 |
| 269 | Have any research papers investigated human capacity to distinguish A… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 270 | Have any research papers investigated the creation of datasets throug… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 271 | Have any research papers suggested methods for summarizing arbitrary… | specific | no | 1.000 | 1.000 | 2 | 3 |
| 272 | Have any research papers suggested techniques for automatically choos… | specific | no | 0.000 | 0.000 | 1 | 2 |
| 273 | Have any research papers tried to create conversational agents with i… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 274 | Have any studies explored the creation of memory management systems i… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 275 | Have there been any advancements in language models that operate with… | specific | yes | 0.000 | 1.000 | 2 | 2 |
| 276 | How can I locate a dataset containing toxic sentence pairs alongside… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 277 | How can SQL-to-text be utilized to improve text-to-SQL parsing throug… | specific | yes | 1.000 | 1.000 | 2 | 4 |
| 278 | How can dense retrieval models for open-domain question answering be… | broad | no | 1.000 | 1.000 | 4 | 6 |
| 279 | I know about prompt tuning, but have any works tried learning embeddi… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 280 | In multi-hop question answering, is there a paper that explores "per-… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 281 | Is it possible to adatp named entity recognition systems to learn new… | specific | no | 0.000 | 0.000 | 2 | 4 |
| 282 | Is there a benchmark designed to assess language models' social biase… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 283 | Is there a comprehensive dataset available for summarizing broad-spec… | broad | yes | 0.000 | 1.000 | 0 | 2 |
| 284 | Is there a dataset available for open-domain targeted sentiment analy… | specific | no | 1.000 | 1.000 | 5 | 5 |
| 285 | Is there a dataset containing question-answer pairs used in psycholog… | broad | no | 1.000 | 1.000 | 2 | 2 |
| 286 | Is there a research paper that has developed a customer service conve… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 287 | Is there a specialized question answering dataset that concentrates o… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 288 | Is there a study that investigates if large language models can assis… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 289 | Is there any paper that tried fine-tuning mBERT to enhance word-level… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 290 | Is there any research that investigates how to use Transformer decode… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 291 | Is there research examining if multilingual pre-trained models utiliz… | specific | no | 0.000 | 0.000 | 2 | 3 |
| 292 | Is there research on a specialized language model designed to detect… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 293 | Is there research that argues for transparency and open-access to the… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 294 | Is there research that investigates embedding multi-bit data into wat… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 295 | Is there work on text classification that explores using BERT for the… | specific | no | 0.000 | 1.000 | 0 | 3 |
| 296 | What approaches have been suggested to lower the computational demand… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 297 | What are some scholarly articles that explore scaling laws for parame… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 298 | What are some scholarly articles that explore the enhancement of dens… | specific | yes | 0.000 | 0.000 | 1 | 1 |
| 299 | What are some studies that explore data-poisoning strategies that onl… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 300 | What are the latest advancements in predicting suicidal tendencies us… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 301 | What are the latest developments in conversational agents that integr… | broad | no | 0.000 | 1.000 | 1 | 1 |
| 302 | What benchmarks have prior research utilized to assess models perform… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 303 | What concerns or key points have been highlighted in scholarly articl… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 304 | What difficulties do neural conversational models face, particularly… | broad | no | 0.000 | 0.000 | 2 | 2 |
| 305 | What literature is available on training semantic parsers with deep l… | specific | no | 0.000 | 0.000 | 2 | 4 |
| 306 | What methods exist for tailoring news suggestions that consider a use… | specific | no | 1.000 | 0.000 | 1 | 5 |
| 307 | What papers discuss the effect of false negatives among hard negative… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 308 | What papers explore replacing schema linking with human annotations t… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 309 | What recent developments in transformer architecture aim to improve t… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 310 | What recent research has been conducted on improving few-shot learnin… | specific | no | 1.000 | 0.000 | 3 | 4 |
| 311 | What research articles should I consult to understand a method for qu… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 312 | What research exists comparing adapter-based tuning and full fine-tun… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 313 | What research exists on employing generative models with latent varia… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 314 | What research exists on incorporating knowledge graphs into language… | broad | no | 0.000 | 0.000 | 0 | 4 |
| 315 | What research exists on leveraging syntactic roles and semantic inter… | specific | no | 0.500 | 0.500 | 1 | 1 |
| 316 | What research exists on the impact of scaling on prompt tuning effici… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 317 | What research exists on using reinforcement learning methods for even… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 318 | What research has been conducted on applying contrastive techniques t… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 319 | What research has been conducted on creating neural network framework… | broad | no | 1.000 | 0.000 | 5 | 6 |
| 320 | What research has been conducted on determining the ideal segment len… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 321 | What research has been conducted on enhancing conversational generati… | broad | no | 1.000 | 1.000 | 1 | 1 |
| 322 | What research has been conducted on incorporating visual data into th… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 323 | What research has been conducted on news recommendation engines that… | specific | no | 1.000 | 0.000 | 1 | 5 |
| 324 | What research has been conducted on scaling within-document coreferen… | broad | no | 1.000 | 1.000 | 4 | 5 |
| 325 | What research has been conducted on the impact of intervening at inte… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 326 | What research is available on acquiring sentence embeddings through u… | broad | no | 0.000 | 0.000 | 7 | 8 |
| 327 | What research is available on hybrid approaches that combine extracti… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 328 | What research is available on the concept of using prefix tokens as a… | specific | no | 0.000 | 1.000 | 1 | 3 |
| 329 | What research should I consult regarding the application of continuou… | broad | no | 0.000 | 0.500 | 0 | 5 |
| 330 | What resources or toolkits are available to facilitate prompt-based l… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 331 | What sources offer research on maintaining factual accuracy at the en… | specific | yes | 1.000 | 1.000 | 1 | 7 |
| 332 | What techniques and frameworks have been suggested for summarizing ex… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 333 | What techniques exist for efficiently fine-tuning transformer languag… | broad | no | 0.000 | 1.000 | 1 | 3 |
| 334 | What techniques exist for incorporating context in detecting emotions… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 335 | What techniques exist to enhance the few-shot fine-tuning performance… | broad | no | 0.500 | 0.500 | 1 | 1 |
| 336 | What techniques have been investigated to enhance multimodal sentimen… | broad | no | 0.000 | 0.000 | 0 | 1 |
| 337 | Where can I find a database of good prompts to use for prompting lang… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 338 | Where can I read about the using soft embeddings to elicit knowledge… | broad | no | 0.000 | 0.000 | 2 | 1 |
| 339 | Which method involves training additional prompt tokens for every lay… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 340 | Which paper has conducted a thorough analysis of how language models… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 341 | Which paper introduced the task of creating extended, coherent dialog… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 342 | Which paper presents a platform that emphasizes evaluating the robust… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 343 | Which paper shows that generated captions of models are still worse t… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 344 | Which paper shows that human experts and non-experts focus on very di… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 345 | Which work introduces sparse attention modules and evaluate specifica… | broad | no | 0.000 | 0.000 | 2 | 2 |
| 346 | Which work pushes the limit of model quantization in BERT models by i… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 347 | Which work shows that only emplying instance-level uncertainty metric… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 348 | Which work shows that reducing the number of training epochs effectiv… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 349 | Which work suggests that machine translation models might get too con… | specific | no | 1.000 | 1.000 | 3 | 1 |
| 350 | Which works shows that training large language models with purely mat… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 351 | ould you direct me to research that shows that the transfer of specia… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 352 | Are there any examples of using dense phrase retrieval systems in the… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 353 | Are there any large-scale and open-source text simplification dataset… | specific | no | 0.000 | 0.000 | 1 | 3 |
| 354 | Are there any papers that build dense retrievers with mixture-of-expe… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 355 | Could you recommend a dataset paper which presents relation extractio… | specific | no | 0.000 | 0.000 | 6 | 5 |
| 356 | Find the NLP paper that focuses on dialogue generation and introduces… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 357 | Give me a paper proposing to circumvent a single-truth target in trai… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 358 | How to achieve zero-shot lip reading? | specific | yes | 0.000 | 1.000 | 4 | 2 |
| 359 | How to better attract readers to news articles by generating personal… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 360 | How to faithfully and explicitly measure the helpfulness of human exp… | broad | no | 1.000 | 1.000 | 3 | 4 |
| 361 | If one would like to train (or evaluate) a helpful assistant agent th… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 362 | In multimodal (multilingual) abstractive summarization field, is ther… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 363 | Is there a Chinese hate speech paper that constructs an insulting lex… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 364 | Is there a dataset that allows to perform aspect-based sentiment clas… | broad | yes | 0.000 | 0.000 | 1 | 0 |
| 365 | Is there a decoder-only language model that does not use a tokenizer… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 366 | Is there a dialogue dataset where a speaker's utterance is grounded i… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 367 | Is there a method for measuring the critical errors that a dialogue s… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 368 | Is there a method that measures the information provided in a (model… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 369 | Is there a paper comparing knowledge distillation and human annotatio… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 370 | Is there a paper exploring the curse of multilinguality for similar l… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 371 | Is there a paper that applies large language models to visual Raven’s… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 372 | Is there a paper that connects the basic elements of storytelling wit… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 373 | Is there a paper that links exposure bias to distillation? | broad | no | 1.000 | 0.000 | 2 | 0 |
| 374 | Is there a paper that shows that language models' error distribution… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 375 | Is there a paper that supports the use of automated coherence metrics… | specific | no | 0.000 | 1.000 | 2 | 2 |
| 376 | Is there a paper that uses Explainable AI techniques to investigate h… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 377 | Is there a paper that uses an app for a popular tabletop game to gath… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 378 | Is there a paper that uses evolutionary algorithms and neural MT metr… | broad | no | 0.000 | 0.000 | 1 | 3 |
| 379 | Is there a paper that uses similarity scores to check knowledge in di… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 380 | Is there a paper that uses the tree structure of math equations in au… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 381 | Is there a paper that utilizes the characteristics of human evolution… | specific | yes | 0.000 | 0.000 | 0 | 1 |
| 382 | Is there a study that shows how to help the demonstration retriever b… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 383 | Is there a tool that can automatically segment speech and the corresp… | specific | no | 0.000 | 0.000 | 1 | 3 |
| 384 | Is there an evaluation metric for natural language generation that pr… | specific | no | 1.000 | 0.000 | 4 | 1 |
| 385 | Is there any dataset that contains minimally-contrasting social situa… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 386 | Is there any paper about style transfer for stories? | broad | no | 1.000 | 0.000 | 2 | 0 |
| 387 | Is there any paper exploring real speakers and thus performing multim… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 388 | Is there any paper leverages knowledge distillation of language model… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 389 | Is there any paper that address attacks on code models by leveraging… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 390 | Is there any paper that aligns speech and text embeddings better than… | specific | yes | 0.000 | 0.000 | 1 | 0 |
| 391 | Is there any paper that applies curriculum learning to various NLG ta… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 392 | Is there any paper that applies symbolic distillation on black-box ge… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 393 | Is there any paper that attempts to evaluate the similarity of meanin… | specific | no | 0.000 | 0.000 | 2 | 4 |
| 394 | Is there any paper that automatically creates a dataset for summarizi… | specific | yes | 1.000 | 0.000 | 3 | 2 |
| 395 | Is there any paper that combines causal inference and finetuning for… | specific | no | 1.000 | 0.000 | 2 | 1 |
| 396 | Is there any paper that constructs augmented training data based on t… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 397 | Is there any paper that employs code LLMs to iteratively generate and… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 398 | Is there any paper that explores and annotates the effectiveness of u… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 399 | Is there any paper that explores using only an encoder-only masked la… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 400 | Is there any paper that investigates backdoor attacks across various… | broad | no | 0.000 | 0.000 | 0 | 3 |
| 401 | Is there any paper that leverages graph neural network by integrating… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 402 | Is there any paper that leverages syntactic rules to explicitly guide… | broad | no | 1.000 | 0.000 | 2 | 9 |
| 403 | Is there any paper that performs adversarial training on frame level… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 404 | Is there any paper that proposes a new multimodal video dataset that… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 405 | Is there any paper that proposes a set of criteria to comprehensively… | broad | no | 0.000 | 0.000 | 3 | 1 |
| 406 | Is there any paper that reveals annotation problems in cross-lingual… | specific | no | 1.000 | 1.000 | 4 | 5 |
| 407 | Is there any paper that studies a teacher AI inferring mental states… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 408 | Is there any paper that tries to investigate LLMs’ capabilities in so… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 409 | Is there any paper that uses data collected from the Dark Web, specif… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 410 | Is there any paper that uses prompt tuning in multi-answer QA? | specific | no | 0.000 | 0.000 | 2 | 1 |
| 411 | Is there any paper that uses token-level loss to enhance sentence-lev… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 412 | Is there any paper that utilizes Gaussian processes to analyze the vu… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 413 | Is there any paper that utilizes graph structure to model conversatio… | specific | yes | 1.000 | 0.000 | 1 | 0 |
| 414 | Is there any paper that utilizes masked language modeling to defend a… | broad | yes | 1.000 | 1.000 | 3 | 3 |
| 415 | Is there any research paper that can extract attributes from both a p… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 416 | Is there any work that allows large numbers of model outputs to be en… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 417 | Is there any work that attacks language models in dialogue generation? | specific | no | 0.000 | 0.000 | 1 | 1 |
| 418 | Is there any works that explores how to achieve balance between repre… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 419 | Is there commonsense reasoning dataset which generates diverse senten… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 420 | Is there such a factuality evaluation dataset that can be used to eva… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 421 | Is there such a reading comprehension dataset in understanding a snip… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 422 | Provide an example of a paper which proposes a method to learn a dyna… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 423 | What are some data-efficient ways to learn text embeddings thru contr… | specific | yes | 1.000 | 1.000 | 5 | 2 |
| 424 | What are some methods for solving the class-incremetal continual lear… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 425 | What is a large event-coverage general-domain event argument extracti… | broad | no | 1.000 | 1.000 | 1 | 2 |
| 426 | What is the first paper to address the problem of predicting knowledg… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 427 | What is the performance of large language models in text summarizatio… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 428 | What limitations do large language models have in evaluating informat… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 429 | What paper compares humans' and language models' non-literal interpre… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 430 | What work attempts to explore multi-hop reasoning by densifying commo… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 431 | Which article first proposed shuffled-group-whitening to solve the pr… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 432 | Which dataset supports narration generation and temporal localization… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 433 | Which family of model generally perform the best for the event concep… | broad | no | 0.000 | 0.000 | 1 | 0 |
| 434 | Which is the first multimodal model combining text and speech transfo… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 435 | Which knowledge graph completion method focuses on reducing memory us… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 436 | Which language model distillation paper that first identified the cap… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 437 | Which numerical reasoning paper first published a dataset that consid… | specific | yes | 0.000 | 0.000 | 3 | 2 |
| 438 | Which paper about parameter-efficient finetuning first proposes to fe… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 439 | Which paper combines the advantages of different frameworks for gramm… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 440 | Which paper did a comprehensive survey of the code large language mod… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 441 | Which paper employs a two-stage approach in generative models to tack… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 442 | Which paper enables interactive semantic parsing by training an error… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 443 | Which paper explored training a GPT-2 for automatic diagnosis, emphas… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 444 | Which paper first aggregates statements to represent political actors… | specific | no | 1.000 | 1.000 | 1 | 2 |
| 445 | Which paper first applied the chain-of-thought technique in the text… | specific | yes | 0.000 | 0.000 | 1 | 1 |
| 446 | Which paper first apply mixture of experts idea to large language mod… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 447 | Which paper first attempts to take potential dependencies among same-… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 448 | Which paper first combines different methods for uncertainty quantifi… | specific | yes | 0.000 | 0.000 | 1 | 1 |
| 449 | Which paper first combines rewriting and expansion methods to reformu… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 450 | Which paper first conducted the positioned error test for the MAUVE m… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 451 | Which paper first construct large-scale corpus to improve in-context… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 452 | Which paper first constructed a structured knowledge base to intercon… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 453 | Which paper first explored In-context learning in a cross lingual set… | specific | no | 1.000 | 1.000 | 4 | 4 |
| 454 | Which paper first found that multilingual models can inference cross-… | specific | yes | 0.000 | 0.000 | 4 | 4 |
| 455 | Which paper first introduced document content as an intermediate gene… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 456 | Which paper first propose to mask positions to pre-train multi-modal… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 457 | Which paper first proposed a cross-domain language model to automatic… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 458 | Which paper first proposed extracting the pair of target and stance f… | specific | no | 1.000 | 1.000 | 4 | 4 |
| 459 | Which paper first proposed shared adapter module across layers? | specific | no | 0.000 | 0.000 | 0 | 0 |
| 460 | Which paper first proposed to combine pretrained masked language mode… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 461 | Which paper first proposed to only update some original weights of se… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 462 | Which paper first published a real-world Chinese-English text image t… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 463 | Which paper first shows that it is possible to maintain high LLM reas… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 464 | Which paper first shows that large language models can be prompted to… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 465 | Which paper first studied the efficiency robustness of multi-exit lan… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 466 | Which paper first use the attention weights to guide the simultaneous… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 467 | Which paper first used structural information for coherence modeling? | broad | no | 0.000 | 0.000 | 1 | 2 |
| 468 | Which paper found that mutual learning benefits multlingual models? | broad | no | 0.000 | 0.000 | 3 | 3 |
| 469 | Which paper highlights the need for leveraging all available resource… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 470 | Which paper introduce a DRO (distribution robust optimization) like t… | specific | no | 0.000 | 0.000 | 1 | 2 |
| 471 | Which paper introduced the human-evaluated timeliness metric for misi… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 472 | Which paper introduces the R-GCN technique into document-level joint… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 473 | Which paper investigates the influence of the diversity of source tas… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 474 | Which paper is among the earliest to train on extensive collection of… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 475 | Which paper is the first to comprehensively review the progress of de… | broad | no | 1.000 | 0.000 | 1 | 0 |
| 476 | Which paper makes sure that the questions used in the paper are all f… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 477 | Which paper measured how well the source-translation contribution by… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 478 | Which paper presents an easy to implement and high performing method… | specific | no | 0.000 | 0.000 | 1 | 2 |
| 479 | Which paper produces a dataset for text simplification in over 12 lan… | specific | no | 1.000 | 1.000 | 1 | 3 |
| 480 | Which paper proposed a learning-based data augmentation method for im… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 481 | Which paper proposed decomposing the logit update of each of the atte… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 482 | Which paper proposed dictionary-based Bayesian inference to improve t… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 483 | Which paper proposed the integration of human translators' considerat… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 484 | Which paper proposes a memory-efficient optimizer considering the con… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 485 | Which paper proposes the two-stage training method, i.e., task-specif… | specific | yes | 0.000 | 0.000 | 3 | 0 |
| 486 | Which paper proposes to use rewriting based approaches to defending a… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 487 | Which paper showed that social relationships were helpful for identif… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 488 | Which paper shows assessment of training instabilities at different l… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 489 | Which paper shows that in instruction tuning, the instructions can be… | specific | yes | 0.000 | 0.000 | 0 | 1 |
| 490 | Which paper studies how current retrieval systems handle queries whic… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 491 | Which paper studies the concept of enhancing the coverage of a select… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 492 | Which paper surveyed the datasets and tasks of asking clarification q… | specific | no | 1.000 | 1.000 | 3 | 1 |
| 493 | Which paper used both automatically generated and manual templates wi… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 494 | Which paper utilizes language models to generate singable lyrics that… | specific | no | 0.000 | 1.000 | 0 | 3 |
| 495 | Which paper was the first to propose combining human spoken language… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 496 | Which papers develop methods to make in-context learning more computa… | broad | no | 1.000 | 0.000 | 1 | 0 |
| 497 | Which papers were among the first to explore the task of targeted tra… | broad | no | 1.000 | 1.000 | 3 | 1 |
| 498 | Which pre-trained model is specifically designed for low-resource dia… | specific | no | 1.000 | 1.000 | 3 | 3 |
| 499 | Which research paper leverages event structure information from Abstr… | specific | no | 0.000 | 0.000 | 2 | 0 |
| 500 | Which vision-language model can demonstrate that visual grounding cou… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 501 | Which vision-language model paper in 2023 developed techniques that r… | specific | yes | 1.000 | 1.000 | 2 | 2 |
| 502 | Which was the first paper to explore the online adaptation of neural… | specific | no | 0.000 | 1.000 | 0 | 3 |
| 503 | Which work discusses an analysis of source and target contributions t… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 504 | Which work proposes an approach to improve candidate responses in the… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 505 | what's the first paper that manages to handle KBQA using LLMs without… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 506 | which paper first focuses on addressing the over-smoothing issue for… | specific | no | 1.000 | 1.000 | 3 | 1 |
| 507 | Can we reduce visual tokens in vision transformers right from the beg… | specific | no | 0.000 | 0.000 | 1 | 0 |
| 508 | Can we learn to represent an image with arbitary numbers of tokens? | specific | no | 0.000 | 0.000 | 0 | 1 |
| 509 | Are there any papers that construct convolutional networks which are… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 510 | Are there any papers that study whether you can identify if a LLM has… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 511 | Are there any papers that use a world model for planning to ensure th… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 512 | Are there datasets and benchmarks available for measuring LLM graph r… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 513 | Are there sequential learning guarantees for configuring a linear sys… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 514 | Can we find the solution of the Bilevel optimization when the lower-l… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 515 | Can you find a dataset that shows LLM-based evaluation may not be rel… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 516 | Can you find a research paper that discusses using structured pruning… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 517 | I'm using Local SGD with a decaying learning rate for distributed tra… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 518 | In video diffusion models, is there any paper that tried decomposing… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 519 | Is there a paper illustrating that pre-trained transformers from LLMs… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 520 | Is there a paper that takes a mixed machine learning and solver based… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 521 | Is there a paper which applies Bayesian optimization to modular conti… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 522 | Is there a paper which proposes a general data selection method based… | broad | yes | 0.000 | 0.000 | 0 | 0 |
| 523 | Is there a parameter-efficient fine-tuning method (PEFT) that allows… | specific | yes | 0.000 | 0.000 | 1 | 1 |
| 524 | Is there a single GNN model that can inductively generalize to any kn… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 525 | Is there a theory paper that explains why sometimes tuning momentum d… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 526 | Is there an existing dataset of images with alt-text that also includ… | specific | yes | 1.000 | 1.000 | 2 | 2 |
| 527 | Is there any generalizable NeRF paper that disentangles texture and s… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 528 | Is there any paper applies off-shelf GPT-2 model in D4RL tasks, using… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 529 | Is there any paper improves adversarial training by forming semantic… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 530 | Is there any paper that explores ways to parameterize neural networks… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 531 | Is there any paper that previously proposed to control a risk using p… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 532 | Is there any paper that seamlessly integrates the multigrid structure… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 533 | Is there any paper that theoretically explains why in-context reinfor… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 534 | Is there any paper that uses Lipschitz continuity in learning a dynam… | specific | no | 1.000 | 1.000 | 2 | 2 |
| 535 | Is there any paper trying to improve MLE for auto-regressive language… | specific | no | 0.000 | 0.000 | 3 | 3 |
| 536 | Name a paper which proposes a probabilsitic formulation of retrosynth… | specific | yes | 0.000 | 1.000 | 1 | 1 |
| 537 | What are some evaluation benchmarks for LLM privacy at inference time… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 538 | What are the key advantages of coupling neural SDEs with neural CDEs… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 539 | What is a paper studying data being collected in bundles in reinforce… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 540 | What is the first paper that theoretically studies training neural ne… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 541 | What is the first paper that uses the generalized linear model to ana… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 542 | What molecular representation learning paper introduced a benchmark t… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 543 | What open-source dataset combined knowledge retrieval with constraint… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 544 | What paper considers sensitive data issue when prompting large langua… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 545 | What paper evaluated the ability of visual few-shot learning models t… | broad | no | 0.000 | 0.000 | 1 | 1 |
| 546 | What paper first adapted ControlNet to generate continuous videos in… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 547 | What paper first associate the modeling frequency with input human sk… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 548 | What paper first extends rotary positional encoding (RoPE) for camera… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 549 | What paper first proposed a robust perceptual similarity metric with… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 550 | What paper first proposes that simply reversing the output can signif… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 551 | What paper first showed that you can score the code explanations usin… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 552 | What paper first used the technique of prompt engineering to generate… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 553 | What paper first uses decoupled workers in distributed RL system? | specific | no | 0.000 | 0.000 | 0 | 0 |
| 554 | What paper investigated the effect of the relative position (closer o… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 555 | What paper is the first to prove finetuned LLM can be a reliable judg… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 556 | What paper mitigates language model sampling errors due to the softma… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 557 | What paper mitigates the vocabulary size limitation when pretraining… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 558 | What paper proposes breaking down programming problems by predicting… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 559 | What paper showed first that one can build a fully differentiable mix… | specific | no | 1.000 | 0.000 | 1 | 1 |
| 560 | What paper shows that RLAIF can fully replace RLHF to align language… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 561 | What research first proposed a new kind of cascaded diffusion of a Ma… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 562 | What work first uses LLM to code robotic simulation tasks and show si… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 563 | What work proposes a model to learn a latent regular cell complex fro… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 564 | What work proposes to combine video foundation models with vision lan… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 565 | Which backdoor paper first used the CLIP to suppress benign features… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 566 | Which foundation model paper first proposed a time series model with… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 567 | Which is one of the first papers to highlight and resolve the distrib… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 568 | Which machine learning paper proposed certified robustness in the mal… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 569 | Which multimodal large language model represents visual data as the d… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 570 | Which neural theorem proving paper first attempted to prove theorems… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 571 | Which paper considers both weights and activations when pruning large… | specific | yes | 1.000 | 1.000 | 1 | 1 |
| 572 | Which paper contains quantitative results demonstrating taking VQ tok… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 573 | Which paper examined the scalability of instruction-tuning with respe… | specific | no | 0.000 | 0.000 | 0 | 2 |
| 574 | Which paper first applied the chain of thought concepts in 3D localiz… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 575 | Which paper first derived online occupany estimation technique to get… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 576 | Which paper first found that REINFORCE works better than actor critic… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 577 | Which paper first found that when transformers are trained to in-cont… | specific | no | 1.000 | 1.000 | 3 | 4 |
| 578 | Which paper first investigates the knowledge preferences of LLMs when… | specific | no | 0.000 | 0.000 | 0 | 1 |
| 579 | Which paper first proposes a unified framework for black-box and whit… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 580 | Which paper first proved that wide-enough transformer architectures t… | specific | no | 0.000 | 1.000 | 0 | 1 |
| 581 | Which paper first showed that task-specific knowledge embedded in par… | specific | yes | 0.000 | 0.000 | 0 | 0 |
| 582 | Which paper first studied differential privacy for in-context learnin… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 583 | Which paper first study POMDP with enhanced feedback on observations? | specific | no | 1.000 | 1.000 | 1 | 1 |
| 584 | Which paper first tried to fine-tune LLMs with chain-of-thoughts and… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 585 | Which paper first used language models to emulate tool executions for… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 586 | Which paper formally defines the problem of model selection in llm ag… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 587 | Which paper found that using common character encodings and ciphers,… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 588 | Which paper in human motion generation can control the spatial locati… | specific | yes | 0.000 | 1.000 | 0 | 1 |
| 589 | Which paper is the first to model the helpfulness and harmlessness al… | specific | no | 1.000 | 0.000 | 1 | 0 |
| 590 | Which paper proposes an alignment framework that steers language mode… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 591 | Which paper proposes to integrate black-box LLMs with a pool of small… | specific | no | 0.000 | 0.000 | 0 | 0 |
| 592 | Which paper studies how difficult is a policy learning problem under… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 593 | Which paper trains on linear regression to hypothesize how fine-tunin… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 594 | Which paper uses the latent diffusion model for the first time to sol… | specific | no | 0.000 | 0.000 | 1 | 1 |
| 595 | Which paper utilized MMD flows with Riesz kernels to solve Bayesian i… | specific | no | 1.000 | 1.000 | 1 | 1 |
| 596 | What paper provides generalization bounds for self supervised learnin… | broad | no | 0.000 | 0.000 | 0 | 0 |
| 597 | Which paper systematically examed the input mismatch between training… | specific | no | 1.000 | 1.000 | 1 | 1 |

</details>
