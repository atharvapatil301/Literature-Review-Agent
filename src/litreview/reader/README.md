# Reader

Takes the ranked candidate papers from the KG agent, pulls the passages that answer each sub-question, and re-ranks the papers against the main query. Its output is the `evidence` list the Writer cites from.

```
dedup -> retrieve -> judge --(a sub-question is insufficient, rounds left)--> retrieve (stronger)
                       |
                       +--(all sufficient, or out of rounds)--> rank -> END
```

| Step | What it does |
|---|---|
| `dedup` | Indexes the KG agent's candidates by `corpus_id`, with the sub-questions each one serves (`sq_ids`). The KG agent already sends one record per paper; a repeated record would still be merged. |
| `retrieve` | For each pending sub-question, calls `get_evidence(sub-question, papers retrieved for it)`. On a retry ("stronger search") it adds the judge's rewrites as extra queries and doubles the rerank pool. Keeps the best `k` passages per sub-question, at most 3 from any one paper (`MAX_PER_PAPER`), so one long paper cannot crowd out the others. A cap of 2 was tried first, but with only 3–4 candidates per sub-question it forced weak or off-topic papers into the 5 slots. |
| `judge` | One LLM call, the sufficiency check: drops off-topic passages and marks each sub-question sufficient or not, with up to 3 rewrites if not. With `llm=None` this step is skipped. |
| `rank` | Re-ranks the candidate papers against the **main query** by fusing (RRF) two rankings: (1) best passage score, (2) title + abstract score. Emits `EvidenceSpan`s in paper-rank order. |

Defaults: `k=5` passages per sub-question with at most 3 per paper, rerank pool 20, and `MAX_ROUNDS=2` (one first search plus one stronger search). The Planner is expected to send at most 3 sub-questions.

## The `get_evidence` tool

```python
get_evidence(query, papers, *, k=5, pool=20, strategy="hybrid+rerank", extra_queries=()) -> list[Passage]
```

`papers` are `CandidatePaper`s carrying full text. Each section is cut into passages of about 1,000 characters at sentence ends, overlapping by about 150. Each `Passage` has `corpus_id, title, section, text, offsets, score`. The offsets point into the paper's body text (its sections joined by `"\n\n"`).

The retrieval recipe is the one from DADA2:

```
dense (Cloudflare qwen3-embedding-0.6b) -+
                                         +-> RRF -> top `pool` -> Cohere rerank-v3.5 (original query) -> top k
lexical (BM25)                          -+
```

Each query (the sub-question plus any rewrites) contributes one dense and one BM25 list. RRF fuses the lists by rank only, so cosine and BM25 scores are never mixed. Before reranking, the pool is made **fair**: each paper first gets an equal share of the `pool` slots, then the best remaining passages fill the rest (`fair_pool`). Without this, a long paper filled the whole pool. For example, Generative Agents (120 passages) took all 20 slots for a memory sub-question, so MemGPT never reached the reranker. The `strategy` argument (`lexical`, `dense`, `hybrid`, `hybrid+rerank`) switches parts off for ablations.

## Contracts (in `schemas.py` / `state.py`)

- **In:** `candidates: list[CandidatePaper]` from the KG agent, agreed with its owner: `corpus_id, title, abstract, sq_ids, score, paths, sections[heading, text, start, end]`. KG papers carry full text, rebuilt from the KG's chunks with offsets in the KG's coordinates. Papers found only through Semantic Scholar have no sections, and the Reader uses their abstract as one passage.
- **Out:** `evidence: list[EvidenceSpan]`, with `sq_id` and `title` set on every span as the Writer requires. Also `read_papers: list[RankedPaper]` (new key) and `budget_used`: tokens from the sufficiency check; tool calls = `get_evidence` calls + 1 abstract rerank.
- With no sub-questions, every paper serves the whole query as `SQ0`, the Writer's fallback.

```python
from litreview.llm import get_chat_model
from litreview.reader import build_reader_graph, make_reader_node

reader_node = make_reader_node(build_reader_graph(get_chat_model()))
```

## Setup

`pip install -e ".[dev,reader]"`, then in `.env`: `CLOUDFLARE_API_TOKEN` (Workers AI permission), `COHERE_API_KEY`, and `LITREVIEW_MODEL` for the sufficiency check.

## Evaluation

```
python scripts/eval_reader.py            # live: all readers, models from .env
python scripts/eval_reader.py fake       # offline smoke test (scores mean nothing)
python scripts/eval_reader.py --readers agent --agent-strategy lexical,hybrid   # agent on other retrieval
```

`--agent-strategy` runs the agent loop on any retrieval strategy. Each strategy gets its own row, e.g. `agent[lexical]`; plain `agent` means the agent on `hybrid+rerank`. `results.json` is saved after every query and merged by row name. A crash (e.g. a free-tier quota error) keeps the finished queries, and rerunning some rows replaces only those rows.

**Data** (`tests/reader/fixtures/`):

- `papers.json` holds 10 real papers: ReAct, Toolformer, Reflexion, Generative Agents, Voyager, MetaGPT, MemGPT, Lost in the Middle, CRAG and Adaptive-RAG. They are in the `CandidatePaper` shape with S2ORC corpus IDs, built from the arXiv PDFs by `scripts/build_reader_fixtures.py`. References and appendices are dropped.
- `evalset.json` holds 5 research queries. Each has sub-questions and a ranked candidate list in the KG agent's output shape (one record per paper with `sq_ids`, `score` and `paths`). Every query has papers that serve several sub-questions and an off-topic distractor paper.

**Metrics**, in the style of DADA2's `evaluate.py`: an LLM judge (`LITREVIEW_JUDGE_MODEL`, falling back to `LITREVIEW_MODEL`) labels every returned span as `relevant`, `partial` or `irrelevant` **to the main query**. Only returned spans are judged, so there is no recall.

| Metric | Meaning |
|---|---|
| `P` | share of returned spans labelled relevant |
| `P_soft` | share labelled relevant or partial |
| `MRR` | 1 / rank of the first relevant span, in the order the Writer receives them |
| `pP@3` | of the top-3 ranked papers, share with at least one relevant span |
| `pMRR` | 1 / rank of the first paper with a relevant span |
| `tok/q`, `tools/q`, `s/q` | cost per query |
| `retry/q` | sub-questions the agent searched again per query (each one is an extra `get_evidence` call, and an extra Cohere call under `hybrid+rerank`); 0 without the agent loop |

The rows form a ladder: `lexical`, `dense`, `hybrid`, `hybrid+rerank`, then `agent` (hybrid+rerank plus the sufficiency loop). Each row adds one thing, so a change in a column has one cause. Judge labels and embeddings are cached in `data/reader_eval/` (git-ignored), and `results.json` there lists every span with its label and the judge's reason. Read some of these before trusting the averages.

## Tests

`python -m pytest tests/reader`: offline, with fake embedder, reranker and LLMs (`tests/reader/fakes.py`).
