# Reader

Takes the candidate papers from the Graph agent (or Search agent), removes duplicates, pulls the passages that answer each sub-question, and re-ranks the papers against the main query. Its output is the `evidence` list the Writer cites from.

```
dedup -> retrieve -> judge --(a sub-question is insufficient, rounds left)--> retrieve (stronger)
                       |
                       +--(all sufficient, or out of rounds)--> rank -> END
```

| Step | What it does |
|---|---|
| `dedup` | The Graph agent returns one `CandidatePaper` per (paper, sub-question), so a paper found for two sub-questions arrives twice. Keeps one copy (highest score) and every `sq_id` it came with. |
| `retrieve` | For each pending sub-question, calls `get_evidence(sub-question, papers retrieved for it)`. On a retry ("stronger search") it adds the judge's rewrites as extra queries and doubles the rerank pool. Keeps at most `k` passages per sub-question. |
| `judge` | One LLM call, the sufficiency check: drops off-topic passages and marks each sub-question sufficient or not, with up to 3 rewrites if not. With `llm=None` this step is skipped. |
| `rank` | Re-ranks the deduplicated papers against the **main query** by fusing (RRF) two rankings: (1) best passage score, (2) title + abstract score. Emits `EvidenceSpan`s in paper-rank order. |

Defaults: `k=5` passages per sub-question, rerank pool 20, `MAX_ROUNDS=2` (one first search plus one stronger search).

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

Each query (the sub-question plus any rewrites) contributes one dense and one BM25 list. RRF fuses the lists by rank only, so cosine and BM25 scores are never mixed. The `strategy` argument (`lexical`, `dense`, `hybrid`, `hybrid+rerank`) switches parts off for ablations.

## Contracts (in `schemas.py` / `state.py`)

- **In:** `CandidatePaper` (**proposal**: agree with the Search and Graph agent owners): `corpus_id, title, abstract, sq_id, score, source, edge_path, sections[heading, text, start, end]`. The node reads `ranked_candidates` (KG condition), falling back to `candidates`.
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
```

**Data** (`tests/reader/fixtures/`):

- `papers.json` holds 10 real papers: ReAct, Toolformer, Reflexion, Generative Agents, Voyager, MetaGPT, MemGPT, Lost in the Middle, CRAG and Adaptive-RAG. They are in the `CandidatePaper` shape with S2ORC corpus IDs, built from the arXiv PDFs by `scripts/build_reader_fixtures.py`. References and appendices are dropped.
- `evalset.json` holds 5 research queries. Each has sub-questions and a per-sub-question candidate list, the way the Graph agent will hand them over. Every query contains cross-sub-question duplicates and an off-topic distractor paper.

**Metrics**, in the style of DADA2's `evaluate.py`: an LLM judge (`LITREVIEW_JUDGE_MODEL`, falling back to `LITREVIEW_MODEL`) labels every returned span as `relevant`, `partial` or `irrelevant` **to the main query**. Only returned spans are judged, so there is no recall.

| Metric | Meaning |
|---|---|
| `P` | share of returned spans labelled relevant |
| `P_soft` | share labelled relevant or partial |
| `MRR` | 1 / rank of the first relevant span, in the order the Writer receives them |
| `pP@3` | of the top-3 ranked papers, share with at least one relevant span |
| `pMRR` | 1 / rank of the first paper with a relevant span |
| `tok/q`, `tools/q`, `s/q` | cost per query |

The rows form a ladder: `lexical`, `dense`, `hybrid`, `hybrid+rerank`, then `agent` (hybrid+rerank plus the sufficiency loop). Each row adds one thing, so a change in a column has one cause. Judge labels and embeddings are cached in `data/reader_eval/` (git-ignored), and `results.json` there lists every span with its label and the judge's reason. Read some of these before trusting the averages.

## Tests

`python -m pytest tests/reader`: offline, with fake embedder, reranker and LLMs (`tests/reader/fakes.py`).
