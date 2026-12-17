# Group 13: Multi-agent literature-review assistant with KG retrieval

A multi-agent literature-review system (Planner → KG agent → Reader → Writer → Citation checker), a single-agent baseline with the same tools, and a Neo4j knowledge graph of 200,000 computer-science papers from S2ORC. It tests two research questions:

- **RQ1:** at the same budget, does the multi-agent system beat a single agent? Benchmark: ScholarQA-CS2.
- **RQ2:** does the knowledge graph (KG) improve paper finding? Benchmarks: PaperFindingBench, with LitSearch as a secondary check.

This README shows how to reproduce what we built and ran: install, build the knowledge graph, run the evaluations, and compute the reported numbers. [DOCUMENTATION.md](DOCUMENTATION.md) explains how each component works and gives the full results.

## What you need

| | Needed for | Notes |
|---|---|---|
| git, Python 3.11 or newer | everything | we used Python 3.13 |
| NVIDIA GPU (driver ≥ 570), [uv](https://docs.astral.sh/uv/), about 100 GB of disk | building the graph | a rented GPU VM is the practical choice for the full build |
| Docker, about 10 GB of free RAM | serving the graph (Neo4j 5.26) | the machine that runs the evaluations must reach it on port 7687 |
| Hugging Face account that has accepted [allenai/asta-bench](https://huggingface.co/datasets/allenai/asta-bench) | PaperFindingBench, ScholarQA-CS2 | both datasets are gated |
| Any AI model (API/Local) | backbone model, ScholarQA-CS2 scorer | We used `google_genai:gemini-3.5-flash-lite` |
| OpenAI key | PaperFindingBench scorer | AstaBench grades with `openai/gpt-4o-2024-11-20` |
| Cloudflare Workers AI token, Cohere key | the Reader (ScholarQA-CS2 runs only) | embeddings and reranking |
| Semantic Scholar key | optional | without one, the shared rate limit returns 429s often |

## 1. Install

```bash
git clone https://github.com/atharvapatil301/Literature-Review-Agent.git
cd Literature-Review-Agent
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,google,reader,kg,bench]"
python -m pytest            # 279 tests, offline, a few seconds
```

The extras: `google` is the backbone provider, `reader` the Reader's retrieval clients, `kg` the Neo4j driver, and `bench` AstaBench 0.5.4 with Inspect 0.3.203.

## 2. Configure `.env`

```bash
cp .env.example .env
```

Fill it in with the settings we used:

```bash
LITREVIEW_MODEL=google_genai:gemini-3.5-flash-lite   # backbone for every agent
LITREVIEW_TEMPERATURE=                                # empty: the provider's default
LITREVIEW_JUDGE_MODEL=                                # empty: the citation judge uses the backbone, at temperature 0
GOOGLE_API_KEY=...          # backbone, and the ScholarQA-CS2 scorer (google/gemini-3.5-flash)
OPENAI_API_KEY=...          # PaperFindingBench scorer
HF_TOKEN=hf_...             # ScholarQA-CS2 rubrics
HF_ACCESS_TOKEN=hf_...      # PaperFindingBench data; can be the same token
CLOUDFLARE_API_TOKEN=...    # Reader embeddings (needs the "Workers AI" permission)
COHERE_API_KEY=...          # Reader reranking
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=...          # the password you give the graph in step 3
S2_API_KEY=                 # optional
ASTA_TOOL_KEY=              # optional; without it PaperFindingBench scoring logs the returned
                            # ids as invalid_corpusids, and the score is unaffected
```

Inspect and the solvers both read `.env` themselves. Never commit it.

Optional settings: `LITREVIEW_S2_MIN_INTERVAL` (default 1.1 s) and `LITREVIEW_S2_RETRIES` (default 3) pace Semantic Scholar, and `LITREVIEW_CACHE_DIR` moves the request cache from `data/cache`.

## 3. Build the knowledge graph

`kg_builder/` is a separate uv project (Python 3.12, torch for CUDA 12.8) with its own environment. Run these commands from that folder. [kg_builder/DOCUMENTATION.md](kg_builder/DOCUMENTATION.md) has step-by-step detail and troubleshooting.

**Install and run a 200-paper trial** on any machine with an NVIDIA GPU and Docker:

```bash
cd kg_builder
uv sync
echo 'NEO4J_PASSWORD=choose-a-password' > .env    # 8+ characters; use the same one in the root .env
echo 'HF_TOKEN=hf_...' >> .env                    # optional; avoids stricter download limits
uv run pytest                                     # offline tests, about 5 s
./preflight.sh                                    # tests, 200-paper build, resume check, import, 6 sanity checks
```

`preflight.sh` ends with `preflight passed` and leaves a trial graph running in the Docker container `kg`.

**Build the full graph** (about 200,000 papers and 340 million words). We built it on a GPU VM and imported it locally:

```bash
# on your machine: copy the code to the VM
rsync -av --exclude .venv --exclude work --exclude out --exclude neo4j --exclude .env ./ vm:kg_builder/

# on the VM, inside tmux
cd kg_builder && uv sync && uv run pytest -m gpu       # check the GPU first
export HF_TOKEN=hf_...
uv run select_papers.py --workers 16                   # downloads and filters the S2ORC shards
uv run extract.py --max-papers 2000 --batch-size 32 --nli-batch-size 256   # pick batch sizes B, N
rm work/extract/part-0000.*
for i in 0 1 2 3; do uv run extract.py --batch-size B --nli-batch-size N --worker $i/4 & done; wait
uv run build_graph.py                                  # writes out/*.csv.gz (23 files)

# back on your machine, in kg_builder/
rsync -avP vm:kg_builder/out/ ./out/
NEO4J_HEAP=4G NEO4J_PAGECACHE=6G ./import.sh           # replaces the trial graph
```

Extraction takes about 5.7 hours as one process on an RTX PRO 6000, less with several `--worker`s. With a single local GPU, run the same four stages without `rsync`; it takes much longer. Shut the VM down afterwards.

**Check the graph.** `import.sh` ends with `graph ready: http://localhost:7474 (user neo4j)`. Then:

```bash
set -a; . ./.env; set +a
docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell -f /work/checks.cypher   # every check: 0
echo 'MATCH (p:Paper) RETURN count(p);' | docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell
```

The graph we evaluated had 200,000 `:Paper` nodes, 11,525,929 nodes and 53,448,759 relationships. A fresh build can differ slightly: the current code also extracts one paper that our build skipped, and the Hugging Face data may have changed. The graph is read-only during the evaluations. `docker stop kg` and `docker start kg` stop and restart it.

## 4. Prepare the LitSearch files

The LitSearch scorer needs the ids of the 64,183-paper LitSearch corpus. The analysis scripts also read the query table. Build both once, from the repository root:

```bash
mkdir -p data
python -c "import pandas as pd; ids = pd.read_parquet('hf://datasets/princeton-nlp/LitSearch/corpus_clean', columns=['corpusid'])['corpusid']; open('data/litsearch_corpus_ids.txt', 'w').write('\n'.join(map(str, ids)) + '\n')"
python -c "import pandas as pd; pd.read_parquet('hf://datasets/princeton-nlp/LitSearch/query/full-00000-of-00001.parquet').to_parquet('data/litsearch_query.parquet')"
```

The first command reads only the `corpusid` column, which takes about a minute. Both commands reproduce our files byte for byte. `data/` is gitignored.

## 5. Check the harness (optional, free)

These smoke tests return a fixed answer and call no backbone. They check that each task loads and that its scorer runs with your keys.

```bash
inspect eval astabench/paper_finder_validation -T with_search_tools=false \
  --solver scripts/bench_smoke.py@fixed_pfb -S paper_id=204960716 \
  --sample-id specific_7 --model mockllm/model          # expect adjusted_f1_micro_avg 1.000

inspect eval astabench/sqa -T split=dev -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver scripts/bench_smoke.py@fixed_sqa --limit 1 --model mockllm/model
```

## 6. Run the evaluations

These are the commands and settings of our test runs. Every run is one pass over the full test split. Neo4j must be running for the KG arms.

- `--model mockllm/model` is a placeholder that Inspect requires. The solvers call the backbone from `.env` themselves, and each scorer sets its own judge model.
- `--max-samples 1` keeps one sample in flight, because one Semantic Scholar client is shared per eval.
- Run the arms one after another on the same `data/cache`. Successful Semantic Scholar and arXiv responses are cached in `data/cache/http`, and the Planner's output per query in `data/cache/plans`. So the second arm gets the same sub-questions and the same response to any identical request. We ran the non-KG arm first for RQ2, and `multi_kg` before `single_kg` for RQ1. Delete `data/cache` to start from nothing.

**RQ2: PaperFindingBench test** (267 queries; 67–97 min per arm):

```bash
for kg in false true; do
  inspect eval astabench/paper_finder_test -T with_search_tools=false \
    --solver src/litreview/pipeline/bench.py@find_papers -S use_kg=$kg -S depth=30 \
    --model mockllm/model --max-samples 1 --log-dir logs/pfb-test
done
```

**RQ2 secondary: LitSearch** (597 queries; 58–90 min per arm):

```bash
for kg in false true; do
  inspect eval src/litreview/pipeline/litsearch.py@litsearch \
    --solver src/litreview/pipeline/bench.py@find_papers -S use_kg=$kg \
    --model mockllm/model --max-samples 1 --log-dir logs/litsearch-test
done
```

**RQ1: ScholarQA-CS2 test** (100 questions; about 95 min per arm). Pin the scorer model: the task's default judge returns 404 and Inspect keeps retrying it instead of failing.

```bash
inspect eval astabench/sqa -T split=test -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver src/litreview/pipeline/bench.py@answer -S variant=multi_kg \
  --model mockllm/model --max-samples 1 --log-dir logs/sqa-test

inspect eval astabench/sqa -T split=test -T with_search_tools=false \
  -T scorer_model=google/gemini-3.5-flash \
  --solver src/litreview/pipeline/bench.py@answer -S variant=single_kg -S recursion_limit=50 \
  --model mockllm/model --max-samples 1 --log-dir logs/sqa-test
```

`answer` also accepts `-S variant=multi_nokg` and `single_nokg`. We did not run those on test. Development runs use the same commands with `astabench/paper_finder_validation` (66 queries) or `-T split=dev` (100 questions).

## 7. Compute the numbers

The analysis scripts read the `.eval` logs. Replace `<...>` with the log file names from step 6.

```bash
python scripts/bench_summary.py logs/pfb-test/*.eval     # metrics, sample errors, failed requests, cache hits

# paired bootstrap of --kg minus --nokg (10,000 resamples over queries, seed 0)
python scripts/bench_bootstrap.py --kg logs/pfb-test/<kg>.eval --nokg logs/pfb-test/<nokg>.eval
python scripts/bench_bootstrap.py --kg logs/litsearch-test/<kg>.eval --nokg logs/litsearch-test/<nokg>.eval
python scripts/bench_bootstrap.py --kg logs/sqa-test/<single_kg>.eval --nokg logs/sqa-test/<multi_kg>.eval

# every reported number, including KG coverage (needs Neo4j and the PaperFindingBench test file)
PFB_JSON=$(python -c "from dotenv import load_dotenv; load_dotenv(); from huggingface_hub import hf_hub_download; print(hf_hub_download('allenai/asta-bench', 'tasks/paper_finder_bench/test_2025_05.json', repo_type='dataset'))")
python scripts/paper_numbers.py \
  --pfb-kg logs/pfb-test/<kg>.eval --pfb-nokg logs/pfb-test/<nokg>.eval \
  --ls-kg logs/litsearch-test/<kg>.eval --ls-nokg logs/litsearch-test/<nokg>.eval \
  --pfb-json "$PFB_JSON" \
  --sqa-multi logs/sqa-test/<multi_kg>.eval --sqa-single logs/sqa-test/<single_kg>.eval
```

`python scripts/bench_coverage.py --pfb-json "$PFB_JSON"` reports how many gold papers are in the graph.

**Our results**, for comparison:

| | Arms | Primary metric | Difference, 95% CI |
|---|---|---|---|
| RQ1, ScholarQA-CS2 test | `single_kg` vs `multi_kg` | `global_avg` 0.793 vs 0.783 | +0.010 [−0.027, +0.047] |
| RQ2, PaperFindingBench test | `multi_kg` vs `multi_nokg` | `adjusted_f1_micro_avg` 0.0574 vs 0.0545 | +0.0029 [−0.0043, +0.0097] |
| RQ2, LitSearch | `multi_kg` vs `multi_nokg` | recall@20 0.312 vs 0.296 | +0.0157 [−0.0157, +0.0469] |

Neither research question is supported. The single agent used 3.6× the tokens of the multi-agent pipeline (84,911 vs 23,421 per question). See DOCUMENTATION.md, section 6.5, for the per-type results and costs.

**Why your numbers will differ somewhat:**

- The backbone runs at the provider's default temperature, and each task ran once, so answers vary from run to run.
- Semantic Scholar and arXiv are queried live. Our request cache is not in the repository, so you see the APIs as they are on the day you run.
- The graph can differ slightly (step 3), and hosted models can change or be retired.

## Repository layout

```
src/litreview/
    schemas.py, state.py, llm.py   shared data contracts, pipeline state, model factory
    planner/      Planner: splits the query into at most 3 sub-questions
    kg/           KG agent: KG search with a Semantic Scholar/arXiv fallback (use_kg=False: API only)
    reader/       Reader: evidence passages per sub-question (see its README)
    writer/       Writer: cited answer, one revision
    checker/      Citation checker (see its README)
    single/       single ReAct agent for the RQ1 single-agent arms (see its README)
    pipeline/     multi-agent graph, date filter, caches, Inspect solvers, LitSearch task
tests/            offline tests, one folder per component
scripts/          try_*: run one component by hand; bench_*, paper_numbers: evaluation and analysis
kg_builder/       offline S2ORC -> Neo4j graph builder (separate uv project)
```

## Development

- Run `python -m pytest` before every pull request, plus `cd kg_builder && uv run pytest` if you changed the builder. Tests need no keys, network or GPU.
- Never push to `main`: work on a branch and get one review. A change to `schemas.py` or `state.py` needs a review from everyone it affects.
- Keep keys in `.env` and data in `data/`; both are gitignored.
