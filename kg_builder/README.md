# kg-builder

Builds a Neo4j knowledge graph of about 200,000 computer-science papers from S2ORC, using only pretrained
models (no fine-tuning):

- **Entities** (Method, Task, Dataset, Metric, Model) and the relations between them come from GLiNER-relex.
- **Claims** (contribution, finding, limitation, future work) come from cue phrases checked by a MiniLM NLI
  cross-encoder.
- **Entity merging** and **research themes** use MiniLM sentence embeddings.
- **Citations and authors** come from the dataset's own fields; no external metadata is fetched.

## Pipeline

```
HF shards ─► select_papers.py ─► work/papers/ ─► extract.py ─► work/extract/ ─► build_graph.py ─► out/*.csv.gz ─► import.sh ─► Neo4j
             CPU, network        1 row/paper     GPU           part-NNNN.*      GPU (MiniLM)       23 files
```

| Script | What it does |
|---|---|
| `select_papers.py` | Keeps English papers with a DBLP or ACL id and an abstract, and builds a cleaned text (abstract + typed sections, ≤ 16,000 chars). The only step that touches the network. Resumable per shard. |
| `extract.py` | Splits each paper into ≤ 300-word chunks, runs GLiNER-relex, filters entities and relations, finds claims. Writes parts of 2,000 papers; the `.done` marker comes last, so a crash costs at most one part. |
| `build_graph.py` | Merges entity names, resolves citations (DOI, then arXiv, then title), computes bibliographic coupling, two-level themes, co-mentions and claim → entity links, validates everything, and writes 23 CSVs (8 node, 15 relationship). |
| `import.sh` | `neo4j-admin` bulk import with zero tolerated bad rows into Docker `neo4j:5.26`, then constraints and full-text indexes. |
| `preflight.sh` | Tests, a 200-paper run, a resume check, the import and six sanity checks. Run it before any long run. |

Each stage reads only the previous stage's files, so any stage can be rerun alone, and an interrupted
stage resumes where it stopped.

## Requirements

- Linux with an NVIDIA GPU and driver ≥ 570 (torch 2.11, CUDA 12.8 wheels). Tested on an RTX 3060 (6 GB).
- [uv](https://docs.astral.sh/uv/); it installs Python 3.12 itself.
- Docker, for Neo4j.
- About 100 GB of free disk for the full run (raw shards are deleted after reading).

## Setup

```bash
uv sync
printf 'HF_TOKEN=hf_...\nNEO4J_PASSWORD=change-me-8+chars\n' > .env   # then edit the values
```

`.env` is gitignored. Never commit it. `import.sh` and `preflight.sh` read it themselves; for the Python
scripts use `uv run --env-file .env ...` (only `select_papers.py` needs `HF_TOKEN`).

## Run locally

```bash
./preflight.sh        # the whole gate on 200 papers, about 3 minutes
```

Or step by step:

```bash
uv run --env-file .env select_papers.py --max-shards 3 --max-papers 200
uv run extract.py --max-papers 200     # --sample 20 prints results and writes nothing (for tuning)
uv run build_graph.py --max-papers 200
./import.sh                            # then open http://localhost:7474 (user neo4j)
```

## Full run on a GPU VM

1. Copy the code: `rsync -av --exclude .venv --exclude work --exclude out --exclude neo4j --exclude .env --exclude .specs --exclude scratch ./ vm:kg_builder/`
2. On the VM: `uv sync`, then `uv run pytest -m gpu` (checks the GPU works before you spend hours).
3. `export HF_TOKEN=...`, start `tmux`, run `uv run select_papers.py --workers 16`.
4. Pick batch sizes on 2,000 papers: `uv run extract.py --max-papers 2000 --batch-size 32 --nli-batch-size 256`,
   delete `work/extract/part-0000.*` between tries, and keep the fastest pair that does not run out of memory.
5. Run the extract as several processes sharing the GPU (GLiNER's own Python preprocessing is single-threaded,
   so one process cannot keep a big GPU busy), then build:
   `for i in 0 1 2 3; do uv run extract.py --batch-size B --nli-batch-size N --worker $i/4 & done; wait`, then
   `uv run build_graph.py`.
6. On your machine: `rsync -avP vm:kg_builder/out/ ./out/`, then `NEO4J_HEAP=4G NEO4J_PAGECACHE=6G ./import.sh`.
7. **Shut the VM down.**

Measured extraction speed: about 4,600 words/s on the RTX 3060 and about 16,500 words/s per process on the
RTX PRO 6000 (the same for batch sizes 32–128). The full run is about 340M words: about 5.7 hours with one
process, less with several `--worker`s.

## The graph

| Node | Key | Properties |
|---|---|---|
| `:Work:Paper` | `work_id` = `s2:<corpus_id>` | title, abstract, doi, arxiv_id, acl_id |
| `:Work:ExternalWork` | `work_id` = `doi:…`, `arxiv:…` or `t:<hash>` | title, doi, arxiv_id |
| `:Author` | `author_id` = `a:<normalized name>` | name |
| `:Section` | `section_id` = `s2:<cid>#s<i>` | section_type, heading |
| `:Chunk` | `chunk_id` = `s2:<cid>#c<i>` | text, start, end |
| `:Entity:<Method\|Task\|Dataset\|Metric\|Model>` | `entity_id` = `e:<normalized name>` | name, aliases, df |
| `:Claim` | `claim_id` = `s2:<cid>#k<i>` | text, type, score |
| `:Theme` | `theme_id` = `th0:<n>` (coarse) or `th1:<n>` (fine) | label, level, size |

Relationships: `CITES {method}`, `AUTHORED {position}`, `COUPLED {weight, shared}`, `HAS_SECTION`,
`HAS_CHUNK`, `NEXT_CHUNK`, `MENTIONED_IN {score, quote, start, end}`, `MENTIONS`,
`USED_FOR | EVALUATED_ON | COMPARED_WITH | TRAINED_ON | PART_OF | SUBCLASS_OF {score, paper_id, chunk_id, quote}`,
`CO_MENTIONED {count}`, `MAKES`, `EVIDENCED_BY`, `ABOUT`, `IN_THEME`, `PARENT_OF`.
Full-text indexes: `paper_ft` (title, abstract), `chunk_ft` (text), `entity_ft` (name, aliases).

```cypher
// what is evaluated on which dataset, strongest first, with the sentence it came from
MATCH (m:Entity)-[r:EVALUATED_ON]->(d:Dataset) RETURN m.name, d.name, r.quote ORDER BY r.score DESC LIMIT 10;
// papers about a topic
CALL db.index.fulltext.queryNodes('paper_ft', 'speech separation') YIELD node RETURN node.title LIMIT 10;
```

## Configuration

Everything tunable lives in `config.py`: thresholds (`ENT_THRESHOLD`, `REL_THRESHOLD`, `CLAIM_THRESHOLD`,
`MERGE_THRESHOLD`), `STOPLIST` and `ENTITY_DROP` (entity filters), `CUES` and `HYPOTHESES` (claims),
`SECTION_RULES`, model IDs, paths, `N_PAPERS` and `PART_SIZE`. Tune with `uv run extract.py --sample 20`.
After changing anything that affects extraction, delete `work/extract/` so the parts are rebuilt.

## Tests

- `uv run pytest`: about 280 unit, contract and source-scan tests; no GPU or network; about 5 seconds.
- `uv run pytest -m gpu`: golden tests against the real models.
- `tests/test_preflight_faults.sh`: proves `preflight.sh` fails on three injected faults. Slow, run by hand;
  it removes the `kg` container, so run `./import.sh` afterwards.

## Limitations

- Extraction is zero-shot, so entities, relations and theme labels are noisy; expect generic or wrongly typed
  entities that the stoplist does not catch.
- An abbreviation and its long form ("LDA" and "Latent Dirichlet Allocation (LDA)") stay separate entities.
- References carry no paper ids; only about 3% have a DOI and 6.5% an arXiv id, so many citations are matched
  by title or end at an `ExternalWork`.
- S2ORC has no field-of-study column; "computer science" means a DBLP or ACL id.

## Data and models

- Data: [AlgorithmicResearchGroup/s2orc_full](https://huggingface.co/datasets/AlgorithmicResearchGroup/s2orc_full)
- Models: [knowledgator/gliner-relex-large-v1.0](https://huggingface.co/knowledgator/gliner-relex-large-v1.0),
  [cross-encoder/nli-MiniLM2-L6-H768](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768),
  [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Check each dataset and model card for its licence before publishing the graph or the CSVs.
