# kg_builder documentation

kg_builder turns research papers into a knowledge graph you can query. Part 1 takes you from a fresh machine to a running graph, step by step, and assumes no prior knowledge of the project. Part 2 explains how the code works and how to change it. For how the rest of the Literature-Review-Agent uses the finished graph, see section 6.3 of `../DOCUMENTATION.md`.

---

## Contents

**Part 1: Run it**

1. [What it does](#1-what-it-does)
2. [What you need](#2-what-you-need)
3. [Install](#3-install)
4. [First run: 200 papers](#4-first-run-200-papers)
5. [Explore the graph](#5-explore-the-graph)
6. [Everyday tasks](#6-everyday-tasks)
7. [Full run on a GPU VM](#7-full-run-on-a-gpu-vm)

**Part 2: How it works**

8. [Architecture](#8-architecture)
9. [Stage 1: select papers](#9-stage-1-select_paperspy)
10. [Stage 2: extract](#10-stage-2-extractpy)
11. [Stage 3: build the graph](#11-stage-3-build_graphpy)
12. [Stage 4: import into Neo4j](#12-stage-4-importsh-and-schemacypher)
13. [IDs](#13-ids)
14. [Configuration](#14-configuration-configpy)
15. [Tests and the preflight gate](#15-tests-and-the-preflight-gate)
16. [Making common changes](#16-making-common-changes)
17. [Troubleshooting](#17-troubleshooting)

---

# Part 1: Run it

## 1. What it does

kg_builder downloads computer-science papers from S2ORC, a large public collection of research papers hosted on Hugging Face. It reads them with pretrained language models and loads the result into Neo4j, a graph database you can query from a browser or from Python.

The graph contains:

- papers, their authors and the works they cite,
- concepts the papers name (methods, tasks, datasets, metrics and models) and how they relate, for example "BERT is evaluated on SQuAD",
- claims the papers make (contributions, findings, limitations, future work), each linked to the passage it came from,
- research themes that group similar papers.

A full build covers about 200,000 papers and takes several hours on a large GPU. A first trial with 200 papers takes a few minutes (section 4).

**How the rest of the project uses it.** The literature-review agents need a graph of papers and concepts (RQ2 in the root documentation). kg_builder builds it once, offline; the graph is then frozen and served by Neo4j. The Graph agent in `src/litreview/kg/` reads it over Bolt (Neo4j's network protocol, port 7687) and never imports this code, because this code pulls in torch and GPU models. The paper ID connects the two: a `:Paper` node's `work_id` is `s2:<corpus_id>`, and `<corpus_id>` is the S2ORC corpus id that PaperFindingBench and `EvidenceSpan.corpus_id` use.

---

## 2. What you need

| | Trial run (200 papers) | Full run (about 200,000 papers) |
|---|---|---|
| Operating system | Linux, x86-64 | Linux, x86-64 |
| GPU | NVIDIA, 6 GB of memory or more, driver 570 or newer | the same; a large GPU, for example on a rented cloud VM, makes it much faster |
| Free disk | about 15 GB | about 100 GB |
| Memory for Neo4j | about 1.5 GB (the defaults) | about 10 GB |
| Time | a few minutes, after the first downloads | several hours |

**The GPU is required.** `extract.py` runs its models on CUDA and has no CPU mode. Without an NVIDIA GPU, use a cloud VM (section 7). It has been tested on an RTX 3060 laptop GPU (6 GB) and an RTX PRO 6000, on Linux only.

**Where the 15 GB goes:** the Python environment, mostly torch and the CUDA libraries (7 GB, in `.venv`); the three models (2.3 GB, in `~/.cache/huggingface`); the Neo4j Docker image (0.9 GB); three paper shards (0.5 GB, deleted after reading); and the trial graph (about 0.6 GB, in `neo4j/`).

**Software:**

- **git**, to get the code.
- **uv**, which installs the right Python (3.12) and every library. You don't need to install Python yourself.
- **Docker Engine**, to run Neo4j. Your user must be able to run `docker` without `sudo`.
- **rsync** and **tmux**, only for the full run on a VM.

**Accounts:** none are required, because the dataset and the models are public. A Hugging Face access token is optional. Without one, Hugging Face limits downloads more strictly, which matters for the full run.

---

## 3. Install

You do this once per machine.

**Step 1. Check the GPU driver.**

```bash
nvidia-smi
```

The table it prints shows "Driver Version" at the top; it must be 570 or newer. If the command is not found, install the NVIDIA driver for your Linux distribution first.

**Step 2. Install uv.**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Open a new terminal, then check that `uv --version` prints a version.

**Step 3. Install Docker and let your user run it.** Install Docker Engine by following https://docs.docker.com/engine/install/ for your distribution. Then add yourself to the `docker` group:

```bash
sudo usermod -aG docker $USER
```

Log out and back in, then check that `docker run --rm hello-world` prints "Hello from Docker!".

**Step 4. Get the code.** kg_builder is a folder inside the Literature-Review-Agent repository:

```bash
git clone <repo-url>
cd <repo-folder>/kg_builder
```

Replace `<repo-url>` with the repository's address (on its GitHub page, under the green "Code" button) and `<repo-folder>` with the folder that `git clone` creates. Run every command in this document from this `kg_builder` folder.

**Step 5. Install the Python environment.**

```bash
uv sync
```

This downloads Python 3.12, torch for CUDA 12.8 and the other libraries into `kg_builder/.venv`. It is separate from the repository's main `.venv`. If another virtual environment is active in your terminal, run `deactivate` first.

**Step 6. Create the settings file `.env`.** It holds your Neo4j password and, optionally, your Hugging Face token. Git ignores it, so it is never committed.

```bash
echo 'NEO4J_PASSWORD=choose-a-password' > .env
```

Replace `choose-a-password` with a password of at least 8 characters. You log in to Neo4j with it. Choose it now: Neo4j keeps the password it was created with, so changing it later means rebuilding the database (section 17).

If you have a Hugging Face token (create one at https://huggingface.co/settings/tokens, type "Read"), add it too:

```bash
echo 'HF_TOKEN=hf_...' >> .env
```

**Step 7. Check that everything works.**

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This must print `True` and your GPU's name. Then run the tests, which need no GPU or network and take a few seconds:

```bash
uv run pytest
```

The last line should say about 300 passed and none failed. Optionally, `uv run pytest -m gpu` runs 3 more tests against the real models; the first time, it downloads them (about 2.3 GB).

---

## 4. First run: 200 papers

### The quick way: one command

```bash
./preflight.sh
```

This runs the tests, builds a graph of 200 papers, checks that rerunning the first two stages changes nothing, imports the graph into Neo4j and runs six sanity checks on it. The first time, it also downloads three paper shards (about 0.5 GB, deleted after reading) and the models (about 2.3 GB). After that it takes about 3 minutes.

It ends with `preflight passed` and leaves Neo4j running; go on to section 5. If a step fails, it prints `preflight FAILED at stage: <stage>` under the error; see section 17.

`preflight.sh` and `import.sh` replace any graph in `neo4j/` and remove any Docker container named `kg`.

### Step by step

To see what each stage does, run the four stages yourself instead. Each prints a summary line when it finishes.

1. **Select papers.** Downloads 3 shards (files) of S2ORC, keeps the computer-science papers in English, and writes them to `work/papers/`:

   ```bash
   uv run --env-file .env select_papers.py --max-shards 3 --max-papers 200
   ```

   It ends with `processed 3, skipped 0, failed 0, papers N`. N can be above 200; the next stages take only the first 200. If it says `only N papers qualify (wanted 200)`, raise `--max-shards`.

2. **Extract.** Loads the models onto the GPU (downloading them the first time), splits each paper into passages, and finds concepts, relations between them, and claims. It writes `work/extract/`:

   ```bash
   uv run extract.py --max-papers 200
   ```

   It ends with `200 papers, worker 0/1: parts processed 1, skipped 0, failed papers/chunks 0`.

3. **Build the graph.** Merges duplicate concepts, links citations, groups papers into themes, checks everything, and writes the import files to `out/`:

   ```bash
   uv run build_graph.py --max-papers 200
   ```

   It ends with `processed 200 papers from 1 parts, skipped 0 without chunks, failed 0; wrote .../out/*.csv.gz`.

4. **Import into Neo4j.** Loads `out/` into a fresh Neo4j database and starts it in Docker as the container `kg`:

   ```bash
   ./import.sh
   ```

   It ends with `graph ready: http://localhost:7474 (user neo4j)`.

Rerunning a stage is safe. Select and extract skip the work they have already done; build and import start over.

---

## 5. Explore the graph

### In the browser

1. Open http://localhost:7474.
2. Log in with the user name `neo4j` and your `NEO4J_PASSWORD`. Leave the connection URL as it is.
3. Type a query (written in Cypher, Neo4j's query language) in the box at the top, and click the run button.

Queries to start with:

- What the graph holds, by node type:

  ```cypher
  MATCH (n) RETURN labels(n) AS labels, count(*) AS n ORDER BY n DESC;
  ```

- Papers that match keywords in their title or abstract:

  ```cypher
  CALL db.index.fulltext.queryNodes('paper_ft', 'graph neural network') YIELD node, score
  RETURN node.work_id AS id, node.title AS title, score LIMIT 10;
  ```

- The concepts each paper mentions:

  ```cypher
  MATCH (e:Entity)-[:MENTIONED_IN]->(p:Paper)
  RETURN p.title AS paper, collect(e.name)[..8] AS concepts LIMIT 5;
  ```

- What each paper cites, and how the reference was matched (by DOI, arXiv id or title):

  ```cypher
  MATCH (p:Paper)-[c:CITES]->(w:Work)
  RETURN p.title AS citing, w.title AS cited, c.method AS matched_by LIMIT 10;
  ```

- Which method is evaluated on which dataset, with the sentence it came from:

  ```cypher
  MATCH (m:Entity)-[r:EVALUATED_ON]->(d:Dataset)
  RETURN m.name, d.name, r.quote ORDER BY r.score DESC LIMIT 10;
  ```

- The coarse research themes, largest first:

  ```cypher
  MATCH (t:Theme {level: 0}) RETURN t.label, t.size ORDER BY t.size DESC;
  ```

Every node and relationship type, with its properties, is listed under "The graph" in `README.md`; the ID formats are in section 13.

### From a terminal

```bash
set -a; . ./.env; set +a
docker exec -it -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell
```

The first line loads `.env` into your shell. The second opens a Cypher prompt inside the container, passing the password as an environment variable so it doesn't show up in the process list. End each query with `;`, and type `:exit` to leave.

To rerun the six sanity checks, each of which should report 0 violations:

```bash
docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD kg cypher-shell -f /work/checks.cypher
```

### From Python

Save this as `query.py`:

```python
import os
from neo4j import GraphDatabase

with GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", os.environ["NEO4J_PASSWORD"])) as driver:
    records, _, _ = driver.execute_query(
        "CALL db.index.fulltext.queryNodes('paper_ft', $q) YIELD node, score "
        "RETURN node.work_id AS id, node.title AS title, score LIMIT 3",
        q="graph neural network",
    )
    for r in records:
        print(r["id"], r["title"], round(r["score"], 2))
```

Then run it:

```bash
uv run --env-file .env --with neo4j python query.py
```

`--with neo4j` adds the Neo4j driver for this run only; kg_builder itself doesn't depend on it. To get the S2ORC corpus id, remove the `s2:` prefix from a paper ID.

---

## 6. Everyday tasks

| Task | Command |
|---|---|
| Check whether Neo4j is running | `docker inspect -f '{{.State.Status}}' kg` |
| Stop Neo4j (the graph stays in `neo4j/`) | `docker stop kg` |
| Start it again, for example after a reboot | `docker start kg` |
| Show Neo4j's recent log | `docker logs --tail 40 kg` |
| Rebuild after changing `config.py` or the code | delete the output listed in section 14, rerun from that stage, then `./import.sh` |
| Delete everything the pipeline made | `docker rm -f kg && rm -rf work out neo4j` |

The last command keeps the Python environment (`.venv`) and the downloaded models (`~/.cache/huggingface`). Delete those as well to free all the space.

### A bigger run on your own machine

Use the same four stages with a larger `--max-papers`, and keep it the same in every stage:

```bash
uv run --env-file .env select_papers.py --max-papers 2000
uv run extract.py --max-papers 2000
uv run build_graph.py --max-papers 2000
./import.sh
```

Without `--max-shards`, `select_papers.py` downloads shards 8 at a time (about 260 MB each, deleted after reading) until enough papers qualify, and reuses the shards from earlier runs. A paper has about 1,700 words on average, and extraction runs at about 4,600 words per second on an RTX 3060, so 2,000 papers take about 12 minutes to extract.

---

## 7. Full run on a GPU VM

The full graph (200,000 papers, about 340 million words) is best built on a rented cloud VM with a large GPU: extraction takes about 5.7 hours in one process on an RTX PRO 6000, and less with several processes. The usual setup is to build on the VM and import the result on your own machine.

1. **Rent a Linux VM** with an NVIDIA GPU (driver 570 or newer) and about 100 GB of disk. Install uv (section 3, step 2), rsync and tmux on it; Docker isn't needed there. These steps call it `vm`: set that up as an SSH alias in `~/.ssh/config`, or replace `vm` with `user@address`.

2. **Copy the code** from your `kg_builder` folder, leaving out data and secrets:

   ```bash
   rsync -av --exclude .venv --exclude work --exclude out --exclude neo4j --exclude .env --exclude .specs --exclude scratch ./ vm:kg_builder/
   ```

3. **On the VM, install, and check the GPU** before you spend hours:

   ```bash
   cd kg_builder
   uv sync
   uv run pytest -m gpu
   ```

4. **Select the papers inside tmux**, so the run survives a dropped SSH connection. Reattach later with `tmux attach -t kg`. Skip the `export` line if you have no Hugging Face token.

   ```bash
   tmux new -s kg
   export HF_TOKEN=hf_...
   uv run select_papers.py --workers 16
   ```

5. **Pick batch sizes on 2,000 papers.** Run one pair, note the words/s it prints, delete the part, and try the next pair:

   ```bash
   uv run extract.py --max-papers 2000 --batch-size 32 --nli-batch-size 256
   rm work/extract/part-0000.*
   ```

   Keep the fastest pair that doesn't run out of GPU memory. Speed was about the same for batch sizes 32 to 128 on an RTX PRO 6000.

6. **Extract with several processes sharing the GPU**, then build. GLiNER's preprocessing runs on one CPU core, so a single process can't keep a large GPU busy. Replace `B` and `N` with your batch sizes:

   ```bash
   for i in 0 1 2 3; do uv run extract.py --batch-size B --nli-batch-size N --worker $i/4 & done; wait
   uv run build_graph.py
   ```

7. **Copy the import files to your own machine and import them** there, in a `kg_builder` folder set up as in section 3. Neo4j then needs about 10 GB of memory:

   ```bash
   rsync -avP vm:kg_builder/out/ ./out/
   NEO4J_HEAP=4G NEO4J_PAGECACHE=6G ./import.sh
   ```

8. **Shut the VM down**, so you stop paying for it.

---

# Part 2: How it works

## 8. Architecture

```
Hugging Face dataset shards
  |  select_papers.py   CPU, network    keep CS papers in English, build cleaned text
  v
work/papers/<shard>.parquet             contract C1: one row per kept paper
  |  extract.py         GPU             chunks, GLiNER entities and relations, NLI claims
  v
work/extract/part-NNNN.*.parquet        contract C2: four files per part, then part-NNNN.done
  |  build_graph.py     GPU or CPU      merge entities, resolve citations, coupling, themes, co-mentions
  v
work/graph/*.parquet (14 frames)  ->  out/*.csv.gz (23 import files)
  |  import.sh          Docker          neo4j-admin bulk import, then schema.cypher
  v
Neo4j 5.26, container "kg", bolt://localhost:7687
```

### Modules

| File | Role | Imports from this project | Heavy imports |
|---|---|---|---|
| `config.py` | every path, size, threshold, rule and model ID | none | none |
| `textutils.py` | `clean`, `split_sentences`, `chunk_section`, `sentence_at` | config | none |
| `claims.py` | claim cue matching and NLI classification (the model is passed in) | config | none |
| `select_papers.py` | stage 1 | config, textutils | huggingface_hub, py3langid |
| `extract.py` | stage 2; also owns the part-file helpers that stage 3 uses | config, claims, textutils | torch, gliner, sentence-transformers, inside `main()` only |
| `build_graph.py` | stage 3 | config, extract, textutils | sentence-transformers and torch inside `main()` and `st_communities()`, scikit-learn inside `themes()` |
| `import.sh`, `schema.cypher` | stage 4 | | |
| `preflight.sh`, `checks.cypher` | end-to-end gate | | |

Model imports stay inside the functions that need them, so the test suite runs without loading torch.

**Where to start reading.** `build_frames()` in `build_graph.py` calls every graph-building step in order; `extract_part()` in `extract.py` does the same for stage 2. The most connected functions in the code are `resolve_citations()`, `build_frames()`, `split_sentences()`, `graph_files()`, `extract_all()`, `clean()` and `coupling()`.

### Rules every stage follows

- **Reads only the previous stage's files.** Any stage can be rerun on its own.
- **Resumable.** `select_papers.py` skips shards whose output exists. `extract.py` skips parts whose `.done` marker covers the papers it needs. `build_graph.py` and `import.sh` are not incremental; they always rerun whole.
- **Crash-safe writes.** Every output is written under a `.tmp` name and renamed with `os.replace`. In stage 2 the `.done` marker is written last. An interrupted run never leaves a half-written file that looks finished.
- **One definition of "which papers".** `extract.load_table(n)` returns the first n papers in sorted shard order. Stages 2 and 3 both use it, so `--max-papers` selects the same papers in every stage.
- **Offsets are character offsets into the paper's `text`.** `clean()` replaces each control character with one space, so it never shifts an offset. Section, chunk, mention, relation and claim offsets all index the same string.
- **Deterministic.** Inputs are sorted, sorts are stable, k-means uses `random_state=0`, and ties are broken alphabetically. The same input gives the same IDs.
- **Bad data is counted, not fatal.** A malformed paper, or bad model output for one chunk, is skipped and counted, and the first error per shard or part is printed. Each stage ends with a `processed ... skipped ... failed` line, which `preflight.sh` requires.
- **Out-of-memory errors are not caught.** A CUDA OOM stops the run; lower the batch size and rerun. A test enforces this.

---

## 9. Stage 1: `select_papers.py`

Reads the parquet shards of `AlgorithmicResearchGroup/s2orc_full` (columns `READ_COLS`), one shard at a time, and deletes each raw shard after reading it. This is the only stage that uses the network, and the only one that needs `HF_TOKEN`.

**Which papers are kept** (`select_row`):

1. The paper has a DBLP or ACL id (`is_cs`). S2ORC has no field-of-study column, so this is what "computer science" means.
2. It has a non-empty abstract.
3. py3langid labels the abstract as English, and, if the paper has a body, the first 3,000 characters of it too (`BODY_LANG_CHARS`).

**How the text is built** (`build_text`): the abstract first, then each section whose heading maps to a type. Leading numbering ("3.1", "IV.") is stripped, then `SECTION_RULES` is tried in order and the first match wins: introduction, experiment, conclusion, method. Headings over 80 characters (`MAX_HEADING`), figure and table captions (`SECTION_DROP`) and sections with no type are dropped. Sections are joined with two spaces. The text is capped at 16,000 characters (`MAX_CHARS`), cut at the last sentence end before the cap, or hard-cut if there is none.

**Output, contract C1** (`work/papers/<shard>.parquet`, `OUT_SCHEMA`):

| Column | Type | Notes |
|---|---|---|
| `corpus_id` | int64 | S2ORC corpus id |
| `title`, `abstract` | string | as in S2ORC |
| `authors` | list of string | in author order |
| `doi`, `arxiv_id`, `acl_id` | string or null | from `external_ids` |
| `text` | string | cleaned abstract and typed sections |
| `sections` | list of {type, heading, start, end} | character spans into `text` |
| `references` | list of {text, doi} | raw reference strings |

| Flag | Default | Meaning |
|---|---|---|
| `--max-shards N` | all | only the first N shards in sorted order |
| `--max-papers N` | 200,000 (`N_PAPERS`) | stop once N papers qualify; checked after each batch of shards, so it can overshoot, and later stages take only the first N |
| `--workers N` | 8 | shards downloaded and processed in parallel |

Each download is tried 3 times, waiting longer after each failure (rate limits, timeouts, connection resets). A shard that still fails is counted as failed and retried on the next run.

---

## 10. Stage 2: `extract.py`

Splits the papers into parts of 2,000 (`PART_SIZE`) and handles one part at a time (`extract_part`):

1. **Chunks** (`make_chunks`, `textutils.chunk_section`). Each section is split into sentences, and sentences are packed into chunks of at most 300 words (`MAX_WORDS`). A chunk never crosses a section boundary. A single sentence over 300 words is hard-split at word boundaries. The sentence splitter also handles S2ORC's missing spaces at former line breaks ("distances.Current") and skips common abbreviations ("e.g.", "et al.", "Fig.").
2. **Entities and relations** (`run_gliner`). One GLiNER-relex call covers all chunks of the part, sorted by length so batches need little padding. The model sees `ENTITY_LABELS` (Method, Task, Dataset, Metric, Model, each with a short description) and the relation phrases in `RELATIONS`. Thresholds: `ENT_THRESHOLD` 0.4 and `REL_THRESHOLD` 0.5.
3. **Entity filter** (`keep_entity`). Drops a name if it:
   - is shorter than 2 characters or has no letter,
   - is in `STOPLIST` (generic phrases such as "method" or "our approach"),
   - matches `ENTITY_DROP` (document artifacts such as "Table 2", "arXiv:...", "(2016)", or counted plurals such as "three datasets"),
   - is a maths fragment made of single characters ("R 2", "x t").
4. **Relation filter** (`allowed`). `PART_OF` and `SUBCLASS_OF` need head and tail in the same family (`FAMILY`; Method and Model form one family). Every other relation must fit `DOMAIN_RANGE`; for example, `TRAINED_ON` goes from a Method or Model to a Dataset. If a chunk has the same (head, relation, tail) more than once, the highest score is kept.
5. **Quotes.** Each mention and relation stores the sentences it came from, capped at 300 characters (`MAX_QUOTE`).
6. **Claims** (`find_claims`, `claims.py`). Each sentence is matched against the cue regexes in `CUES`, but a claim type only counts in its own sections; a "future work" cue counts only in a conclusion, for example. Each candidate (sentence, type) is scored by the NLI cross-encoder against that type's hypothesis in `HYPOTHESES`. The type with the highest entailment probability wins if it reaches `CLAIM_THRESHOLD` (0.7). All candidates of a part go through one NLI call.

The hypotheses describe the sentence ("This sentence describes work the authors plan to do in the future.") on purpose. A generic form, "states a <type> of the paper", scored 0.07 on a plain future-work sentence. Retune the cues and hypotheses with `--sample 20`.

**Output, contract C2.** For each part k there are four parquet files, then a marker:

| File | Columns |
|---|---|
| `part-k.chunks.parquet` | paper_id, chunk_idx, section_idx, section_type, start, end, text |
| `part-k.mentions.parquet` | paper_id, chunk_idx, start, end, text, label, score, quote |
| `part-k.relations.parquet` | paper_id, chunk_idx, rel, head_start, head_end, head_text, head_label, tail_start, tail_end, tail_text, tail_label, score, quote |
| `part-k.claims.parquet` | paper_id, chunk_idx, start, end, text, type, score |
| `part-k.done` | the number of papers the part holds |

`chunk_idx` counts across the whole paper, not per section. A part counts as done only if its marker holds at least as many papers as this run needs from it, so raising `--max-papers` redoes the last, partly filled part. A marker left empty by an older run also means the part is redone.

| Flag | Default | Meaning |
|---|---|---|
| `--max-papers N` | 200,000 | first N papers (see `load_table`) |
| `--batch-size N` | 8 | GLiNER batch size |
| `--nli-batch-size N` | 64 | NLI batch size; 256 ran out of memory on a 6 GB GPU |
| `--sample N` | | run on the first N papers, print each paper's entities, relations and claims, write nothing |
| `--worker I/N` | 0/1 | do only the parts with k % N == I |

**Why several workers:** GLiNER's preprocessing and decoding run single-threaded in Python, so one process cannot keep a large GPU busy. Start N processes with I = 0 to N-1; together they finish every part.

---

## 11. Stage 3: `build_graph.py`

`run()` calls, in order:

1. `load_inputs()`: the first N papers (C1) and their extraction parts (C2). It refuses to start if any part is missing or holds too few papers.
2. `build_frames()`: every graph frame. It is pure: no files and no models, except the `embed_fn` passed in.
3. `write_frames()`: the 14 frames to `work/graph/*.parquet`. These are handy for analysis in pandas without Neo4j.
4. `export()`: the 23 import files to `out/*.csv.gz`.

The steps inside `build_frames()`:

### Citations (`resolve_citations`)

First the subset's own papers are indexed by DOI, by arXiv id (version stripped) and by normalized title. A normalized title is lowercased, alphanumeric only and at least 4 words long. Titles shared by two papers are left out of the index, so they never match. Each reference string is then resolved by the first rule that applies:

1. its DOI (the reference's `doi` field, else one found in its text) matches a subset paper,
2. its arXiv id matches a subset paper (an arXiv id is only looked for if the text contains "arxiv"),
3. one of its sentence-like segments (4 words or more) matches a subset title,
4. otherwise it points to an `ExternalWork`: `doi:<doi>`, `arxiv:<id>` or `t:<hash of the first segment>`.

Self-citations and duplicate (citing, cited) pairs are dropped. Title-only external works (`t:`) cited by fewer than 2 papers (`EXTERNAL_TITLE_MIN_CITERS`) are dropped too; DOI and arXiv externals stay even with one citer. Each `CITES` edge records in `method` which rule matched: `doi`, `arxiv` or `title`.

### Bibliographic coupling (`coupling`)

Two papers are coupled when they share at least 2 references. References cited by more than 1% of the papers (`COUPLING_MAX_FRAC`) are ignored, so a few very popular references don't couple everything. Weight is shared / sqrt(refs_a x refs_b), the cosine of the two reference sets. Each paper keeps its 20 strongest partners (`COUPLING_TOP_K`), and a pair is kept only if each paper is in the other's top 20, so no paper has more than 20 coupled neighbours. The computation is a sparse matrix product run in blocks of 10,000 rows, and each pair is stored once, from the lower to the higher id.

### Entities (`normalize`, `merge_names`, `build_entities`)

1. `normalize` applies NFKC normalization and collapses spaces. It strips edge punctuation, and strips a bracket at the edge only if it is unmatched or wraps the whole name, so "C++", "C#" and "ResNet-50" survive. It then removes a trailing "(ABBR)" and lowercases. So "Latent Dirichlet Allocation (LDA)" joins "Latent Dirichlet Allocation", but a bare "LDA" stays separate, because an abbreviation can stand for several things.
2. `merge_names` embeds, with MiniLM, every normalized name that appears in at least 2 papers, and groups them with sentence-transformers' community detection at cosine 0.9 or more (`MERGE_THRESHOLD`). Inside a group, names whose numbers differ never merge, so "resnet-50" and "resnet-101" stay apart. Each group's canonical name is the one that appears in the most papers, then the shortest, then the first alphabetically.
3. Each entity gets:
   - `entity_id`: `e:<canonical name>`,
   - `name`: its most frequent surface form,
   - `aliases`: up to 20 surface forms,
   - `label`: its most frequent type across mentions,
   - `df`: the number of papers that mention it.

### Relations

Mention texts are mapped to entity ids through the same normalization. Domain and range are checked again on the entities' final (majority) labels, which can differ from the type in a single mention, and self-loops created by merging are dropped. Different spellings of one entity in one chunk collapse onto the same id, so each (paper, chunk, head, relation, tail) keeps only its best-scoring edge.

### Themes (`themes`, `theme_k`, `_labels`)

Each paper is embedded as "title. abstract" with MiniLM. K-means then runs twice:

- **Fine themes (`th1:`):** k1 = min(200, max(2, n / 20)) clusters of the papers.
- **Coarse themes (`th0:`):** k0 = min(20, max(2, k1 / 10)) clusters of the fine-theme centres.

At 200,000 papers that is 200 fine and 20 coarse themes. Every paper is in one fine and one coarse theme, and `PARENT_OF` links each coarse theme to its fine ones. A theme's label is its 3 Task or Method entities with the highest lift, counting only entities that appear in at least 5 of its papers; if none qualifies, it uses the 3 most frequent. The names are joined with " / ".

### Co-mentions (`co_mentions`)

Two entities are co-mentioned when they appear in the same chunk. A pair counts once per paper and is kept if it appears in at least 3 papers (`CO_MENTION_MIN`). The chunk self-join runs on integer codes, 10,000 papers at a time; done in one go at 200,000 papers it would be about 250 million rows.

### Claim links (`about`)

A claim is `ABOUT` every entity whose mention lies wholly inside the claim's span in the same chunk.

### Export (`graph_files`, `sanitize`, `validate_export`, `export`)

`graph_files` turns the frames into the 23 import files, with neo4j-admin headers (`work_id:ID(Work)`, `:START_ID(Work)`, `score:float`, ...). It also derives authors, sections, `NEXT_CHUNK` and the best mention per (entity, paper) for `MENTIONED_IN`: the highest score, then the earliest position. Authors whose name normalizes to nothing are dropped.

`sanitize` then runs `clean()` on every string cell, because S2ORC titles, names and quotes were never cleaned and a raw newline breaks the import.

`validate_export` checks everything that can be checked without Neo4j and raises `ValueError` on the first problem:

- every header field uses import syntax,
- no NUL bytes, and all text is valid UTF-8,
- closed sets: entity labels, relationship types, claim types, `CITES.method` and section types,
- node ids are non-empty and unique within each ID space,
- every relationship endpoint exists in its ID space.

If validation fails, nothing is written to `out/`.

| File in `out/` | In Neo4j |
|---|---|
| `papers` | `:Work:Paper` |
| `external_works` | `:Work:ExternalWork` |
| `authors` | `:Author` |
| `sections` | `:Section` |
| `chunks` | `:Chunk` |
| `entities` | `:Entity` plus its type label, from the file's own `:LABEL` column |
| `claims` | `:Claim` |
| `themes` | `:Theme` |
| `authored`, `cites`, `coupled`, `has_section`, `has_chunk`, `next_chunk`, `mentioned_in`, `mentions`, `co_mentioned`, `makes`, `evidenced_by`, `about`, `in_theme`, `parent_of` | the relationship type of the same name in upper case |
| `entity_rels` | `USED_FOR`, `EVALUATED_ON`, ..., from the file's own `:TYPE` column |

The node and relationship properties are listed in `README.md` ("The graph").

`build_graph.py` takes one flag, `--max-papers` (default 200,000). It uses the GPU for embeddings if there is one, else the CPU.

---

## 12. Stage 4: `import.sh` and `schema.cypher`

`import.sh`:

1. Reads `NEO4J_PASSWORD` (8 or more characters) from the environment or `.env`.
2. Removes any container named `kg`, then runs `neo4j-admin database import full` in `neo4j:5.26` with `--bad-tolerance=0`, replacing the database in `neo4j/data`. The database name comes right after `full`: `--nodes` and `--relationships` accept several files each, so a name at the end would be read as one more relationship file.
3. Runs the containers as your own user, so the files in `neo4j/` belong to you, not to the container's user 7474.
4. Starts the server as container `kg` on ports 7474 (browser) and 7687 (Bolt). Heap and page cache come from `NEO4J_HEAP` (default 1G) and `NEO4J_PAGECACHE` (default 512M); for the full graph on a laptop, use 4G and 6G.
5. Waits up to 3 minutes for the server. If it doesn't start, it prints the last 40 lines of the container log.
6. Runs `schema.cypher`.

`cypher-shell` gets the password through an environment variable, not the command line, so it never shows up in the process list.

`schema.cypher` creates a uniqueness constraint for each node key, which also proves each key is unique. It also creates the full-text indexes `paper_ft` (title, abstract), `chunk_ft` (text) and `entity_ft` (name, aliases). It ends with `db.awaitIndexes(1800)`, so the checks that follow see the indexes online.

---

## 13. IDs

| Node | ID | Notes |
|---|---|---|
| Paper | `s2:<corpus_id>` | |
| External work | `doi:<doi>`, `arxiv:<id>` or `t:<16 hex chars>` | DOI normalized and lowercased; `t:` is a SHA-1 of the normalized title |
| Author | `a:<normalized name>` | no disambiguation: two people with the same name are one node |
| Section | `s2:<corpus_id>#s<i>` | i = position among the paper's sections |
| Chunk | `s2:<corpus_id>#c<i>` | i = position among the paper's chunks |
| Claim | `s2:<corpus_id>#k<i>` | i = order by start offset within the paper |
| Entity | `e:<canonical normalized name>` | |
| Theme | `th1:<n>` (fine) or `th0:<n>` (coarse) | |

---

## 14. Configuration (`config.py`)

After changing a setting, rerun from the earliest stage it affects, then `import.sh`. Finished shards and parts are skipped, so delete that stage's output first.

| Settings | Stage | After a change, delete |
|---|---|---|
| `REPO`, `READ_COLS`, `SECTION_RULES`, `SECTION_DROP`, `MAX_HEADING`, `MAX_CHARS`, `BODY_LANG_CHARS` | select | `work/papers/` (shards are downloaded again) |
| `PART_SIZE`, `MAX_WORDS`, `MAX_QUOTE` | extract | `work/extract/` |
| `ENTITY_LABELS`, `RELATIONS`, `ENT_THRESHOLD`, `REL_THRESHOLD`, `ENTITY_DROP`, `GLINER_ID` | extract | `work/extract/` |
| `CUES`, `HYPOTHESES`, `CLAIM_THRESHOLD`, `NLI_ID` | extract | `work/extract/` |
| `STOPLIST`, `FAMILY`, `DOMAIN_RANGE` | extract and build | `work/extract/` (see below) |
| `MERGE_THRESHOLD`, `CO_MENTION_MIN`, `COUPLING_MAX_FRAC`, `COUPLING_TOP_K`, `EXTERNAL_TITLE_MIN_CITERS`, `EMBED_ID` | build | nothing; the build always reruns whole |
| `N_PAPERS` | default `--max-papers` of every stage | nothing |

`STOPLIST`, `FAMILY` and `DOMAIN_RANGE` are applied in both stages. Tightening them (a new stop word, a narrower range) takes effect at the next build. Loosening them needs a new extract, because the extract has already dropped what it filtered out.

Paths are anchored to the folder that holds `config.py`, so the scripts work from any directory.

**Tuning loop:** `uv run extract.py --sample 20` prints, for each of the first 20 papers, its entities by type, its relations with scores and its claims with type and score, and writes nothing. `STOPLIST`, `ENTITY_DROP`, `CUES` and `HYPOTHESES` were tuned this way.

---

## 15. Tests and the preflight gate

`uv run pytest` runs about 300 tests in about 5 seconds, with no GPU, network or model downloads. The models are replaced by fakes (`FakeGliner` in `test_extract.py`, `FakeNLI` in `test_claims.py`, and the `fake_embed` and `fake_communities` fixtures).

| File | Covers |
|---|---|
| `test_text.py` | `clean`, sentence splitting, chunking (property tests: chunks tile any text, offsets slice back) |
| `test_select.py` | the CS and English filters, section typing, text building and the cap, resuming, retries, malformed rows |
| `test_extract.py` | entity and relation filters, offsets and quotes, chunk numbering, part files and markers, crash and disk-full behaviour, workers |
| `test_claims.py` | cue sections, NLI batching, type choice and the threshold |
| `test_build.py` | citation rules, coupling, normalization and merging, themes, co-mentions, `about`, `build_frames` end to end, input checks of `run` |
| `test_csv_contract.py` | the 23 files against the import rules: headers, IDs, closed sets, quoting and non-ASCII text, `validate_export` |
| `test_config.py` | config values, and that importing `config` doesn't load torch |
| `test_static.py` | source-scan rules (below) |
| `test_gpu.py` | run with `uv run pytest -m gpu`: golden tests against the real models |

**Fixtures** (`tests/conftest.py`): `raw_rows` holds eight S2ORC-shaped rows; rows 1 to 4 qualify and rows 5 to 8 must be dropped, and the build tests reuse their references. `papers` holds rows 1 to 4 as stage 1 writes them (C1), and `extract_frames` holds hand-written extraction output for them (C2). These three are built once per session; copy them before changing anything.

**Static rules** (`test_static.py`). The suite fails if:

- a test asserts nothing (and doesn't use `pytest.raises`),
- any code catches `OutOfMemoryError`,
- a helper listed in `SINGLE_DEF` is defined in more than one file (`clean` lives only in `textutils.py`, `normalize`, `norm_doi`, `validate_export` and others only in `build_graph.py`),
- `textutils.py` imports torch, transformers or the Hugging Face Hub; ML or Hub imports appear outside the three pipeline scripts; or Hub downloads happen outside `select_papers.py`,
- a Hugging Face token appears in any source or test file,
- the code uses an orchestration framework, a Dockerfile or compose file, or multi-GPU code,
- `import.sh` doesn't load all 23 exported files with the labels and types `build_graph.py` declares, or lacks `--bad-tolerance=0`,
- `schema.cypher` lacks a uniqueness constraint per node key or one of the three full-text indexes,
- `checks.cypher` doesn't have exactly the six sanity queries, each returning one `(check, violations)` row.

Three more tests check the structure of `WALKTHROUGH.md` (step hours, required sections, short code blocks); they are skipped when the file is absent.

**Preflight** (`./preflight.sh`, about 3 minutes, needs a GPU and Docker) runs these stages and stops at the first failure with `preflight FAILED at stage: <stage>`:

1. **tests:** `pytest`, plus `pytest -m gpu` if `nvidia-smi` works.
2. **pipeline:** select (3 shards), extract and build on 200 papers.
3. **resume:** rerunning select and extract must not change a single file.
4. **import:** `./import.sh`.
5. **checks:** `checks.cypher` must return six rows, all 0, and the `:Paper` count must equal the rows in `papers.csv.gz`.

The six checks are orphan chunks, entities without exactly one type label, branching `NEXT_CHUNK` chains, papers without sections, claims without evidence, and indexes not online. Each query counts first and names the row afterwards, because `RETURN 'x' AS check, count(c)` groups by the literal and returns no row at all when nothing matches, which would look the same as a check that never ran.

`tests/test_preflight_faults.sh` (slow, run by hand) proves the gate can fail. It copies the project three times and injects one fault per copy: a failing test, an extra file at the resume check, and an orphan chunk. Each must be caught at the right stage. It removes the `kg` container, so run `./import.sh` afterwards.

---

## 16. Making common changes

### Add an entity type

1. `config.ENTITY_LABELS`: add the name and a short description; GLiNER reads the description.
2. `config.FAMILY`, plus `DOMAIN_RANGE` for every relation that should accept the new type.
3. `checks.cypher`: add the label to the list in the `entity_sublabels` check.
4. Update the node table in `README.md`.
5. Delete `work/extract/`, then rerun extract, build and import. `validate_export` picks up the new label from `ENTITY_TYPES` by itself.

### Add a relation type

1. `config.RELATIONS`: add GLiNER's phrase and the Neo4j type.
2. `config.DOMAIN_RANGE`: add the allowed heads and tails. A same-family rule like that of `PART_OF` needs a change to `extract.allowed()`, which names those two types.
3. Delete `work/extract/` and rerun. The closed set of relationship types comes from `RELATIONS`.

### Add a claim type

Add its sections and cue regex to `config.CUES` and a descriptive sentence to `config.HYPOTHESES`, tune with `--sample 20`, delete `work/extract/` and rerun. The closed set of claim types comes from `CUES`.

### Add a node or relationship file

1. Build its frame in `build_frames()`, or derive it in `graph_files()`, with neo4j-admin headers (`_rel()` builds relationship frames).
2. Register it in `NODE_LABELS` or `REL_TYPES`.
3. Add the matching `--nodes=` or `--relationships=` line to `import.sh`. `test_static.py` checks that the script and the two dicts agree, and `test_static.py` and `test_csv_contract.py` both expect 23 files: update those counts.
4. For a node file, add a uniqueness constraint to `schema.cypher` and to the expected set in `test_static.py`.
5. Update the graph tables in `README.md` and in section 6.3 of `../DOCUMENTATION.md`.

---

## 17. Troubleshooting

If `preflight.sh` fails, the lines above `preflight FAILED at stage: <stage>` show the error; look it up below. Section 15 explains what each stage checks.

### Install and setup

| Symptom | Cause and fix |
|---|---|
| `nvidia-smi` is not found | The NVIDIA driver isn't installed. Install it for your distribution, version 570 or newer. |
| The CUDA check in section 3 prints `False`, or `extract.py` stops with a CUDA error while loading the models | There is no NVIDIA GPU, or the driver is older than 570. Check with `nvidia-smi`. |
| `preflight.sh` prints `no GPU: skipping the gpu tests` | `nvidia-smi` isn't available, so extraction will fail at the next stage. Fix the driver first. |
| `warning: VIRTUAL_ENV=... does not match the project environment path .venv` | Another virtual environment is active in your terminal. The warning is harmless; run `deactivate` to silence it. |
| `permission denied while trying to connect to the Docker daemon socket` | Your user isn't in the `docker` group. Run `sudo usermod -aG docker $USER`, then log out and back in. |
| `set NEO4J_PASSWORD` | Put a password of 8 or more characters in `.env` (section 3, step 6). |

### Running the pipeline

| Symptom | Cause and fix |
|---|---|
| `no papers in work/papers: run select_papers.py first` | Stage 1 hasn't run in this folder. |
| `extract parts not finished: part-NNNN ...` | The build wants papers that extract hasn't processed. Run `extract.py` with the same `--max-papers`. |
| `only N papers qualify (wanted M)` | Not enough shards. Raise or drop `--max-shards`. |
| A config change has no visible effect | The stage reused its old output. Delete `work/extract/` (or `work/papers/`) and rerun; see section 14. |
| CUDA out of memory | Lower `--batch-size` or `--nli-batch-size`. Nothing catches OOM, on purpose. |
| `download failed 3 times: ...` | Rate limit or network problem. Rerun; finished shards are skipped. Adding a Hugging Face token to `.env` raises the rate limit. |
| `ValueError` from `validate_export` | A bug in an export frame. The message names the file and column. Nothing was written. |
| preflight fails at `resume` | A rerun changed files, so a stage is no longer resumable. The printed diff shows which files. |

### Neo4j

| Symptom | Cause and fix |
|---|---|
| `Bind for 0.0.0.0:7474 failed: port is already allocated` (or 7687) | Another program, often another Neo4j container, uses the port. Find it with `docker ps` and stop it with `docker stop <name>`. |
| `Neo4j did not start` | The container's log is printed above the message. Often the heap or page cache doesn't fit in memory; lower `NEO4J_HEAP` and `NEO4J_PAGECACHE`. Another cause is a changed `NEO4J_PASSWORD`: see the next row. |
| You changed `NEO4J_PASSWORD` and now can't log in, or `import.sh` fails | Neo4j keeps the password from when `neo4j/` was first created and ignores later changes. Put the old password back in `.env`, or run `rm -rf neo4j` and then `./import.sh` to create a new database with the new password. |
| http://localhost:7474 doesn't load | Neo4j isn't running. Start it with `docker start kg`, or run `./import.sh` if the container no longer exists. |

The known limits of the extraction (noisy zero-shot entities, separate abbreviations, sparse reference ids) are listed under "Limitations" in `README.md`.
