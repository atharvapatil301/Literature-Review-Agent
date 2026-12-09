import argparse
import os
import re
import time
from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import config
from claims import claim_candidates, classify_claims
from textutils import chunk_section, sentence_at, split_sentences

PARTS = ("chunks", "mentions", "relations", "claims")
_INT, _STR, _SCORE = pa.int32(), pa.string(), pa.float32()
CHUNK_SCHEMA = pa.schema([("paper_id", pa.int64()), ("chunk_idx", _INT), ("section_idx", _INT),
                          ("section_type", _STR), ("start", _INT), ("end", _INT), ("text", _STR)])
MENTION_SCHEMA = pa.schema([("paper_id", pa.int64()), ("chunk_idx", _INT), ("start", _INT), ("end", _INT),
                            ("text", _STR), ("label", _STR), ("score", _SCORE), ("quote", _STR)])
RELATION_SCHEMA = pa.schema([("paper_id", pa.int64()), ("chunk_idx", _INT), ("rel", _STR),
                             ("head_start", _INT), ("head_end", _INT), ("head_text", _STR), ("head_label", _STR),
                             ("tail_start", _INT), ("tail_end", _INT), ("tail_text", _STR), ("tail_label", _STR),
                             ("score", _SCORE), ("quote", _STR)])
CLAIM_SCHEMA = pa.schema([("paper_id", pa.int64()), ("chunk_idx", _INT), ("start", _INT), ("end", _INT),
                          ("text", _STR), ("type", _STR), ("score", _SCORE)])
SCHEMAS = dict(zip(PARTS, (CHUNK_SCHEMA, MENTION_SCHEMA, RELATION_SCHEMA, CLAIM_SCHEMA)))


_DROP = re.compile(config.ENTITY_DROP, re.I)


def keep_entity(text: str) -> bool:
    t = text.strip()
    runs = re.findall(r"\w+", t)
    return (len(t) >= 2 and any(c.isalpha() for c in t) and t.lower() not in config.STOPLIST
            and not _DROP.search(t)
            and not (len(runs) >= 2 and all(len(r) == 1 for r in runs)))


def allowed(rel_type: str, head_label: str, tail_label: str) -> bool:
    if rel_type in ("PART_OF", "SUBCLASS_OF"):
        return config.FAMILY[head_label] == config.FAMILY[tail_label]
    heads, tails = config.DOMAIN_RANGE[rel_type]
    return head_label in heads and tail_label in tails


def _quote(text: str, sentences: list[tuple[int, int]], first: int, last: int) -> str:
    """Stripped text from the sentence holding offset `first` to the one holding `last`, capped."""
    start, end = sentence_at(sentences, first)[0], sentence_at(sentences, last)[1]
    return text[start:end].strip()[: config.MAX_QUOTE]


def to_mentions(chunk: dict, ents: list[dict], sentences: list[tuple[int, int]], text: str) -> list[dict]:
    out = []
    for e in ents:
        if e["label"] not in config.ENTITY_LABELS or not keep_entity(e["text"]):
            continue
        start, end = chunk["start"] + e["start"], chunk["start"] + e["end"]
        out.append({"paper_id": chunk["paper_id"], "chunk_idx": chunk["chunk_idx"], "start": start, "end": end,
                    "text": e["text"], "label": e["label"], "score": e["score"],
                    "quote": _quote(text, sentences, start, end - 1)})
    return out


def to_relations(chunk: dict, rels: list[dict], sentences: list[tuple[int, int]], text: str) -> list[dict]:
    best = {}
    for r in rels:
        rel, h, t = config.RELATIONS.get(r["relation"]), r["head"], r["tail"]
        if rel is None or h["type"] not in config.ENTITY_LABELS or t["type"] not in config.ENTITY_LABELS:
            continue
        if not (keep_entity(h["text"]) and keep_entity(t["text"]) and allowed(rel, h["type"], t["type"])):
            continue
        key = (h["text"], rel, t["text"])
        if key in best and best[key]["score"] >= r["score"]:
            continue
        hs, he, ts, te = (chunk["start"] + x for x in (h["start"], h["end"], t["start"], t["end"]))
        best[key] = {"paper_id": chunk["paper_id"], "chunk_idx": chunk["chunk_idx"], "rel": rel,
                     "head_start": hs, "head_end": he, "head_text": h["text"], "head_label": h["type"],
                     "tail_start": ts, "tail_end": te, "tail_text": t["text"], "tail_label": t["type"],
                     "score": r["score"], "quote": _quote(text, sentences, min(hs, ts), max(he, te) - 1)}
    return list(best.values())


def make_chunks(paper: dict) -> list[dict]:
    text, out = paper["text"], []
    for i, sec in enumerate(paper["sections"]):
        for s, e in chunk_section(text, sec["start"], sec["end"], config.MAX_WORDS):
            out.append({"paper_id": paper["corpus_id"], "chunk_idx": len(out), "section_idx": i,
                        "section_type": sec["type"], "start": s, "end": e, "text": text[s:e]})
    return out


def paper_sentences(paper: dict) -> list[tuple[int, int]]:
    return [span for sec in paper["sections"] for span in split_sentences(paper["text"], sec["start"], sec["end"])]


def run_gliner(model, chunks: list[dict], batch_size: int) -> tuple[list, list]:
    """One inference call over all chunks, sorted by length so each batch pads little."""
    if not chunks:
        return [], []
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]["text"]))
    ents, rels = model.inference(
        texts=[chunks[i]["text"] for i in order], labels=config.ENTITY_LABELS,
        relations=list(config.RELATIONS), threshold=config.ENT_THRESHOLD,
        relation_threshold=config.REL_THRESHOLD, flat_ner=True, batch_size=batch_size, return_relations=True)
    out_e, out_r = [None] * len(chunks), [None] * len(chunks)
    for j, i in enumerate(order):
        out_e[i], out_r[i] = ents[j], rels[j]
    return out_e, out_r


def part_ranges(n: int, size: int) -> list[tuple[int, int, int]]:
    return [(k, lo, min(lo + size, n)) for k, lo in enumerate(range(0, n, size))]


def _stripped(text: str, s: int, e: int) -> tuple[int, int]:
    seg = text[s:e]
    return s + len(seg) - len(seg.lstrip()), s + len(seg.rstrip())


def find_claims(chunks: list[dict], texts: dict[int, str], nli, nli_batch_size: int) -> list[dict]:
    items, where = [], []
    for c in chunks:
        text = texts[c["paper_id"]]
        for s, e in split_sentences(text, c["start"], c["end"]):
            s, e = _stripped(text, s, e)
            if types := claim_candidates(text[s:e], c["section_type"]):
                items.append((text[s:e], types))
                where.append((c, s, e))
    out = []
    for (c, s, e), res in zip(where, classify_claims(nli, items, nli_batch_size)):
        if res:
            out.append({"paper_id": c["paper_id"], "chunk_idx": c["chunk_idx"], "start": s, "end": e,
                        "text": texts[c["paper_id"]][s:e], "type": res[0], "score": res[1]})
    return out


def extract_part(papers: list[dict], model, nli, batch_size: int,
                 nli_batch_size: int = 64) -> tuple[dict[str, list], int]:
    chunks, sentences, texts, failed = [], {}, {}, 0

    def skip(what: str, e: Exception) -> None:
        nonlocal failed
        failed += 1
        if failed == 1:
            print(f"skipped {what}: {type(e).__name__}: {e} (later failures in this part are only counted)")

    for p in papers:
        try:
            cs, sents = make_chunks(p), paper_sentences(p)
        except Exception as e:
            skip(f"corpus_id {p.get('corpus_id')}", e)
            continue
        chunks += cs
        sentences[p["corpus_id"]], texts[p["corpus_id"]] = sents, p["text"]
    ents, rels = run_gliner(model, chunks, batch_size)
    rows = {"chunks": chunks, "mentions": [], "relations": [], "claims": []}
    for c, e, r in zip(chunks, ents, rels):
        try:
            sents, text = sentences[c["paper_id"]], texts[c["paper_id"]]
            m, rl = to_mentions(c, e, sents, text), to_relations(c, r, sents, text)
        except Exception as e:
            skip(f"corpus_id {c['paper_id']} chunk {c['chunk_idx']}", e)
            continue
        rows["mentions"] += m
        rows["relations"] += rl
    rows["claims"] = find_claims(chunks, texts, nli, nli_batch_size)
    return rows, failed


def part_files(k: int) -> tuple[dict[str, os.PathLike], os.PathLike]:
    stem = config.EXTRACT_DIR / f"part-{k:04d}"
    return {name: stem.with_name(f"{stem.name}.{name}.parquet") for name in PARTS}, stem.with_suffix(".done")


def part_done(k: int, n_papers: int) -> bool:
    """A part counts as done if its marker says it holds at least the n_papers this run needs from it."""
    done = part_files(k)[1]
    return done.exists() and int(done.read_text() or 0) >= n_papers


def write_part(k: int, rows: dict[str, list], n_papers: int) -> None:
    """All four files go to temp names first; renames follow; the .done marker (holding n_papers) comes last."""
    files, done = part_files(k)
    tmps = {}
    for name in PARTS:
        tmp = files[name].with_suffix(".tmp")
        try:
            pq.write_table(pa.Table.from_pylist(rows[name], schema=SCHEMAS[name]), tmp)
        except OSError as e:
            raise SystemExit(f"failed to write {files[name]}: {e}") from e
        tmps[name] = tmp
    for name, tmp in tmps.items():
        os.replace(tmp, files[name])
    done.write_text(str(n_papers))


def parse_worker(s: str) -> tuple[int, int]:
    """--worker i/n: this process does the parts k with k % n == i."""
    try:
        i, n = (int(x) for x in s.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"--worker wants i/n such as 0/4, not {s!r}") from None
    if not 0 <= i < n:
        raise argparse.ArgumentTypeError(f"--worker {s}: need 0 <= i < n")
    return i, n


def extract_all(papers: list[dict], model, nli, batch_size: int, nli_batch_size: int = 64,
                worker: tuple[int, int] = (0, 1)) -> dict:
    """Extract every part this worker owns. Several workers can share one GPU: GLiNER's preprocessing and
    decoding run single-threaded in Python, so one process cannot keep a large GPU busy."""
    config.EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {"processed": 0, "skipped": 0, "failed": 0}
    i, n = worker
    for k, lo, hi in part_ranges(len(papers), config.PART_SIZE):
        if k % n != i:
            continue
        if part_done(k, hi - lo):
            stats["skipped"] += 1
            continue
        t0 = time.perf_counter()
        rows, failed = extract_part(papers[lo:hi], model, nli, batch_size, nli_batch_size)
        write_part(k, rows, hi - lo)
        words = sum(len(c["text"].split()) for c in rows["chunks"])
        print(f"part {k:04d}: {hi - lo} papers, {words / (time.perf_counter() - t0):,.0f} words/s")
        stats["processed"] += 1
        stats["failed"] += failed
    return stats


def load_table(n: int, columns: list[str]) -> pa.Table:
    """The first n distinct papers in sorted shard order: the one definition of "which papers" for every stage."""
    paths = sorted(config.PAPERS_DIR.glob("*.parquet"))
    if not paths:
        raise SystemExit(f"no papers in {config.PAPERS_DIR}: run select_papers.py first")
    t = pa.concat_tables([pq.read_table(p, columns=columns) for p in paths])
    _, first = np.unique(t.column("corpus_id").to_numpy(), return_index=True)  # S2ORC repeats some corpus_ids across shards
    keep = np.zeros(t.num_rows, dtype=bool)
    keep[np.sort(first)[:n]] = True
    return t.filter(keep)  # filter works chunk by chunk; take() concatenates past Arrow's 2 GiB string limit


def load_papers(n: int) -> list[dict]:
    return load_table(n, ["corpus_id", "text", "sections"]).to_pylist()


def print_sample(papers: list[dict], rows: dict[str, list]) -> None:
    by_paper = defaultdict(lambda: defaultdict(list))
    for name in ("mentions", "relations", "claims"):
        for r in rows[name]:
            by_paper[r["paper_id"]][name].append(r)
    for p in papers:
        got = by_paper[p["corpus_id"]]
        print(f"\n=== paper {p['corpus_id']}")
        labels = defaultdict(set)
        for m in got["mentions"]:
            assert p["text"][m["start"]:m["end"]] == m["text"], m
            labels[m["label"]].add(m["text"])
        for label, names in sorted(labels.items()):
            print(f"  {label}: {', '.join(sorted(names))}")
        for r in got["relations"]:
            print(f"  {r['head_text']} --{r['rel']}--> {r['tail_text']} ({r['score']:.2f})")
        for c in got["claims"]:
            print(f"  [{c['type']} {c['score']:.2f}] {c['text']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-papers", type=int, default=config.N_PAPERS)
    ap.add_argument("--batch-size", type=int, default=8, help="GLiNER batch size")
    ap.add_argument("--nli-batch-size", type=int, default=64, help="NLI batch size (256 ran out of memory on 6 GB)")
    ap.add_argument("--sample", type=int, help="run on the first N papers and print, writing nothing")
    ap.add_argument("--worker", type=parse_worker, default=(0, 1), metavar="I/N",
                    help="do only parts k with k %% N == I; start N processes, I = 0..N-1, to share one GPU")
    a = ap.parse_args()
    import torch
    from gliner import GLiNER
    from sentence_transformers import CrossEncoder

    papers = load_papers(a.sample or a.max_papers)
    model = GLiNER.from_pretrained(config.GLINER_ID, map_location="cuda", dtype=torch.float16)
    nli = CrossEncoder(config.NLI_ID, device="cuda")
    if a.sample:
        rows, failed = extract_part(papers, model, nli, a.batch_size, a.nli_batch_size)
        print_sample(papers, rows)
        print(f"\nfailed papers/chunks: {failed}")
        return
    s = extract_all(papers, model, nli, a.batch_size, a.nli_batch_size, a.worker)
    print(f"{len(papers)} papers, worker {a.worker[0]}/{a.worker[1]}: parts processed {s['processed']}, skipped {s['skipped']}, "
          f"failed papers/chunks {s['failed']}")


if __name__ == "__main__":
    main()
