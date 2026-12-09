import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import py3langid
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

import config
from textutils import clean

OUT_SCHEMA = pa.schema([
    ("corpus_id", pa.int64()),
    ("title", pa.string()),
    ("authors", pa.list_(pa.string())),
    ("doi", pa.string()),
    ("arxiv_id", pa.string()),
    ("acl_id", pa.string()),
    ("abstract", pa.string()),
    ("text", pa.string()),
    ("sections", pa.list_(pa.struct([("type", pa.string()), ("heading", pa.string()),
                                     ("start", pa.int32()), ("end", pa.int32())]))),
    ("references", pa.list_(pa.struct([("text", pa.string()), ("doi", pa.string())]))),
])
_NUMBERING = re.compile(r"^\s*((\d+(\.\d+)*)|[ivxlc]+)[.)]?\s+", re.I)


def is_cs(ext: dict) -> bool:
    return bool(ext.get("dblp") or ext.get("acl"))


def is_english(abstract: str, body: str) -> bool:
    if py3langid.classify(abstract)[0] != "en":
        return False
    return not body or py3langid.classify(body[: config.BODY_LANG_CHARS])[0] == "en"


def section_type(heading: str) -> str | None:
    h = _NUMBERING.sub("", heading).strip()
    if len(h) > config.MAX_HEADING or re.match(config.SECTION_DROP, h, re.I):
        return None
    return next((t for t, rx in config.SECTION_RULES if re.search(rx, h, re.I)), None)


def build_text(abstract: str, sections: list[dict]) -> tuple[str, list[dict]]:
    parts = [("abstract", "Abstract", clean(abstract).strip())]
    for sec in sections:
        t = section_type(sec.get("title") or "")
        content = clean(sec.get("content") or "").strip()
        if t and content:
            parts.append((t, clean(sec["title"]).strip(), content))
    text, out = "", []
    for t, heading, content in parts:
        start = len(text) + (2 if text else 0)
        if start >= config.MAX_CHARS:
            break
        text = text + ("  " if text else "") + content
        if len(text) <= config.MAX_CHARS:
            out.append({"type": t, "heading": heading, "start": start, "end": len(text)})
            continue
        cut = text.rfind(". ", start, config.MAX_CHARS) + 1
        text = text[: cut if cut > start else config.MAX_CHARS]
        out.append({"type": t, "heading": heading, "start": start, "end": len(text)})
        break
    return text, out


def select_row(row: dict) -> dict | None:
    ext = row.get("external_ids") or {}
    abstract = row.get("abstract") or ""
    sections = row.get("sections") or []
    if not is_cs(ext) or not abstract.strip():
        return None
    if not is_english(abstract, " ".join(s.get("content") or "" for s in sections)):
        return None
    text, secs = build_text(abstract, sections)
    return {
        "corpus_id": row["corpus_id"],
        "title": row.get("title"),
        "authors": row.get("authors") or [],
        "doi": ext.get("doi") or None,
        "arxiv_id": ext.get("arxiv") or None,
        "acl_id": ext.get("acl") or None,
        "abstract": abstract,
        "text": text,
        "sections": secs,
        "references": [{"text": r.get("text"), "doi": r.get("doi")} for r in row.get("references") or []],
    }


def out_path(filename: str) -> Path:
    return config.PAPERS_DIR / Path(filename).name


def download(filename: str) -> str:
    for attempt in range(3):
        try:
            return hf_hub_download(repo_id=config.REPO, filename=filename,
                                   repo_type="dataset", local_dir=config.TMP_DIR)
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"download failed 3 times: {filename}") from e
            time.sleep(5 * (attempt + 1))


def process_shard(filename: str) -> int:
    path = download(filename)
    try:
        rows = pq.read_table(path, columns=config.READ_COLS).to_pylist()
    finally:
        os.remove(path)
    kept, malformed, first_error = [], 0, None
    for row in rows:
        try:
            rec = select_row(row)
        except Exception as e:
            malformed += 1
            first_error = first_error or f"corpus_id {row.get('corpus_id')}: {type(e).__name__}: {e}"
            continue
        if rec is not None:
            kept.append(rec)
    if malformed:
        print(f"{filename}: skipped {malformed} malformed papers (first: {first_error})")
    tmp = out_path(filename).with_suffix(".tmp")
    pq.write_table(pa.Table.from_pylist(kept, schema=OUT_SCHEMA), tmp)
    os.replace(tmp, out_path(filename))
    return len(kept)


def _safe(filename: str) -> int | None:
    try:
        return process_shard(filename)
    except Exception as e:
        print(f"failed {filename}: {e}")
        return None


def paper_count() -> int:
    return sum(pq.ParquetFile(p).metadata.num_rows for p in config.PAPERS_DIR.glob("*.parquet"))


def run(shards: list[str], max_papers: int, workers: int) -> dict:
    config.PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    config.TMP_DIR.mkdir(parents=True, exist_ok=True)
    todo = [f for f in shards if not out_path(f).exists()]
    stats = {"processed": 0, "skipped": len(shards) - len(todo), "failed": 0}
    total = paper_count()
    for i in range(0, len(todo), workers):
        if total >= max_papers:
            break
        with ThreadPoolExecutor(workers) as ex:
            for n in ex.map(_safe, todo[i : i + workers]):
                stats["failed" if n is None else "processed"] += 1
                total += n or 0
    stats["papers"] = total
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-shards", type=int)
    ap.add_argument("--max-papers", type=int, default=config.N_PAPERS)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    shards = sorted(f for f in HfApi().list_repo_files(config.REPO, repo_type="dataset")
                    if f.endswith(".parquet"))[: a.max_shards]
    s = run(shards, a.max_papers, a.workers)
    print(f"processed {s['processed']}, skipped {s['skipped']}, failed {s['failed']}, papers {s['papers']}")
    if s["papers"] < a.max_papers:
        print(f"only {s['papers']} papers qualify (wanted {a.max_papers})")


if __name__ == "__main__":
    main()
