import argparse
import errno
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, strategies as st

import config
import extract as ex
from textutils import split_sentences

TEXT = "We fine-tune BERT on SQuAD and report F1. The method works well. Later we test it again."
SENTS = split_sentences(TEXT, 0, len(TEXT))


def chunk(start=0, end=len(TEXT), paper_id=7, chunk_idx=0):
    return {"paper_id": paper_id, "chunk_idx": chunk_idx, "start": start, "end": end,
            "text": TEXT[start:end]}


def ent(text, label, score=0.9, base=0, source=TEXT):
    s = source.index(text) - base
    return {"start": s, "end": s + len(text), "text": text, "label": label, "score": score}


def rel(head, head_type, relation, tail, tail_type, score=0.9, base=0, source=TEXT):
    h, t = ent(head, head_type, base=base, source=source), ent(tail, tail_type, base=base, source=source)
    return {"head": {"start": h["start"], "end": h["end"], "text": head, "type": head_type},
            "tail": {"start": t["start"], "end": t["end"], "text": tail, "type": tail_type},
            "relation": relation, "score": score}


@pytest.mark.parametrize("text, keep", [
    ("a", False), ("42", False), ("--", False), ("method", False), ("Method", False),
    ("this paper", False), (" our method ", False), ("BERT", True), ("F1", True), ("C++", True),
    ("Our approach", False), ("proposed method", False), ("previous works", False), ("Models", False),
    ("results", False), ("performance", False), ("three datasets", False), ("five methods", False),
    ("Theorem 1.1", False), ("Algorithm 1", False), ("Table 2", False), ("Section 3", False), ("Fig. 4", False),
    ("Lemma 2", False), ("arXiv:2409.15629v1", False), ("Sennrich and Haddow (2016)", False),
    ("R 2", False), ("x t", False), ("\u03a6 n", False), ("K A,B", False), ("f : R m \u2192 M", False), ("E(\u03bb)", False),
    ("ResNet-50", True), ("3D U-Net", True), ("Algorithm X", True), ("Table-to-text generation", True),
    ("Transformer models", True), ("SI-SDRi", True),
])
def test_keep_entity(text, keep):
    assert ex.keep_entity(text) is keep


@pytest.mark.parametrize("rel_type, head, tail, ok", [
    ("USED_FOR", "Method", "Task", True), ("USED_FOR", "Dataset", "Model", True),
    ("USED_FOR", "Metric", "Task", False), ("USED_FOR", "Method", "Dataset", False),
    ("EVALUATED_ON", "Model", "Metric", True), ("EVALUATED_ON", "Method", "Dataset", True),
    ("EVALUATED_ON", "Dataset", "Task", False),
    ("COMPARED_WITH", "Method", "Model", True), ("COMPARED_WITH", "Model", "Dataset", False),
    ("TRAINED_ON", "Model", "Dataset", True), ("TRAINED_ON", "Metric", "Task", False),
    ("TRAINED_ON", "Model", "Task", False),
    ("PART_OF", "Method", "Model", True), ("PART_OF", "Dataset", "Dataset", True),
    ("PART_OF", "Task", "Metric", False),
    ("SUBCLASS_OF", "Model", "Method", True), ("SUBCLASS_OF", "Dataset", "Task", False),
])
def test_allowed_domain_range(rel_type, head, tail, ok):
    assert ex.allowed(rel_type, head, tail) is ok


def test_to_mentions_maps_to_paper_offsets_and_filters():
    base = TEXT.index("The method")
    c = chunk(start=base)
    ents = [ent("method", "Method", base=base), ent("works", "Unknown", base=base),
            ent("test", "Task", base=base)]
    out = ex.to_mentions(c, ents, SENTS, TEXT)
    assert [(m["text"], m["label"]) for m in out] == [("test", "Task")]
    m = out[0]
    assert TEXT[m["start"]:m["end"]] == "test"
    assert (m["paper_id"], m["chunk_idx"], m["score"]) == (7, 0, 0.9)
    assert m["quote"] == "Later we test it again."


def test_mention_quote_is_capped():
    long = "We use BERT " + "x" * 300 + "."
    out = ex.to_mentions(chunk(end=len(long)) | {"text": long},
                         [ent("BERT", "Model", source=long)], split_sentences(long, 0, len(long)), long)
    assert len(out[0]["quote"]) == config.MAX_QUOTE
    assert "BERT" in out[0]["quote"]


@given(st.integers(0, 500), st.integers(0, 50), st.integers(2, 20))
def test_mention_offsets_always_slice_back(chunk_start, local_start, length):
    text = "z" * chunk_start + "a" * (local_start + length + 5) + "."
    local = text[chunk_start:]
    e = {"start": local_start, "end": local_start + length, "text": local[local_start:local_start + length],
         "label": "Model", "score": 0.5}
    c = {"paper_id": 1, "chunk_idx": 0, "start": chunk_start, "end": len(text), "text": local}
    m = ex.to_mentions(c, [e], [(0, len(text))], text)[0]
    assert text[m["start"]:m["end"]] == m["text"]


def test_to_relations_maps_types_filters_and_keeps_best():
    rels = [rel("BERT", "Model", "trained on", "SQuAD", "Dataset", 0.6),
            rel("BERT", "Model", "trained on", "SQuAD", "Dataset", 0.95),
            rel("BERT", "Model", "evaluated on", "F1", "Metric", 0.8),
            rel("F1", "Metric", "trained on", "SQuAD", "Task", 0.99),
            rel("BERT", "Model", "related to", "SQuAD", "Dataset", 0.99),
            rel("method", "Method", "used for", "SQuAD", "Task", 0.99)]
    out = ex.to_relations(chunk(), rels, SENTS, TEXT)
    assert sorted((r["head_text"], r["rel"], r["tail_text"], r["score"]) for r in out) == [
        ("BERT", "EVALUATED_ON", "F1", 0.8), ("BERT", "TRAINED_ON", "SQuAD", 0.95)]
    r = next(r for r in out if r["rel"] == "TRAINED_ON")
    assert TEXT[r["head_start"]:r["head_end"]] == "BERT"
    assert TEXT[r["tail_start"]:r["tail_end"]] == "SQuAD"
    assert (r["head_label"], r["tail_label"]) == ("Model", "Dataset")


def test_relation_quote_spans_first_to_last_sentence():
    rels = [rel("SQuAD", "Dataset", "part of", "test", "Dataset")]
    out = ex.to_relations(chunk(), rels, SENTS, TEXT)
    assert out[0]["quote"] == TEXT.strip()


def test_same_triple_in_two_chunks_keeps_both():
    r = [rel("BERT", "Model", "trained on", "SQuAD", "Dataset")]
    a = ex.to_relations(chunk(chunk_idx=0), r, SENTS, TEXT)
    b = ex.to_relations(chunk(chunk_idx=1), r, SENTS, TEXT)
    assert [x["chunk_idx"] for x in a + b] == [0, 1]


def test_make_chunks_numbers_across_paper_and_tiles_sections(papers):
    for p in papers:
        chunks = ex.make_chunks(p)
        assert [c["chunk_idx"] for c in chunks] == list(range(len(chunks)))
        for c in chunks:
            assert c["text"] == p["text"][c["start"]:c["end"]]
            assert c["paper_id"] == p["corpus_id"]
        for i, s in enumerate(p["sections"]):
            own = [c for c in chunks if c["section_idx"] == i]
            assert "".join(c["text"] for c in own) == p["text"][s["start"]:s["end"]]
            assert {c["section_type"] for c in own} == {s["type"]}


def test_chunk_idx_counts_across_the_whole_paper():
    long_section = " ".join(f"w{i}" for i in range(700)) + "."
    text = long_section + "  Short tail."
    paper = {"corpus_id": 9, "text": text,
             "sections": [{"type": "abstract", "start": 0, "end": len(long_section)},
                          {"type": "method", "start": len(long_section) + 2, "end": len(text)}]}
    chunks = ex.make_chunks(paper)
    assert [(c["chunk_idx"], c["section_idx"]) for c in chunks] == [(0, 0), (1, 0), (2, 0), (3, 1)]


class FakeGliner:
    """Finds fixed phrases; links every ordered pair with 'used for' and 'evaluated on'."""
    VOCAB = {"sparse attention": "Method", "node classification": "Task",
             "citation benchmarks": "Dataset", "transformer": "Model", "graphs": "Dataset"}

    def __init__(self):
        self.calls = []

    def inference(self, texts, labels, relations, threshold, relation_threshold, flat_ner,
                  batch_size, return_relations):
        self.calls.append(list(texts))
        assert flat_ner and return_relations and labels == config.ENTITY_LABELS
        all_ents, all_rels = [], []
        for t in texts:
            ents = [{"start": t.index(w), "end": t.index(w) + len(w), "text": w, "label": lab, "score": 0.9}
                    for w, lab in self.VOCAB.items() if w in t]
            rels = [{"head": {**h, "type": h["label"]}, "tail": {**x, "type": x["label"]},
                     "relation": phrase, "score": 0.8}
                    for h in ents for x in ents if h is not x for phrase in ("used for", "evaluated on")]
            all_ents.append(ents)
            all_rels.append(rels)
        return all_ents, all_rels


class FutureWorkNLI:
    """Entailment 0.9 for the future_work hypothesis, 0.1 for every other one."""

    def predict(self, pairs, apply_softmax, batch_size):
        return [[0.0, 0.9 if h == config.HYPOTHESES["future_work"] else 0.1, 0.0] for _, h in pairs]


def test_run_gliner_sorts_by_length_and_maps_back(papers):
    chunks = [c for p in papers for c in ex.make_chunks(p)]
    model = FakeGliner()
    ents, rels = ex.run_gliner(model, chunks, batch_size=4)
    assert len(model.calls) == 1
    assert [len(t) for t in model.calls[0]] == sorted(len(c["text"]) for c in chunks)
    for c, e in zip(chunks, ents):
        assert all(c["text"][x["start"]:x["end"]] == x["text"] for x in e)


@pytest.mark.parametrize("n, parts", [(4000, 2), (4001, 3), (1, 1), (0, 0)])
def test_part_ranges(n, parts):
    ranges = ex.part_ranges(n, 2000)
    assert len(ranges) == parts
    assert [hi - lo for _, lo, hi in ranges] == [min(2000, n - lo) for _, lo, _ in ranges]


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "EXTRACT_DIR", tmp_path / "extract")
    monkeypatch.setattr(config, "PART_SIZE", 2)
    return tmp_path / "extract"


def part_files(out, k):
    return [out / f"part-{k:04d}.{name}.parquet" for name in ex.PARTS]


def test_extract_all_writes_parts_then_marker_and_resumes(papers, out, capsys):
    model = FakeGliner()
    assert ex.extract_all(papers, model, FutureWorkNLI(), batch_size=4) == {"processed": 2, "skipped": 0, "failed": 0}
    for k in (0, 1):
        files, done = part_files(out, k), out / f"part-{k:04d}.done"
        assert all(f.exists() for f in files) and done.exists()
        assert max(f.stat().st_mtime_ns for f in files) <= done.stat().st_mtime_ns
    text = {p["corpus_id"]: p["text"] for p in papers}
    claims = pq.read_table(out / "part-0000.claims.parquet")
    assert claims.schema == ex.CLAIM_SCHEMA
    rows = claims.to_pylist()
    assert [(r["paper_id"], r["type"], r["text"]) for r in rows] == \
        [(1, "future_work", "In future work we plan to extend it to dynamic graphs.")]
    chunks = pq.read_table(out / "part-0000.chunks.parquet").to_pylist()
    c = next(c for c in chunks if c["paper_id"] == 1 and c["chunk_idx"] == rows[0]["chunk_idx"])
    assert c["start"] <= rows[0]["start"] < rows[0]["end"] <= c["end"]
    assert text[1][rows[0]["start"]:rows[0]["end"]] == rows[0]["text"]
    assert all(r["score"] >= config.CLAIM_THRESHOLD for r in rows)
    mentions = pq.read_table(out / "part-0000.mentions.parquet").to_pylist()
    assert mentions and all(text[m["paper_id"]][m["start"]:m["end"]] == m["text"] for m in mentions)
    rels = pq.read_table(out / "part-0000.relations.parquet").to_pylist()
    assert rels and {r["rel"] for r in rels} <= set(config.RELATIONS.values())
    assert "words/s" in capsys.readouterr().out

    model.calls.clear()
    assert ex.extract_all(papers, model, FutureWorkNLI(), batch_size=4) == {"processed": 0, "skipped": 2, "failed": 0}
    assert model.calls == []


class Killed(Exception):
    pass


def test_crash_mid_part_leaves_no_final_files_and_no_marker(papers, out, monkeypatch):
    real, written = pq.write_table, []

    def crash_on_third(table, where, **kw):
        if len(written) == 2:
            raise Killed
        written.append(where)
        real(table, where, **kw)

    monkeypatch.setattr(ex.pq, "write_table", crash_on_third)
    with pytest.raises(Killed):
        ex.extract_all(papers, FakeGliner(), FutureWorkNLI(), batch_size=4)
    assert not any(f.exists() for f in part_files(out, 0))
    assert not (out / "part-0000.done").exists()


def test_crash_during_renames_leaves_no_marker(papers, out, monkeypatch):
    real, renamed = os.replace, []

    def crash_on_second_rename(src, dst):
        if renamed:
            raise Killed
        renamed.append(dst)
        real(src, dst)

    monkeypatch.setattr(ex.os, "replace", crash_on_second_rename)
    with pytest.raises(Killed):
        ex.extract_all(papers, FakeGliner(), FutureWorkNLI(), batch_size=4)
    assert not (out / "part-0000.done").exists()


def test_disk_full_exits_nonzero_naming_the_file_and_rerun_redoes_only_that_part(papers, out, monkeypatch):
    real, calls = pq.write_table, []

    def full_on_second_part(table, where, **kw):
        calls.append(where)
        if "part-0001" in str(where):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        real(table, where, **kw)

    monkeypatch.setattr(ex.pq, "write_table", full_on_second_part)
    with pytest.raises(SystemExit) as exc:
        ex.extract_all(papers, FakeGliner(), FutureWorkNLI(), batch_size=4)
    assert exc.value.code != 0 and "part-0001" in str(exc.value.code)
    assert (out / "part-0000.done").exists() and not (out / "part-0001.done").exists()

    monkeypatch.setattr(ex.pq, "write_table", real)
    assert ex.extract_all(papers, FakeGliner(), FutureWorkNLI(), batch_size=4) == {"processed": 1, "skipped": 1, "failed": 0}


def test_malformed_paper_is_counted_and_the_run_continues(papers, out, capsys):
    broken = [dict(papers[0], sections=None), *papers[1:]]
    stats = ex.extract_all(broken, FakeGliner(), FutureWorkNLI(), batch_size=4)
    assert stats == {"processed": 2, "skipped": 0, "failed": 1}
    ids = set(pq.read_table(out / "part-0000.chunks.parquet").column("paper_id").to_pylist())
    assert ids == {papers[1]["corpus_id"]}
    assert "corpus_id 1: TypeError" in capsys.readouterr().out


def test_failed_chunk_is_counted_and_the_run_continues(papers, out, capsys):
    class NoLabelOnShortestChunk(FakeGliner):
        def inference(self, texts, **kw):
            ents, rels = super().inference(texts, **kw)
            return [[{"start": 0, "end": 1, "text": "x", "score": 0.9}], *ents[1:]], rels

    stats = ex.extract_all(papers, NoLabelOnShortestChunk(), FutureWorkNLI(), batch_size=4)
    assert stats == {"processed": 2, "skipped": 0, "failed": 2}
    assert pq.read_table(out / "part-0000.mentions.parquet").num_rows > 0
    assert "KeyError: 'label'" in capsys.readouterr().out


def test_load_table_keeps_the_first_copy_of_a_duplicated_paper(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path)
    pq.write_table(pa.table({"corpus_id": [1, 2], "text": ["a", "b"]}), tmp_path / "000000000000.parquet")
    pq.write_table(pa.table({"corpus_id": [2, 3, 4], "text": ["b2", "c", "d"]}), tmp_path / "000000000001.parquet")
    assert ex.load_table(3, ["corpus_id", "text"]).to_pydict() == {"corpus_id": [1, 2, 3], "text": ["a", "b", "c"]}


def test_nli_batch_size_reaches_the_model(papers, out):
    seen = []

    class RecordingNLI(FutureWorkNLI):
        def predict(self, pairs, apply_softmax, batch_size):
            seen.append(batch_size)
            return super().predict(pairs, apply_softmax, batch_size)

    ex.extract_all(papers, FakeGliner(), RecordingNLI(), batch_size=4, nli_batch_size=7)
    assert seen and set(seen) == {7}


def test_a_partial_part_is_redone_when_more_of_its_papers_are_needed(papers, out, monkeypatch):
    monkeypatch.setattr(config, "PART_SIZE", 5)
    run = lambda ps: ex.extract_all(ps, FakeGliner(), FutureWorkNLI(), batch_size=4)
    assert run(papers[:2]) == {"processed": 1, "skipped": 0, "failed": 0}
    assert run(papers) == {"processed": 1, "skipped": 0, "failed": 0}
    assert set(pq.read_table(out / "part-0000.chunks.parquet").column("paper_id").to_pylist()) == {1, 2, 3, 4}
    assert run(papers[:3]) == {"processed": 0, "skipped": 1, "failed": 0}


def test_workers_split_the_parts_and_together_finish_them(papers, out, monkeypatch):
    monkeypatch.setattr(config, "PART_SIZE", 1)
    run = lambda worker: ex.extract_all(papers, FakeGliner(), FutureWorkNLI(), batch_size=4, worker=worker)
    assert run((0, 2)) == {"processed": 2, "skipped": 0, "failed": 0}
    assert sorted(p.name for p in out.glob("*.done")) == ["part-0000.done", "part-0002.done"]
    assert run((1, 2)) == {"processed": 2, "skipped": 0, "failed": 0}
    assert run((0, 1)) == {"processed": 0, "skipped": 4, "failed": 0}


@pytest.mark.parametrize("arg, expected", [("0/1", (0, 1)), ("3/4", (3, 4))])
def test_parse_worker(arg, expected):
    assert ex.parse_worker(arg) == expected


@pytest.mark.parametrize("arg", ["4/4", "-1/4", "1/0", "a/b", "2", "1/2/3"])
def test_parse_worker_rejects(arg):
    with pytest.raises(argparse.ArgumentTypeError):
        ex.parse_worker(arg)
