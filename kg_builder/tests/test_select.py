import shutil
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hypothesis import given, strategies as st

import config
import select_papers as sp
from textutils import clean


def test_select_row_keeps_cs_english_papers_with_abstract(raw_rows):
    assert [r["corpus_id"] for r in raw_rows if sp.select_row(r) is not None] == [1, 2, 3, 4]


@pytest.mark.parametrize("heading, expected", [
    ("I. INTRODUCTION", "introduction"),
    ("III) Introduction", "introduction"),
    ("3 Proposed Method", "method"),
    ("2. Methods", "method"),
    ("Experimental Results and Discussion", "experiment"),
    ("Results", "experiment"),
    ("Future work", "conclusion"),
    ("5 Conclusion and Future Work", "conclusion"),
    ("II. RELATED WORK", None),
    ("Figure 1 :", None),
    ("Table 2: scores", None),
    ("4 Table of model results", None),
    ("4.2.1 method " + "x" * 73, "method"),
    ("π 0 ∆", None),
])
def test_section_type(heading, expected):
    assert sp.section_type(heading) == expected


@pytest.mark.parametrize("n, expected", [(79, "method"), (80, "method"), (81, None)])
def test_heading_length_limit(n, expected):
    heading = "method " + "x" * (n - 7)
    assert len(heading) == n
    assert sp.section_type(heading) == expected


def test_heading_limit_comes_from_config(monkeypatch):
    heading = "method " + "x" * 50
    assert sp.section_type(heading) == "method"
    monkeypatch.setattr(config, "MAX_HEADING", 20)
    assert sp.section_type(heading) is None


def test_sections_slice_back_to_cleaned_content(raw_rows):
    for raw in raw_rows:
        rec = sp.select_row(raw)
        if rec is None:
            continue
        text, secs = rec["text"], rec["sections"]
        typed = [s for s in raw["sections"] if sp.section_type(s["title"]) and clean(s["content"]).strip()]
        assert [s["type"] for s in secs] == ["abstract"] + [sp.section_type(s["title"]) for s in typed]
        expected = [clean(raw["abstract"]).strip()] + [clean(s["content"]).strip() for s in typed]
        assert [text[s["start"]:s["end"]] for s in secs] == expected
        assert "\n" not in text and "\x00" not in text and "\t" not in text


def test_missing_ids_are_null_not_the_string_none(raw_rows):
    rec = sp.select_row(raw_rows[3])
    assert (rec["doi"], rec["arxiv_id"], rec["acl_id"]) == (None, None, None)


ABSTRACT = "Short abstract."


@pytest.mark.parametrize("total, expected_len", [(15_999, 15_999), (16_000, 16_000), (16_001, 28)])
def test_text_cap_cuts_at_last_sentence_end(total, expected_len):
    content = "First part. " + "y" * (total - len(ABSTRACT) - 2 - 12 - 1) + "."
    text, secs = sp.build_text(ABSTRACT, [{"title": "Introduction", "content": content}])
    assert len(text) == expected_len
    assert text.endswith(".")
    assert content.startswith(text[secs[1]["start"]:secs[1]["end"]])


@pytest.mark.parametrize("gap", [2, 1, 0])
def test_no_section_starts_at_or_past_the_cap(gap):
    content = "x" * (config.MAX_CHARS - gap - len(ABSTRACT) - 2)
    text, secs = sp.build_text(ABSTRACT, [{"title": "Introduction", "content": content},
                                          {"title": "Results", "content": "More text here."}])
    assert len(text) == config.MAX_CHARS - gap
    assert [s["type"] for s in secs] == ["abstract", "introduction"]


def test_text_cap_hard_cuts_without_sentence_end():
    text, secs = sp.build_text(ABSTRACT, [{"title": "Introduction", "content": "z" * 20_000}])
    assert len(text) == config.MAX_CHARS
    assert secs[1]["end"] == config.MAX_CHARS


@given(st.text(alphabet="ab .\n\t", max_size=300),
       st.lists(st.text(alphabet="ab .\n", max_size=8000), max_size=5))
def test_build_text_offsets_always_slice_back(abstract, contents):
    text, secs = sp.build_text(abstract, [{"title": "Introduction", "content": c} for c in contents])
    assert len(text) <= config.MAX_CHARS
    cleaned = [clean(abstract).strip()] + [clean(c).strip() for c in contents if clean(c).strip()]
    for i, s in enumerate(secs):
        piece = text[s["start"]:s["end"]]
        if i == len(secs) - 1:
            assert cleaned[i].startswith(piece)
        else:
            assert piece == cleaned[i]


@pytest.fixture
def hub(tmp_path, monkeypatch, raw_rows):
    src = tmp_path / "hub"
    src.mkdir()
    names = [f"{i:012d}.parquet" for i in range(3)]
    for name, rows in zip(names, [raw_rows[:2], raw_rows[2:4], raw_rows[4:]]):
        pq.write_table(pa.Table.from_pylist(rows), src / name)
    calls = []

    def download(repo_id, filename, repo_type, local_dir):
        calls.append(filename)
        dest = Path(local_dir) / filename
        shutil.copy(src / filename, dest)
        return str(dest)

    monkeypatch.setattr(sp, "hf_hub_download", download)
    monkeypatch.setattr(sp.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "PAPERS_DIR", tmp_path / "papers")
    monkeypatch.setattr(config, "TMP_DIR", tmp_path / "tmp")
    return SimpleNamespace(names=names, calls=calls, download=download)


def selected_ids():
    paths = sorted(config.PAPERS_DIR.glob("*.parquet"))
    return pa.concat_tables([pq.read_table(p) for p in paths]).column("corpus_id").to_pylist()


def test_run_selects_writes_every_shard_and_resumes(hub):
    assert sp.run(hub.names, max_papers=100, workers=2) == \
        {"processed": 3, "skipped": 0, "failed": 0, "papers": 4}
    assert selected_ids() == [1, 2, 3, 4]
    assert pq.ParquetFile(config.PAPERS_DIR / hub.names[2]).metadata.num_rows == 0
    assert pq.read_schema(config.PAPERS_DIR / hub.names[2]) == sp.OUT_SCHEMA
    assert list(config.TMP_DIR.glob("*.parquet")) == []

    hub.calls.clear()
    assert sp.run(hub.names, max_papers=100, workers=2) == \
        {"processed": 0, "skipped": 3, "failed": 0, "papers": 4}
    assert hub.calls == []
    assert selected_ids() == [1, 2, 3, 4]


def test_run_stops_after_the_batch_that_reaches_n(hub):
    assert sp.run(hub.names, max_papers=2, workers=1) == \
        {"processed": 1, "skipped": 0, "failed": 0, "papers": 2}


def test_null_ids_survive_parquet(hub):
    sp.run(hub.names[1:2], max_papers=100, workers=1)
    t = pq.read_table(config.PAPERS_DIR / hub.names[1])
    assert t.column("doi").to_pylist() == [None, None]


@pytest.mark.parametrize("failures, processed, failed", [(1, 1, 0), (2, 1, 0), (3, 0, 1)])
def test_download_retries_three_times_then_skips(hub, monkeypatch, failures, processed, failed):
    attempts = []

    def flaky(**kw):
        attempts.append(kw["filename"])
        if len(attempts) <= failures:
            raise OSError("429 Client Error: Too Many Requests")
        return hub.download(**kw)

    monkeypatch.setattr(sp, "hf_hub_download", flaky)
    stats = sp.run(hub.names[:1], max_papers=100, workers=1)
    assert len(attempts) == min(failures + 1, 3)
    assert (stats["processed"], stats["failed"]) == (processed, failed)
    assert (config.PAPERS_DIR / hub.names[0]).exists() == (processed == 1)


def test_failed_shard_does_not_stop_the_batch(hub, monkeypatch):
    def first_always_fails(**kw):
        if kw["filename"] == hub.names[0]:
            raise OSError("connection reset")
        return hub.download(**kw)

    monkeypatch.setattr(sp, "hf_hub_download", first_always_fails)
    assert sp.run(hub.names, max_papers=100, workers=3) == \
        {"processed": 2, "skipped": 0, "failed": 1, "papers": 2}


def test_malformed_paper_is_counted_and_skipped(hub, monkeypatch, capsys):
    real = sp.select_row

    def breaks_on_paper_1(row):
        if row["corpus_id"] == 1:
            raise KeyError("sections")
        return real(row)

    monkeypatch.setattr(sp, "select_row", breaks_on_paper_1)
    sp.run(hub.names[:1], max_papers=100, workers=1)
    assert selected_ids() == [2]
    out = capsys.readouterr().out
    assert "skipped 1 malformed" in out
    assert "corpus_id 1" in out and "KeyError: 'sections'" in out
