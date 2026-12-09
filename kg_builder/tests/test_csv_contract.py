import csv
import gzip
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

import build_graph as bg
import config
from textutils import clean

NODE_LABELS = {"papers": "Work:Paper", "external_works": "Work:ExternalWork", "authors": "Author",
               "sections": "Section", "chunks": "Chunk", "entities": None, "claims": "Claim", "themes": "Theme"}
REL_TYPES = {"authored": "AUTHORED", "cites": "CITES", "coupled": "COUPLED", "has_section": "HAS_SECTION",
             "has_chunk": "HAS_CHUNK", "next_chunk": "NEXT_CHUNK", "mentioned_in": "MENTIONED_IN",
             "mentions": "MENTIONS", "entity_rels": None, "co_mentioned": "CO_MENTIONED", "makes": "MAKES",
             "evidenced_by": "EVIDENCED_BY", "about": "ABOUT", "in_theme": "IN_THEME", "parent_of": "PARENT_OF"}
NODES, RELS = set(NODE_LABELS), set(REL_TYPES)
TITLE = 'A "Quoted", Title\nwith a\ttab'


def one_hot(texts):
    """Every distinct string on its own axis. The fixture has no name in 2+ papers, so nothing is clustered."""
    axes = {t: i for i, t in enumerate(dict.fromkeys(texts))}
    out = np.zeros((len(texts), len(axes)), dtype=np.float32)
    out[np.arange(len(texts)), [axes[t] for t in texts]] = 1.0
    return out


def no_communities(emb, threshold, min_community_size):
    raise AssertionError("the export fixture should never need clustering")


@pytest.fixture(scope="module")
def built(papers, extract_frames):
    """Built once per module: building and exporting costs about 0.2 s, and most tests only read the result."""
    papers = [dict(p) for p in papers]
    papers[0]["title"] = TITLE
    papers[1]["authors"] = ["Zoë Müller", "张伟", "A. Author"]
    return bg.build_frames(pd.DataFrame(papers), extract_frames, one_hot, no_communities)


@pytest.fixture
def frames(built):
    return {name: df.copy() for name, df in built.items()}


@pytest.fixture(scope="module")
def out(built, tmp_path_factory):
    path = tmp_path_factory.mktemp("out")
    bg.export(built, path)
    return path


@pytest.fixture(scope="module")
def healthy_files(built):
    return {name: bg.sanitize(df) for name, df in bg.graph_files(built).items()}


def read_path(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def read(out, name):
    return read_path(out / f"{name}.csv.gz")


def column(out, name, field):
    header, rows = read(out, name)
    i = header.index(field)
    return [r[i] for r in rows]


def test_exactly_23_gzip_files_8_nodes_15_relationships(out):
    assert (len(NODES), len(RELS)) == (8, 15)
    assert sorted(p.name for p in out.iterdir()) == sorted(f"{n}.csv.gz" for n in NODES | RELS)
    assert all((out / f"{n}.csv.gz").read_bytes()[:2] == b"\x1f\x8b" for n in NODES | RELS)


def test_import_script_loads_every_exported_file_with_its_label():
    script = (Path(__file__).parent.parent / "import.sh").read_text(encoding="utf-8")
    args = re.findall(r"--(nodes|relationships)=(?:([\w:]+)=)?/import/(\w+)\.csv\.gz", script)
    assert len(args) == 23
    assert {name: (kind, label or None) for kind, label, name in args} == \
        {**{n: ("nodes", lab) for n, lab in NODE_LABELS.items()},
         **{n: ("relationships", t) for n, t in REL_TYPES.items()}}
    assert "--bad-tolerance=0" in script


def test_node_files_have_one_id_and_relationship_files_two_endpoints(out):
    for name in NODES | RELS:
        header, _ = read(out, name)
        ids = [f for f in header if ":ID(" in f]
        ends = [f for f in header if f.startswith((":START_ID(", ":END_ID("))]
        assert (len(ids), len(ends)) == ((1, 0) if name in NODES else (0, 2)), name


def test_text_fields_have_no_raw_newlines_tabs_or_nul_and_quotes_round_trip(out):
    for name in NODES | RELS:
        raw = (out / f"{name}.csv.gz").read_bytes()
        assert b"\x00" not in gzip.decompress(raw)
        _, rows = read(out, name)
        assert [v for r in rows for v in r if any(c in v for c in "\n\r\t\x00")] == [], name
    titles = dict(zip(column(out, "papers", "work_id:ID(Work)"), column(out, "papers", "title")))
    assert titles["s2:1"] == clean(TITLE) == 'A "Quoted", Title with a tab'


def test_row_counts(out):
    counts = {name: len(read(out, name)[1]) for name in NODES | RELS}
    assert counts == {
        "papers": 4, "external_works": 2, "authors": 4, "sections": 13, "chunks": 13, "entities": 10,
        "claims": 2, "themes": 4, "authored": 9, "cites": 7, "coupled": 0, "has_section": 13, "has_chunk": 13,
        "next_chunk": 9, "mentioned_in": 10, "mentions": 11, "entity_rels": 2, "co_mentioned": 0, "makes": 2,
        "evidenced_by": 2, "about": 3, "in_theme": 8, "parent_of": 2}


def test_non_ascii_author_names_survive(out):
    authors = dict(zip(column(out, "authors", "author_id:ID(Author)"), column(out, "authors", "name")))
    assert authors["a:zoë müller"] == "Zoë Müller" and authors["a:张伟"] == "张伟"
    authored = list(zip(column(out, "authored", ":START_ID(Author)"), column(out, "authored", ":END_ID(Work)"),
                        column(out, "authored", "position:int")))
    assert [a for a in authored if a[1] == "s2:2"] == [("a:zoë müller", "s2:2", "0"), ("a:张伟", "s2:2", "1"),
                                                         ("a:a. author", "s2:2", "2")]


def test_next_chunk_links_consecutive_chunks_of_one_paper(out):
    pairs = list(zip(column(out, "next_chunk", ":START_ID(Chunk)"), column(out, "next_chunk", ":END_ID(Chunk)")))
    assert ("s2:1#c0", "s2:1#c1") in pairs and ("s2:1#c4", "s2:2#c0") not in pairs
    assert all(a.split("#")[0] == b.split("#")[0] and int(b.split("#c")[1]) == int(a.split("#c")[1]) + 1
               for a, b in pairs)


def test_mentioned_in_keeps_the_best_mention_per_entity_and_paper(frames):
    m = frames["mentions"]
    late = (m["text"] == "sparse attention") & (m["start"] == m.loc[m["text"] == "sparse attention", "start"].max())
    frames["mentions"].loc[late, "score"] = 0.99
    mi = bg.graph_files(frames)["mentioned_in"]
    best = mi[mi[":START_ID(Entity)"] == "e:sparse attention"]
    assert len(best) == 1 and best["start:int"].item() == m.loc[late, "start"].item()
    assert best["score:float"].item() == pytest.approx(0.99)


def test_author_names_that_normalize_to_nothing_are_dropped(frames):
    frames["papers"].at[0, "authors"] = ["...", "A. Author"]
    au = bg.graph_files(frames)["authors"]["author_id:ID(Author)"]
    assert "a:" not in set(au) and "a:a. author" in set(au)


def test_author_strings_keep_only_the_name_line(frames):
    frames["papers"].at[0, "authors"] = ["Janik Benzin janik.benzin@tum.de \nTU Munich\nGermany", "22 2" * 3000,
                                         "A. Author"]
    names = bg.graph_files(frames)["authors"].set_index("author_id:ID(Author)")["name"]
    assert names["a:janik benzin"] == "Janik Benzin"
    assert names.index.str.len().max() <= 2 + config.MAX_AUTHOR_CHARS


def test_mentions_hold_each_chunk_entity_pair_once(frames):
    frames["mentions"] = pd.concat([frames["mentions"], frames["mentions"].iloc[:1]])
    pairs = bg.graph_files(frames)["mentions"]
    assert len(pairs) == 11 and not pairs.duplicated().any()


def test_entity_relations_carry_paper_and_chunk_keys(out):
    assert all(re.fullmatch(r"s2:\d+", p) for p in column(out, "entity_rels", "paper_id"))
    assert all(re.fullmatch(r"s2:\d+#c\d+", c) for c in column(out, "entity_rels", "chunk_id"))


def add(files, name, row):
    files[name] = pd.concat([files[name], pd.DataFrame([row])], ignore_index=True)


def set_first(files, name, col, value):
    files[name] = files[name].copy()
    files[name][col] = files[name][col].astype(object)
    files[name].loc[files[name].index[0], col] = value


BREAKS = {
    "dangling END_ID": lambda f: add(f, "about", {":START_ID(Claim)": "s2:1#k0", ":END_ID(Entity)": "e:nope"}),
    "dangling START_ID": lambda f: add(f, "cites", {":START_ID(Work)": "s2:999", ":END_ID(Work)": "s2:1",
                                                    "method": "doi"}),
    "duplicate node id": lambda f: f.update(entities=pd.concat([f["entities"], f["entities"].iloc[:1]])),
    "duplicate id across files of one space": lambda f: add(f, "external_works", {"work_id:ID(Work)": "s2:1"}),
    "empty id": lambda f: add(f, "themes", {"theme_id:ID(Theme)": "", "label": "x", "level:int": 1, "size:int": 1}),
    "unknown relationship type": lambda f: set_first(f, "entity_rels", ":TYPE", "LIKES"),
    "unknown entity label": lambda f: set_first(f, "entities", ":LABEL", "Entity;Person"),
    "unknown claim type": lambda f: set_first(f, "claims", "type", "opinion"),
    "unknown section type": lambda f: set_first(f, "sections", "section_type", "related_work"),
    "unknown citation method": lambda f: set_first(f, "cites", "method", "guess"),
    "NUL byte": lambda f: set_first(f, "chunks", "text", "bad\x00text"),
    "NUL byte in a pyarrow string column": lambda f: f.update(chunks=f["chunks"].assign(text=f["chunks"]["text"] + "\x00")),
    "bad header": lambda f: f.update(chunks=f["chunks"].rename(columns={"start:int": "start:integer"})),
}


def test_validate_export_accepts_the_healthy_files(healthy_files):
    assert bg.validate_export(healthy_files) is None


@pytest.mark.parametrize("break_it", BREAKS.values(), ids=BREAKS.keys())
def test_validate_export_rejects(healthy_files, break_it):
    files = dict(healthy_files)
    break_it(files)
    with pytest.raises(ValueError):
        bg.validate_export(files)


def test_export_validates_before_writing_anything(frames, tmp_path):
    frames["about"] = pd.concat([frames["about"], pd.DataFrame([{"claim_id": "s2:1#k0", "entity_id": "e:nope"}])])
    with pytest.raises(ValueError):
        bg.export(frames, tmp_path)
    assert list(tmp_path.iterdir()) == []


@settings(max_examples=25, deadline=None)
@given(st.text())
def test_any_title_reads_back_as_its_cleaned_form(title):
    df = pd.DataFrame({"work_id:ID(Work)": ["s2:1"], "title": [title]})
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "t.csv.gz"
        bg.write_csv(bg.sanitize(df), path)
        _, rows = read_path(path)
    assert rows == [["s2:1", clean(title)]]
