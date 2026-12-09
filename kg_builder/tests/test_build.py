import hashlib
import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import build_graph as bg
import config


@pytest.mark.parametrize("raw, expected", [
    ("https://doi.org/10.1000/P2.", "10.1000/p2"),
    ("http://dx.doi.org/10.1000/P2", "10.1000/p2"),
    ("doi:10.1145/3292500.3330701;", "10.1145/3292500.3330701"),
    ("10.1000/ABC)", "10.1000/abc"),
])
def test_norm_doi(raw, expected):
    assert bg.norm_doi(raw) == expected


def test_find_doi_prefers_field_then_text():
    assert bg.find_doi({"doi": "10.1000/X", "text": "see 10.2000/y"}) == "10.1000/x"
    assert bg.find_doi({"doi": None, "text": 'Some paper. doi:10.2000/Y. "x"'}) == "10.2000/y"
    assert bg.find_doi({"doi": None, "text": "No identifier here."}) is None


@pytest.mark.parametrize("text, expected", [
    ("arXiv:1810.04805v2", "1810.04805"),
    ("Preprint, arxiv 2101.00001", "2101.00001"),
    ("cs/0101001 arXiv", "cs/0101001"),
    ("hep-th/9901001 [arXiv]", "hep-th/9901001"),
    ("Proceedings 1810.04805 (no preprint server named)", None),
    ("arXiv preprint", None),
])
def test_find_arxiv(text, expected):
    assert bg.find_arxiv(text) == expected


def test_norm_title_and_segments():
    assert bg.norm_title("A Study of  External-Things, in Depth!") == "a study of externalthings in depth"
    assert bg.title_segments("A Study of External Things in Depth. J Doe, 2019. Short bit") == \
        ["A Study of External Things in Depth"]


def t_key(title):
    return "t:" + hashlib.sha1(bg.norm_title(title).encode()).hexdigest()[:16]


def edges(cites, src):
    return sorted((r.dst, r.method) for r in cites.itertuples() if r.src == src)


def test_fixture_citations(papers):
    SHARED_T = t_key("A Study of External Things in Depth")
    cites, external = bg.resolve_citations(pd.DataFrame(papers))
    assert edges(cites, "s2:1") == sorted([("s2:2", "doi"), ("s2:3", "arxiv"), ("s2:4", "title"),
                                           ("doi:10.9999/ext1", "doi"), (SHARED_T, "title")])
    assert edges(cites, "s2:2") == sorted([("doi:10.9999/ext1", "doi"), (SHARED_T, "title")])
    assert edges(cites, "s2:3") == [] and edges(cites, "s2:4") == []
    assert not cites.duplicated(["src", "dst"]).any()
    assert set(external["work_id"]) == {"doi:10.9999/ext1", SHARED_T}
    ext = external.set_index("work_id")
    assert ext.loc["doi:10.9999/ext1", "doi"] == "10.9999/ext1"
    assert ext.loc[SHARED_T, "title"] == "A Study of External Things in Depth"


def paper(cid, refs, title="Unrelated Title Words Here", doi=None, arxiv=None):
    return {"corpus_id": cid, "title": title, "doi": doi, "arxiv_id": arxiv,
            "references": [{"text": t, "doi": d} for t, d in refs]}


def test_doi_beats_arxiv_and_title():
    target = paper(2, [], title="Deep Residual Learning for Images", doi="10.5/r", arxiv="1512.03385")
    ref = ("Deep Residual Learning for Images. arXiv:1512.03385", "10.5/R")
    cites, _ = bg.resolve_citations(pd.DataFrame([paper(1, [ref]), target]))
    assert edges(cites, "s2:1") == [("s2:2", "doi")]


def test_arxiv_needs_the_word_arxiv():
    target = paper(2, [], arxiv="1512.03385")
    cites, external = bg.resolve_citations(pd.DataFrame([paper(1, [("Some text 1512.03385", None)]), target]))
    assert edges(cites, "s2:1") == []


@pytest.mark.parametrize("citers, kept", [(1, False), (2, True), (3, True)])
def test_title_only_external_needs_two_citers(citers, kept):
    ps = [paper(i, [("An Unindexed Workshop Paper Title. 2017", None)]) for i in range(1, citers + 1)]
    cites, external = bg.resolve_citations(pd.DataFrame(ps))
    key = t_key("An Unindexed Workshop Paper Title")
    assert (key in set(external["work_id"])) is kept
    assert (cites["dst"] == key).sum() == (citers if kept else 0)


def test_doi_and_arxiv_externals_kept_with_one_citer():
    cites, external = bg.resolve_citations(pd.DataFrame([
        paper(1, [("x", "10.7/only-once"), ("Preprint arXiv:2203.00001v1", None)])]))
    assert set(external["work_id"]) == {"doi:10.7/only-once", "arxiv:2203.00001"}
    assert edges(cites, "s2:1") == [("arxiv:2203.00001", "arxiv"), ("doi:10.7/only-once", "doi")]


def test_ambiguous_and_short_titles_do_not_match_subset_papers():
    same = "Graph Learning At Scale Revisited"
    ps = [paper(1, [(same + ". 2020", None), ("Deep Learning. 2015", None)]),
          paper(2, [], title=same), paper(3, [], title=same), paper(4, [], title="Deep Learning")]
    cites, _ = bg.resolve_citations(pd.DataFrame(ps))
    assert not cites["dst"].isin({"s2:2", "s2:3", "s2:4"}).any()


def cites_df(pairs):
    return pd.DataFrame([{"src": f"s2:{a}", "dst": d, "method": "doi"} for a, d in pairs])


def coupled_pairs(coupled):
    return {(r.a, r.b): (r.shared, r.weight) for r in coupled.itertuples()}


def test_fixture_coupling_weight(papers):
    cites, _ = bg.resolve_citations(pd.DataFrame(papers))
    got = coupled_pairs(bg.coupling(cites, n_papers=200))
    assert list(got) == [("s2:1", "s2:2")]
    shared, weight = got[("s2:1", "s2:2")]
    assert shared == 2 and weight == pytest.approx(2 / math.sqrt(5 * 2))


@pytest.mark.parametrize("n_shared, coupled", [(1, False), (2, True), (3, True)])
def test_shared_threshold(n_shared, coupled):
    common = [f"doi:c{i}" for i in range(n_shared)]
    pairs = [(1, d) for d in common + ["doi:x1"]] + [(2, d) for d in common + ["doi:x2"]]
    assert bool(coupled_pairs(bg.coupling(cites_df(pairs), n_papers=1000))) is coupled


@pytest.mark.parametrize("citers_of_hot, kept", [(2, True), (3, False)])
def test_popularity_cut(citers_of_hot, kept):
    pairs = [(1, "doi:a"), (2, "doi:a")] + [(i, "doi:hot") for i in range(1, citers_of_hot + 1)]
    got = coupled_pairs(bg.coupling(cites_df(pairs), n_papers=200))
    assert (("s2:1", "s2:2") in got) is kept


def hub_cites(n_partners):
    """Paper 0 shares 2 targets with each partner; partner j also cites j extra targets."""
    pairs = []
    for j in range(1, n_partners + 1):
        for t in (f"doi:{j}a", f"doi:{j}b"):
            pairs += [(0, t), (j, t)]
        pairs += [(j, f"doi:{j}x{k}") for k in range(j)]
    return cites_df(pairs)


@pytest.mark.parametrize("n_partners, expected", [(20, 20), (21, 20)])
def test_at_most_top_k_neighbours_per_paper(n_partners, expected):
    got = coupled_pairs(bg.coupling(hub_cites(n_partners), n_papers=10_000))
    hub = [p for p in got if "s2:0" in p]
    assert len(hub) == expected
    if n_partners == 21:
        assert ("s2:0", "s2:21") not in got


def test_each_pair_once_from_lower_to_higher_id():
    pairs = [(12, "doi:a"), (12, "doi:b"), (3, "doi:a"), (3, "doi:b")]
    got = bg.coupling(cites_df(pairs), n_papers=1000)
    assert list(zip(got["a"], got["b"])) == [("s2:3", "s2:12")]


def test_blocked_product_equals_unblocked():
    c = hub_cites(21)
    a = bg.coupling(c, n_papers=10_000, block_rows=1).sort_values(["a", "b"]).reset_index(drop=True)
    b = bg.coupling(c, n_papers=10_000).sort_values(["a", "b"]).reset_index(drop=True)
    assert len(a) == 20 and a.equals(b)


@pytest.mark.parametrize("raw, expected", [
    ("C++", "c++"), ("C#", "c#"), ("  BERT. ", "bert"), ("(ResNet-50)", "resnet-50"),
    ("ResNet-50)", "resnet-50"), ("(BERT", "bert"),
    ("\uff22\uff25\uff32\uff34", "bert"),
    ("graph   neural\tnetworks", "graph neural networks"), ('"F1" ;', "f1"),
    ("Latent Dirichlet Allocation (LDA)", "latent dirichlet allocation"), ("support vector machines (SVMs)",
    "support vector machines"), ("BERT (base)", "bert (base)"), ("ResNet (50 layers)", "resnet (50 layers)"),
    ("Method (A)", "method (a)"), ("(LDA)", "lda"), ("Zoe\x01Muller", "zoe muller"),
])
def test_normalize(raw, expected):
    assert bg.normalize(raw) == expected


def test_merge_near_duplicates_keyed_by_highest_df(fake_embed, fake_communities):
    df = {"bert": 3, "bert model": 2, "gpt": 4}
    assert bg.merge_names(list(df), df, fake_embed, fake_communities) == \
        {"bert": "bert", "bert model": "bert", "gpt": "gpt"}
    assert fake_communities.calls == [(config.MERGE_THRESHOLD, 2)]


def test_digit_guard_splits_clusters_with_different_numbers(fake_embed, fake_communities):
    df = {"resnet-50": 2, "resnet50": 4, "resnet-101": 3}
    assert bg.merge_names(list(df), df, fake_embed, fake_communities) == \
        {"resnet-50": "resnet50", "resnet50": "resnet50", "resnet-101": "resnet-101"}


def test_canonical_is_the_highest_df_name_even_when_longer(fake_embed, fake_communities):
    df = {"bert": 2, "bert model": 3}
    assert bg.merge_names(list(df), df, fake_embed, fake_communities) == {"bert": "bert model", "bert model": "bert model"}


@pytest.mark.parametrize("df_variant, merged", [(1, False), (2, True)])
def test_only_names_with_df_2_or_more_are_embedded(fake_embed, fake_communities, df_variant, merged):
    df = {"bert": 3, "bert model": df_variant}
    canon = bg.merge_names(list(df), df, fake_embed, fake_communities)
    assert (canon["bert model"] == "bert") is merged
    assert ("bert model" in fake_embed.seen) is merged


def mentions_of(rows):
    return pd.DataFrame([{"paper_id": p, "chunk_idx": 0, "start": 0, "end": len(t), "text": t, "label": lab,
                          "score": 0.9, "quote": t} for p, t, lab in rows])


def test_build_entities(fake_embed, fake_communities):
    m = mentions_of([(1, "BERT", "Model"), (1, "BERT", "Model"), (9, "BERT", "Model"), (3, "Bert", "Method"),
                     (2, "BERT model", "Model"), (8, "BERT model", "Model"), (2, "Method.", "Method"),
                     (4, "ResNet-50", "Model"), (5, "ResNet-50", "Model"),
                     (4, "ResNet-101", "Model"), (6, "ResNet-101", "Model"), (7, "GPT", "Model")])
    ents, out = bg.build_entities(m, fake_embed, fake_communities)
    e = ents.set_index("entity_id")
    assert sorted(e.index) == ["e:bert", "e:gpt", "e:resnet-101", "e:resnet-50"]
    assert e.loc["e:bert", "name"] == "BERT"
    assert list(e.loc["e:bert", "aliases"]) == ["BERT", "BERT model", "Bert"]
    assert e.loc["e:bert", "label"] == "Model"
    assert e.loc["e:bert", "df"] == 5
    assert (e.loc["e:resnet-50", "df"], e.loc["e:gpt", "df"]) == (2, 1)
    assert len(out) == len(m) - 1 and "method" not in set(out["norm"])
    assert set(out.loc[out["text"] == "BERT model", "entity_id"]) == {"e:bert"}


def test_long_form_with_abbreviation_merges_with_the_long_form_only(fake_embed, fake_communities):
    m = mentions_of([(1, "Latent Dirichlet Allocation (LDA)", "Method"), (2, "Latent Dirichlet Allocation", "Method"),
                     (3, "LDA", "Method")])
    ents, _ = bg.build_entities(m, fake_embed, fake_communities)
    e = ents.set_index("entity_id")
    assert sorted(e.index) == ["e:latent dirichlet allocation", "e:lda"]
    assert sorted(e.loc["e:latent dirichlet allocation", "aliases"]) == \
        ["Latent Dirichlet Allocation", "Latent Dirichlet Allocation (LDA)"]
    assert e.loc["e:latent dirichlet allocation", "df"] == 2


def test_aliases_are_top_20_and_never_contain_semicolons(fake_embed, fake_communities):
    forms = ["".join(c.upper() if (i >> j) & 1 else c for j, c in enumerate("graphx")) for i in range(25)]
    rows = [(p, f, "Method") for i, f in enumerate(forms) for p in range(i + 1)]
    rows += [(1, "BERT;base", "Model"), (2, "BERT;base", "Model")]
    ents, _ = bg.build_entities(mentions_of(rows), fake_embed, fake_communities)
    e = ents.set_index("entity_id")
    assert len(e.loc["e:graphx", "aliases"]) == 20 and e.loc["e:graphx", "aliases"][0] == forms[24]
    assert list(e.loc["e:bert;base", "aliases"]) == ["BERTbase"]


@pytest.mark.parametrize("n, ks", [(1, (1, 1)), (2, (2, 2)), (3, (2, 2)), (60, (3, 2)), (100, (5, 2)),
                                   (4000, (200, 20)), (10**6, (200, 20))])
def test_theme_k(n, ks):
    assert bg.theme_k(n) == ks


def theme_data(n_a, n_b, ents):
    papers = pd.DataFrame([{"corpus_id": i, "work_id": f"s2:{i}", "title": ("A" if i < n_a else "B") + f" paper {i}",
                            "abstract": "Text."} for i in range(n_a + n_b)])
    rows = [{"paper_id": p, "chunk_idx": 0, "entity_id": "e:" + name} for (name, _), ps in ents.items() for p in ps]
    entities = pd.DataFrame([{"entity_id": "e:" + name, "name": name, "label": lab} for name, lab in ents])
    return papers, pd.DataFrame(rows, columns=["paper_id", "chunk_idx", "entity_id"]), entities


def two_groups(texts):
    return np.array([[1.0, 0.0] if t.startswith("A") else [0.0, 1.0] for t in texts])


def fine_theme(in_theme, wid):
    return in_theme[(in_theme["work_id"] == wid) & in_theme["theme_id"].str.startswith("th1:")]["theme_id"].item()


def test_theme_label_ranks_by_lift_not_count():
    a = list(range(10))
    papers, m, e = theme_data(10, 10, {("graph", "Task"): list(range(20)), ("molecule", "Task"): a[:6],
                                       ("kernel", "Method"): a[:5], ("noise", "Method"): a[:4],
                                       ("imagenet", "Dataset"): a})
    themes, in_theme, _ = bg.themes(papers, m, e, two_groups)
    t = themes.set_index("theme_id")
    ta, tb = fine_theme(in_theme, "s2:0"), fine_theme(in_theme, "s2:10")
    assert t.loc[ta, "label"] == "molecule / kernel / graph"
    assert t.loc[tb, "label"] == "graph"
    assert (t.loc[ta, "size"], t.loc[ta, "level"]) == (10, 1)


def test_theme_label_falls_back_to_count_when_nothing_reaches_df_5():
    papers, m, e = theme_data(10, 10, {("big", "Task"): list(range(10)), ("rare", "Task"): [10, 11, 12],
                                       ("rarer", "Method"): [13, 14], ("rarest", "Task"): [15],
                                       ("data", "Dataset"): list(range(10, 20))})
    themes, in_theme, _ = bg.themes(papers, m, e, two_groups)
    assert themes.set_index("theme_id").loc[fine_theme(in_theme, "s2:10"), "label"] == "rare / rarer / rarest"


def plain_papers(n):
    return pd.DataFrame([{"corpus_id": i, "work_id": f"s2:{i}", "title": f"Paper {i}", "abstract": "x"}
                         for i in range(n)])


NO_MENTIONS = pd.DataFrame(columns=["paper_id", "chunk_idx", "entity_id"])
NO_ENTITIES = pd.DataFrame(columns=["entity_id", "name", "label"])


@pytest.mark.parametrize("n", [1, 2, 3])
def test_tiny_samples_still_get_both_levels(n, fake_embed):
    themes, in_theme, parent = bg.themes(plain_papers(n), NO_MENTIONS, NO_ENTITIES, fake_embed)
    k1, k0 = bg.theme_k(n)
    assert ((themes["level"] == 1).sum(), (themes["level"] == 0).sum()) == (k1, k0)
    assert sorted(in_theme.groupby("work_id").size()) == [2] * n
    assert len(parent) == k1


def test_every_paper_has_both_levels_and_fine_parents_match(fake_embed):
    papers = plain_papers(60)
    themes, in_theme, parent = bg.themes(papers, NO_MENTIONS, NO_ENTITIES, fake_embed)
    level = in_theme["theme_id"].str[:3]
    fine = in_theme[level == "th1"].set_index("work_id")["theme_id"]
    coarse = in_theme[level == "th0"].set_index("work_id")["theme_id"]
    parent_of = parent.set_index("child")["parent"]
    assert parent["child"].is_unique and set(parent["child"]) == set(fine)
    assert all(parent_of[fine[w]] == coarse[w] for w in papers["work_id"])
    assert themes.set_index("theme_id")["size"].to_dict() == in_theme.groupby("theme_id").size().to_dict()
    again = bg.themes(papers, NO_MENTIONS, NO_ENTITIES, fake_embed)
    assert all(x.equals(y) for x, y in zip((themes, in_theme, parent), again))


def test_co_mentions_count_papers_not_chunks():
    rows = []
    for p in (1, 2, 3, 4):
        rows += [(p, 0, "e:a"), (p, 0, "e:b")]
    for p in (1, 2, 3):
        rows += [(p, 1, "e:c"), (p, 1, "e:d")]
    rows += [(3, 2, "e:c"), (3, 2, "e:d")]
    for p in (1, 2):
        rows += [(p, 2, "e:e"), (p, 2, "e:f"), (p, 3, "e:e"), (p, 3, "e:f")]
    rows += [(5, 0, "e:z"), (5, 0, "e:y"), (6, 0, "e:y"), (6, 0, "e:z"), (7, 0, "e:z"), (7, 0, "e:y")]
    rows += [(8, 0, "e:q"), (8, 0, "e:q"), (9, 0, "e:q"), (10, 0, "e:q")]
    got = bg.co_mentions(pd.DataFrame(rows, columns=["paper_id", "chunk_idx", "entity_id"]))
    assert sorted(map(tuple, got[["a", "b", "count"]].values.tolist())) == \
        [("e:a", "e:b", 4), ("e:c", "e:d", 3), ("e:y", "e:z", 3)]


@pytest.mark.parametrize("block", [1, 2, 3])
def test_co_mentions_do_not_depend_on_the_paper_block_size(block):
    rows = [(p, c, f"e:{x}") for p in range(1, 8) for c in (0, 1) for x in "abcd"[: 2 + (p + c) % 3]]
    df = pd.DataFrame(rows, columns=["paper_id", "chunk_idx", "entity_id"])
    whole = bg.co_mentions(df).sort_values(["a", "b"]).reset_index(drop=True)
    assert len(whole) == 6 and bg.co_mentions(df, block=block).sort_values(["a", "b"]).reset_index(drop=True).equals(whole)


def test_about_links_mentions_inside_the_claim():
    claims = pd.DataFrame([{"claim_id": "s2:1#k0", "paper_id": 1, "chunk_idx": 0, "start": 10, "end": 50}])
    m = pd.DataFrame([(1, 0, 10, 15, "e:at-start"), (1, 0, 45, 50, "e:at-end"), (1, 0, 20, 25, "e:mid"),
                      (1, 0, 30, 35, "e:mid"), (1, 0, 50, 55, "e:after"), (1, 0, 5, 12, "e:straddles"),
                      (1, 0, 48, 53, "e:straddles-end"),
                      (1, 1, 20, 25, "e:other-chunk"), (2, 0, 20, 25, "e:other-paper")],
                     columns=["paper_id", "chunk_idx", "start", "end", "entity_id"])
    got = bg.about(claims, m)
    assert sorted(zip(got["claim_id"], got["entity_id"])) == \
        [("s2:1#k0", "e:at-end"), ("s2:1#k0", "e:at-start"), ("s2:1#k0", "e:mid")]


def test_build_frames_end_to_end(papers, extract_frames, fake_embed, fake_communities):
    f = bg.build_frames(pd.DataFrame(papers), extract_frames, fake_embed, fake_communities)
    assert {k: len(v) for k, v in f.items()} == {
        "papers": 4, "external_works": 2, "cites": 7, "coupled": 0, "chunks": 13, "entities": 10, "mentions": 11,
        "relations": 2, "claims": 2, "themes": 4, "in_theme": 8, "parent_of": 2, "co_mentioned": 0, "about": 3}
    assert list(f["papers"]["work_id"]) == ["s2:1", "s2:2", "s2:3", "s2:4"]
    ents = set(f["entities"]["entity_id"])
    assert set(f["mentions"]["entity_id"]) <= ents and set(f["about"]["entity_id"]) <= ents
    assert set(f["relations"]["head_id"]) | set(f["relations"]["tail_id"]) <= ents
    assert list(f["claims"]["claim_id"]) == ["s2:1#k0", "s2:1#k1"]
    assert list(f["claims"]["type"]) == ["contribution", "future_work"]
    assert set(f["about"]["claim_id"]) == {"s2:1#k0"}
    assert f["chunks"]["chunk_id"].is_unique and f["chunks"]["chunk_id"].iloc[0] == "s2:1#c0"
    assert f["chunks"]["section_id"].iloc[0] == "s2:1#s0"


def test_relation_merged_into_a_self_loop_is_dropped(papers, extract_frames, fake_embed, fake_communities):
    m, r = extract_frames["mentions"], extract_frames["relations"]
    more_m = pd.DataFrame([{**m.iloc[0], "paper_id": p, "text": t}
                           for p, t in [(1, "BERT"), (2, "BERT"), (3, "BERT model"), (4, "BERT model")]])
    more_r = pd.DataFrame([{**r.iloc[0], "head_text": "BERT", "tail_text": "BERT model", "rel": "SUBCLASS_OF"}])
    frames = {**extract_frames, "mentions": pd.concat([m, more_m]), "relations": pd.concat([r, more_r])}
    rel = bg.build_frames(pd.DataFrame(papers), frames, fake_embed, fake_communities)["relations"]
    assert len(rel) == 2 and not (rel["head_id"] == rel["tail_id"]).any()


def test_relations_are_rechecked_on_entity_labels_and_kept_once_per_chunk(papers, extract_frames, fake_embed,
                                                                         fake_communities):
    m, r = extract_frames["mentions"], extract_frames["relations"]
    base = r.iloc[0].to_dict()
    more_m = pd.DataFrame([{**m.iloc[0], "paper_id": p, "text": t}
                           for p, t in [(1, "BERT"), (2, "BERT"), (3, "BERT model"), (4, "BERT model")]])
    more_r = pd.DataFrame([
        {**base, "head_text": "node classification", "head_label": "Model", "rel": "TRAINED_ON",
         "tail_text": "citation benchmarks", "tail_label": "Dataset"},
        {**base, "head_text": "BERT", "tail_text": "node classification", "score": 0.6},
        {**base, "head_text": "BERT model", "tail_text": "node classification", "score": 0.7},
    ])
    frames = {**extract_frames, "mentions": pd.concat([m, more_m]), "relations": pd.concat([r, more_r])}
    rel = bg.build_frames(pd.DataFrame(papers), frames, fake_embed, fake_communities)["relations"]
    assert sorted(zip(rel["head_id"], rel["rel"], rel["tail_id"], rel["score"])) == [
        ("e:bert", "USED_FOR", "e:node classification", 0.7),
        ("e:message passing", "PART_OF", "e:graph networks", 0.8),
        ("e:sparse attention", "USED_FOR", "e:node classification", 0.8)]


@pytest.fixture
def on_disk(tmp_path, monkeypatch, papers, extract_frames):
    import extract
    import select_papers

    for name in ("PAPERS_DIR", "EXTRACT_DIR", "OUT_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    config.PAPERS_DIR.mkdir()
    pq.write_table(pa.Table.from_pylist(papers, schema=select_papers.OUT_SCHEMA),
                   config.PAPERS_DIR / "000000000000.parquet")
    config.EXTRACT_DIR.mkdir()

    def write(frames):
        extract.write_part(0, {k: v.to_dict("records") for k, v in frames.items()}, n_papers=4)

    write(extract_frames)
    return write


def test_run_writes_the_23_import_files(on_disk, fake_embed, fake_communities):
    assert bg.run(100, fake_embed, fake_communities) == {"papers": 4, "parts": 1, "papers_without_chunks": 0}
    assert len(list(config.OUT_DIR.glob("*.csv.gz"))) == 23 and list(config.OUT_DIR.glob("*.tmp")) == []


def test_inputs_are_only_the_first_n_papers(on_disk):
    papers, frames = bg.load_inputs(2)
    assert list(papers["corpus_id"]) == [1, 2]
    assert {name: set(df["paper_id"]) for name, df in frames.items()} == \
        {"chunks": {1, 2}, "mentions": {1, 2}, "relations": {1, 2}, "claims": {1}}


def test_a_paper_extracted_in_two_parts_is_read_from_the_first_only(on_disk, extract_frames, monkeypatch):
    import extract

    monkeypatch.setattr(config, "PART_SIZE", 2)
    parts = [{k: v[v["paper_id"].isin([1, 2])] for k, v in extract_frames.items()},
             {k: v[v["paper_id"].isin([3, 4, 1])] for k, v in extract_frames.items()}]  # paper 1 again
    for k, frames in enumerate(parts):
        extract.write_part(k, {name: df.to_dict("records") for name, df in frames.items()}, n_papers=2)
    _, frames = bg.load_inputs(100)
    assert {k: len(v) for k, v in frames.items()} == {k: len(v) for k, v in extract_frames.items()}
    assert not frames["chunks"].duplicated(["paper_id", "chunk_idx"]).any()


def test_run_counts_papers_without_chunks(on_disk, extract_frames, fake_embed, fake_communities):
    on_disk({k: v[v["paper_id"] != 4] for k, v in extract_frames.items()})
    assert bg.run(100, fake_embed, fake_communities)["papers_without_chunks"] == 1


def test_run_refuses_to_build_with_a_missing_part(on_disk, fake_embed, fake_communities):
    (config.EXTRACT_DIR / "part-0000.done").unlink()
    with pytest.raises(SystemExit) as exc:
        bg.run(100, fake_embed, fake_communities)
    assert "part-0000" in str(exc.value.code)
    assert not config.OUT_DIR.exists()


def test_run_refuses_a_part_holding_fewer_papers_than_needed(on_disk, fake_embed, fake_communities):
    (config.EXTRACT_DIR / "part-0000.done").write_text("2")
    with pytest.raises(SystemExit) as exc:
        bg.run(100, fake_embed, fake_communities)
    assert "part-0000" in str(exc.value.code)
    assert bg.run(2, fake_embed, fake_communities)["papers"] == 2
