import argparse
import hashlib
import os
import re
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.sparse as sparse

import config
from extract import PARTS, allowed, load_table, part_done, part_files, part_ranges
from textutils import clean


def text_or_none(x) -> str | None:
    """pandas 3 stores missing strings as NaN (a truthy float); treat any non-string or '' as missing."""
    return x if isinstance(x, str) and x else None


def work_id(corpus_id: int) -> str:
    return f"s2:{corpus_id}"


def work_ids(corpus_ids: pd.Series) -> pd.Series:
    return "s2:" + corpus_ids.astype(str)


_DOI_PREFIX = re.compile(r"^(https?://(dx\.)?doi\.org/|doi:)", re.I)
_DOI_IN_TEXT = re.compile(r"10\.\d{4,9}/[^\s\"<>]+")
_ARXIV_NEW = re.compile(r"(\d{4}\.\d{4,5})(v\d+)?")
_ARXIV_OLD = re.compile(r"[a-z\-]+(\.[A-Z]{2})?/\d{7}")


def norm_doi(s: str) -> str:
    return _DOI_PREFIX.sub("", s.strip()).lower().rstrip(".,;)")


def find_doi(ref: dict) -> str | None:
    if doi := text_or_none(ref.get("doi")):
        return norm_doi(doi)
    m = _DOI_IN_TEXT.search(text_or_none(ref.get("text")) or "")
    return norm_doi(m.group()) if m else None


def find_arxiv(text: str) -> str | None:
    if "arxiv" not in text.lower():
        return None
    if m := _ARXIV_NEW.search(text):
        return m.group(1)
    m = _ARXIV_OLD.search(text)
    return m.group() if m else None


def norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", s.lower())).strip()


def title_segments(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"\.\s+", text) if len(s.split()) >= 4]


def _title_key(title: str) -> str:
    return "t:" + hashlib.sha1(norm_title(title).encode()).hexdigest()[:16]


def resolve_citations(papers_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CITES edges (src, dst, method) to subset Papers or ExternalWorks, plus the ExternalWork rows."""
    by_doi, by_arxiv, titles = {}, {}, defaultdict(list)
    for p in papers_df.itertuples():
        wid = work_id(p.corpus_id)
        if doi := text_or_none(p.doi):
            by_doi[norm_doi(doi)] = wid
        if arxiv := text_or_none(p.arxiv_id):
            by_arxiv[re.sub(r"v\d+$", "", arxiv)] = wid
        t = norm_title(text_or_none(p.title) or "")
        if len(t.split()) >= 4:
            titles[t].append(wid)
    by_title = {t: ws[0] for t, ws in titles.items() if len(ws) == 1}

    rows, external = [], {}
    for p in papers_df.itertuples():
        src = work_id(p.corpus_id)
        for ref in p.references if p.references is not None else []:
            text = text_or_none(ref.get("text")) or ""
            doi, arxiv, segs = find_doi(ref), find_arxiv(text), title_segments(text)
            hit = next((by_title[t] for t in map(norm_title, segs) if t in by_title), None)
            if doi in by_doi:
                dst, method = by_doi[doi], "doi"
            elif arxiv in by_arxiv:
                dst, method = by_arxiv[arxiv], "arxiv"
            elif hit:
                dst, method = hit, "title"
            elif doi:
                dst, method = f"doi:{doi}", "doi"
            elif arxiv:
                dst, method = f"arxiv:{arxiv}", "arxiv"
            elif segs:
                dst, method = _title_key(segs[0]), "title"
            else:
                continue
            if dst == src:
                continue
            if not dst.startswith("s2:"):
                external.setdefault(dst, {"work_id": dst, "title": segs[0] if segs else None,
                                          "doi": doi if dst.startswith("doi:") else None,
                                          "arxiv_id": arxiv if dst.startswith("arxiv:") else None})
            rows.append((src, dst, method))

    cites = pd.DataFrame(rows, columns=["src", "dst", "method"]).drop_duplicates(["src", "dst"])
    citers = cites.groupby("dst")["src"].nunique()
    weak = {d for d, n in citers.items() if d.startswith("t:") and n < config.EXTERNAL_TITLE_MIN_CITERS}
    cites = cites[~cites["dst"].isin(weak)].reset_index(drop=True)
    ext = pd.DataFrame([v for k, v in external.items() if k not in weak],
                       columns=["work_id", "title", "doi", "arxiv_id"])
    return cites, ext


def coupling(cites_df: pd.DataFrame, n_papers: int, block_rows: int = 10_000) -> pd.DataFrame:
    """Bibliographic coupling: pairs of papers sharing >= 2 non-popular references."""
    cols = ["a", "b", "shared", "weight"]
    citers = cites_df.groupby("dst")["src"].nunique()
    keep = citers[citers <= config.COUPLING_MAX_FRAC * n_papers].index
    c = cites_df[cites_df["dst"].isin(keep)].drop_duplicates(["src", "dst"])
    if c.empty:
        return pd.DataFrame(columns=cols)
    papers = np.array(sorted(c["src"].unique(), key=lambda w: int(w.split(":")[1])))
    rows = pd.Index(papers).get_indexer(c["src"])
    cols_idx, targets = pd.factorize(c["dst"])
    A = sparse.csr_matrix((np.ones(len(c), dtype=np.int32), (rows, cols_idx)),
                          shape=(len(papers), len(targets)))
    refs = np.asarray(A.sum(axis=1)).ravel()
    tops = []
    for i in range(0, len(papers), block_rows):
        s = (A[i : i + block_rows] @ A.T).tocoo()
        r, k, v = s.row + i, s.col, s.data
        m = (v >= 2) & (r != k)
        r, k, v = r[m], k[m], v[m]
        block = pd.DataFrame({"a": r, "b": k, "shared": v, "weight": v / np.sqrt(refs[r] * refs[k])})
        block = block.sort_values(["a", "weight", "b"], ascending=[True, False, True])
        tops.append(block.groupby("a").head(config.COUPLING_TOP_K))
    top = pd.concat(tops)
    mutual = top.merge(top[["a", "b"]].rename(columns={"a": "b", "b": "a"}), on=["a", "b"])
    mutual = mutual[mutual["a"] < mutual["b"]]
    return pd.DataFrame({"a": papers[mutual["a"]], "b": papers[mutual["b"]],
                         "shared": mutual["shared"].astype(int).to_numpy(),
                         "weight": mutual["weight"].to_numpy()})


_EDGE = " .,;:!?\"'"
_PAIRS = {"(": ")", "[": "]", "{": "}"}
_ABBR_DEF = re.compile(r"^(.+?)\s*\([A-Z][A-Za-z0-9-]{1,9}\)$")


def _trim(s: str) -> str:
    """Strip edge punctuation; drop an edge bracket only if it is unmatched or wraps the whole name."""
    while True:
        t = s.strip(_EDGE)
        for o, c in _PAIRS.items():
            if t[:1] == o and t[-1:] == c and t[1:-1].count(o) == t[1:-1].count(c):
                t = t[1:-1]
            if t[-1:] == c and t.count(c) > t.count(o):
                t = t[:-1]
            if t[:1] == o and t.count(o) > t.count(c):
                t = t[1:]
        if t == s:
            return t
        s = t


def normalize(name: str) -> str:
    """NFKC, single spaces, edge punctuation off (C++ and C# survive), a trailing "(ABBR)" off, lowercase.

    Only the long form absorbs its definition: "Latent Dirichlet Allocation (LDA)" joins "Latent Dirichlet
    Allocation", but a bare "LDA" stays apart, because an abbreviation can stand for several things."""
    s = _trim(" ".join(unicodedata.normalize("NFKC", name).split()))
    return _trim(_ABBR_DEF.sub(r"\1", s)).lower()


def st_communities(emb: np.ndarray, threshold: float, min_community_size: int) -> list[list[int]]:
    """sentence-transformers' community detection on the GPU when there is one. Imported lazily: it loads torch."""
    import torch
    from sentence_transformers.util import community_detection

    t = torch.as_tensor(emb, device="cuda" if torch.cuda.is_available() else "cpu")
    return community_detection(t, threshold=threshold, min_community_size=min_community_size)


def merge_names(norms: list[str], df: dict[str, int], embed_fn, communities=None) -> dict[str, str]:
    """Map each normalized name to its canonical name. Only names in >= 2 papers are embedded."""
    canon = {n: n for n in norms}
    multi = sorted(n for n in norms if df[n] >= 2)
    if len(multi) < 2:
        return canon
    groups = (communities or st_communities)(embed_fn(multi), threshold=config.MERGE_THRESHOLD,
                                             min_community_size=2)
    for group in groups:
        by_digits = defaultdict(list)
        for i in group:
            by_digits[tuple(re.findall(r"\d+", multi[i]))].append(multi[i])
        for members in by_digits.values():
            key = min(members, key=lambda n: (-df[n], len(n), n))
            for n in members:
                canon[n] = key
    return canon


def _top(df: pd.DataFrame, by: str, value: str) -> pd.DataFrame:
    """Per `by`, the values of `value` ordered by frequency (ties alphabetical)."""
    counts = df.groupby([by, value]).size().rename("n").reset_index()
    return counts.sort_values([by, "n", value], ascending=[True, False, True])


def build_entities(mentions_df: pd.DataFrame, embed_fn, communities=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    m = mentions_df.assign(norm=mentions_df["text"].map(normalize))
    m = m[(m["norm"] != "") & ~m["norm"].isin(config.STOPLIST)].reset_index(drop=True)
    df = m.groupby("norm")["paper_id"].nunique()
    canon = merge_names(list(df.index), df.to_dict(), embed_fn, communities)
    m["entity_id"] = "e:" + m["norm"].map(canon)
    forms = _top(m, "entity_id", "text")
    aliases = (forms.assign(alias=forms["text"].str.replace(";", "", regex=False))
               .drop_duplicates(["entity_id", "alias"]).groupby("entity_id").head(20)
               .groupby("entity_id")["alias"].agg(list))
    entities = pd.DataFrame({
        "name": forms.groupby("entity_id")["text"].first(),
        "aliases": aliases,
        "label": _top(m, "entity_id", "label").groupby("entity_id")["label"].first(),
        "df": m.groupby("entity_id")["paper_id"].nunique(),
    }).rename_axis("entity_id").reset_index()
    return entities, m


def theme_k(n: int) -> tuple[int, int]:
    k1 = min(200, max(2, n // 20), n)
    return k1, min(20, max(2, k1 // 10), k1)


def _labels(in_theme: pd.DataFrame, mentions_df: pd.DataFrame, entities_df: pd.DataFrame, n: int) -> pd.Series:
    """Top 3 Task/Method entities by lift with cluster df >= 5; else the top 3 by count."""
    ents = entities_df.loc[entities_df["label"].isin(["Task", "Method"]), ["entity_id", "name"]]
    pe = mentions_df[["paper_id", "entity_id"]].drop_duplicates().merge(ents, on="entity_id")
    pe["work_id"] = work_ids(pe["paper_id"])
    df = pe.groupby("entity_id").size().rename("df")
    size = in_theme.groupby("theme_id").size().rename("size")
    cd = (pe.merge(in_theme, on="work_id").groupby(["theme_id", "entity_id", "name"]).size().rename("cd")
          .reset_index().join(size, on="theme_id").join(df, on="entity_id"))
    cd["lift"] = cd["cd"] * n / (cd["size"] * cd["df"])
    q = (cd[cd["cd"] >= 5].sort_values(["theme_id", "lift", "cd", "name"], ascending=[True, False, False, True])
         .groupby("theme_id").head(3))
    f = (cd[~cd["theme_id"].isin(q["theme_id"])].sort_values(["theme_id", "cd", "name"], ascending=[True, False, True])
         .groupby("theme_id").head(3))
    return pd.concat([q, f]).groupby("theme_id", sort=False)["name"].agg(" / ".join)


def themes(papers_df: pd.DataFrame, mentions_df: pd.DataFrame, entities_df: pd.DataFrame, embed_fn):
    from sklearn.cluster import KMeans

    wids = papers_df["work_id"].to_numpy()
    texts = [f"{text_or_none(t) or ''}. {text_or_none(a) or ''}" for t, a in zip(papers_df["title"], papers_df["abstract"])]
    emb = embed_fn(texts)
    k1, k0 = theme_k(len(wids))
    km1 = KMeans(k1, random_state=0).fit(emb)
    km0 = KMeans(k0, random_state=0).fit(km1.cluster_centers_)
    fine = km1.labels_
    in_theme = pd.DataFrame({"work_id": np.concatenate([wids, wids]),
                             "theme_id": [f"th1:{i}" for i in fine] + [f"th0:{km0.labels_[i]}" for i in fine]})
    used = sorted(set(fine))
    parent = pd.DataFrame({"parent": [f"th0:{km0.labels_[i]}" for i in used], "child": [f"th1:{i}" for i in used]})
    t = in_theme.groupby("theme_id").size().rename("size").reset_index()
    t["level"] = t["theme_id"].str[2].astype(int)
    labels = _labels(in_theme, mentions_df, entities_df, len(wids))
    t["label"] = [labels.get(tid, "") for tid in t["theme_id"]]
    return t[["theme_id", "level", "size", "label"]], in_theme, parent


def co_mentions(mentions_df: pd.DataFrame, block: int = 10_000) -> pd.DataFrame:
    """Entity pairs in the same chunk, counted once per paper; pairs in >= CO_MENTION_MIN papers.

    The chunk self-join runs on integer codes only, `block` papers at a time: in one go at 200k papers
    it would be ~250M rows. Papers never span blocks, so per-block pair counts simply add up."""
    u = mentions_df[["paper_id", "chunk_idx", "entity_id"]].drop_duplicates()
    codes, names = pd.factorize(u["entity_id"])
    u = pd.DataFrame({"paper_id": u["paper_id"].to_numpy(), "chunk_idx": u["chunk_idx"].to_numpy(),
                      "e": codes.astype(np.int32)}).sort_values("paper_id", kind="stable")
    pid = u["paper_id"].to_numpy()
    starts = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1]])
    bounds = [*starts[::block], len(u)]
    counts = []
    for lo, hi in zip(bounds, bounds[1:]):
        b = u.iloc[lo:hi]
        pairs = b.merge(b, on=["paper_id", "chunk_idx"])
        pairs = pairs.loc[pairs["e_x"] < pairs["e_y"], ["paper_id", "e_x", "e_y"]].drop_duplicates()
        counts.append(pairs.groupby(["e_x", "e_y"]).size())
    if not counts:
        return pd.DataFrame(columns=["a", "b", "count"])
    c = pd.concat(counts).groupby(level=[0, 1]).sum().rename("count").reset_index()
    c = c[c["count"] >= config.CO_MENTION_MIN]
    a, b = names[c["e_x"].to_numpy()].to_numpy(), names[c["e_y"].to_numpy()].to_numpy()
    return pd.DataFrame({"a": np.where(a < b, a, b), "b": np.where(a < b, b, a), "count": c["count"].to_numpy()})


def about(claims_df: pd.DataFrame, mentions_df: pd.DataFrame) -> pd.DataFrame:
    """Claim -> entity for every mention lying wholly inside the claim's span in the same chunk."""
    m = claims_df[["claim_id", "paper_id", "chunk_idx", "start", "end"]].merge(
        mentions_df[["paper_id", "chunk_idx", "start", "end", "entity_id"]], on=["paper_id", "chunk_idx"],
        suffixes=("_c", "_m"))
    inside = (m["start_m"] >= m["start_c"]) & (m["end_m"] <= m["end_c"])
    return m.loc[inside, ["claim_id", "entity_id"]].drop_duplicates().reset_index(drop=True)


def _key(df: pd.DataFrame, tag: str, col: str) -> pd.Series:
    return work_ids(df["paper_id"]) + f"#{tag}" + df[col].astype(str)


def build_frames(papers_df: pd.DataFrame, extract_frames: dict[str, pd.DataFrame], embed_fn,
                 communities=None) -> dict[str, pd.DataFrame]:
    """Every graph frame, from the C1 papers and the C2 extraction frames. Pure: no files, no models."""
    papers = papers_df.assign(work_id=work_ids(papers_df["corpus_id"]))
    cites, external = resolve_citations(papers)
    entities, mentions = build_entities(extract_frames["mentions"], embed_fn, communities)
    ids = dict(zip(mentions["norm"], mentions["entity_id"]))

    rel = extract_frames["relations"]
    rel = rel.assign(head_id=rel["head_text"].map(normalize).map(ids), tail_id=rel["tail_text"].map(normalize).map(ids))
    rel = rel.dropna(subset=["head_id", "tail_id"])
    label = dict(zip(entities["entity_id"], entities["label"]))
    ok = [h != t and allowed(r, label[h], label[t]) for r, h, t in zip(rel["rel"], rel["head_id"], rel["tail_id"])]
    rel = rel[np.array(ok, dtype=bool)]
    rel = (rel.sort_values("score", ascending=False, kind="stable")
           .drop_duplicates(["paper_id", "chunk_idx", "head_id", "rel", "tail_id"]).sort_index().reset_index(drop=True))

    claims = extract_frames["claims"].sort_values(["paper_id", "start"]).reset_index(drop=True)
    claims = claims.assign(claim_id=_key(claims.assign(k=claims.groupby("paper_id").cumcount()), "k", "k"))
    chunks = extract_frames["chunks"]
    chunks = chunks.assign(chunk_id=_key(chunks, "c", "chunk_idx"), section_id=_key(chunks, "s", "section_idx"))
    theme_rows, in_theme, parent_of = themes(papers, mentions, entities, embed_fn)
    return {
        "papers": papers.drop(columns=[c for c in ("text", "references") if c in papers]),
        "external_works": external, "cites": cites, "coupled": coupling(cites, n_papers=len(papers)),
        "chunks": chunks, "entities": entities, "mentions": mentions,
        "relations": rel.assign(chunk_id=_key(rel, "c", "chunk_idx")),
        "claims": claims.assign(chunk_id=_key(claims, "c", "chunk_idx")),
        "themes": theme_rows, "in_theme": in_theme, "parent_of": parent_of,
        "co_mentioned": co_mentions(mentions), "about": about(claims, mentions),
    }


NODE_LABELS = {"papers": "Work:Paper", "external_works": "Work:ExternalWork", "authors": "Author",
               "sections": "Section", "chunks": "Chunk", "entities": None, "claims": "Claim", "themes": "Theme"}
REL_TYPES = {"authored": "AUTHORED", "cites": "CITES", "coupled": "COUPLED", "has_section": "HAS_SECTION",
             "has_chunk": "HAS_CHUNK", "next_chunk": "NEXT_CHUNK", "mentioned_in": "MENTIONED_IN",
             "mentions": "MENTIONS", "entity_rels": None, "co_mentioned": "CO_MENTIONED", "makes": "MAKES",
             "evidenced_by": "EVIDENCED_BY", "about": "ABOUT", "in_theme": "IN_THEME", "parent_of": "PARENT_OF"}


HEADER_FIELD = re.compile(r"^(\w+(:(int|float|string\[\]))?|\w*:ID\(\w+\)|:START_ID\(\w+\)|:END_ID\(\w+\)|:LABEL|:TYPE)$")


def _rel(start: pd.Series, start_space: str, end: pd.Series, end_space: str, **props) -> pd.DataFrame:
    return pd.DataFrame({f":START_ID({start_space})": start.to_numpy(), f":END_ID({end_space})": end.to_numpy(),
                         **{k: v.to_numpy() for k, v in props.items()}})


def graph_files(f: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The 23 import files, as frames whose column names are the neo4j-admin headers."""
    p, ch, m, cl = f["papers"], f["chunks"], f["mentions"], f["claims"]
    sec = p[["work_id", "sections"]].explode("sections").dropna(subset=["sections"])
    sec = sec.assign(section_id=sec["work_id"] + "#s" + sec.groupby("work_id").cumcount().astype(str))
    au = p[["work_id", "authors"]].explode("authors").dropna(subset=["authors"])
    au = au.assign(position=au.groupby("work_id").cumcount(), author_id="a:" + au["authors"].map(normalize))
    au = au[au["author_id"] != "a:"].drop_duplicates(["author_id", "work_id"])
    names = _top(au, "author_id", "authors").groupby("author_id")["authors"].first()
    e = f["entities"]
    aliases = e["aliases"].map(lambda xs: ";".join(a for a in (x.replace(";", "") for x in xs) if a))
    chunk_of = _key(m, "c", "chunk_idx")
    best = m.sort_values(["entity_id", "paper_id", "score", "start"], ascending=[True, True, False, True])
    best = best.drop_duplicates(["entity_id", "paper_id"])
    nxt = ch.sort_values(["paper_id", "chunk_idx"])
    nxt = nxt.assign(next_id=nxt.groupby("paper_id")["chunk_id"].shift(-1)).dropna(subset=["next_id"])
    r, cm, cites, cp = f["relations"], f["co_mentioned"], f["cites"], f["coupled"]
    return {
        "papers": p.rename(columns={"work_id": "work_id:ID(Work)"})[
            ["work_id:ID(Work)", "title", "abstract", "doi", "arxiv_id", "acl_id"]],
        "external_works": f["external_works"].rename(columns={"work_id": "work_id:ID(Work)"})[
            ["work_id:ID(Work)", "title", "doi", "arxiv_id"]],
        "authors": pd.DataFrame({"author_id:ID(Author)": names.index, "name": names.to_numpy()}),
        "sections": pd.DataFrame({"section_id:ID(Section)": sec["section_id"].to_numpy(),
                                  "section_type": [s["type"] for s in sec["sections"]],
                                  "heading": [s["heading"] for s in sec["sections"]]}),
        "chunks": ch.rename(columns={"chunk_id": "chunk_id:ID(Chunk)", "start": "start:int", "end": "end:int"})[
            ["chunk_id:ID(Chunk)", "text", "start:int", "end:int"]],
        "entities": pd.DataFrame({"entity_id:ID(Entity)": e["entity_id"].to_numpy(), "name": e["name"].to_numpy(),
                                  "aliases:string[]": aliases.to_numpy(), "df:int": e["df"].to_numpy(),
                                  ":LABEL": ("Entity;" + e["label"]).to_numpy()}),
        "claims": cl.rename(columns={"claim_id": "claim_id:ID(Claim)", "score": "score:float"})[
            ["claim_id:ID(Claim)", "text", "type", "score:float"]],
        "themes": f["themes"].rename(columns={"theme_id": "theme_id:ID(Theme)", "level": "level:int",
                                              "size": "size:int"})[["theme_id:ID(Theme)", "label", "level:int", "size:int"]],
        "authored": _rel(au["author_id"], "Author", au["work_id"], "Work", **{"position:int": au["position"]}),
        "cites": _rel(cites["src"], "Work", cites["dst"], "Work", method=cites["method"]),
        "coupled": _rel(cp["a"], "Work", cp["b"], "Work", **{"weight:float": cp["weight"], "shared:int": cp["shared"]}),
        "has_section": _rel(sec["work_id"], "Work", sec["section_id"], "Section"),
        "has_chunk": _rel(ch["section_id"], "Section", ch["chunk_id"], "Chunk"),
        "next_chunk": _rel(nxt["chunk_id"], "Chunk", nxt["next_id"], "Chunk"),
        "mentioned_in": _rel(best["entity_id"], "Entity", work_ids(best["paper_id"]), "Work",
                             **{"score:float": best["score"], "quote": best["quote"], "start:int": best["start"],
                                "end:int": best["end"]}),
        "mentions": _rel(chunk_of, "Chunk", m["entity_id"], "Entity").drop_duplicates(),
        "entity_rels": _rel(r["head_id"], "Entity", r["tail_id"], "Entity",
                            **{":TYPE": r["rel"], "score:float": r["score"], "paper_id": work_ids(r["paper_id"]),
                               "chunk_id": r["chunk_id"], "quote": r["quote"]}),
        "co_mentioned": _rel(cm["a"], "Entity", cm["b"], "Entity", **{"count:int": cm["count"]}),
        "makes": _rel(work_ids(cl["paper_id"]), "Work", cl["claim_id"], "Claim"),
        "evidenced_by": _rel(cl["claim_id"], "Claim", cl["chunk_id"], "Chunk"),
        "about": _rel(f["about"]["claim_id"], "Claim", f["about"]["entity_id"], "Entity"),
        "in_theme": _rel(f["in_theme"]["work_id"], "Work", f["in_theme"]["theme_id"], "Theme"),
        "parent_of": _rel(f["parent_of"]["parent"], "Theme", f["parent_of"]["child"], "Theme"),
    }


def sanitize(df: pd.DataFrame) -> pd.DataFrame:
    """clean() every string cell: S2ORC titles, names and quotes were never cleaned, and a raw newline breaks import."""
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].map(lambda v: clean(v) if isinstance(v, str) else v)
    return out


def _utf8_ok(v) -> bool:
    try:
        v.encode("utf-8")
        return True
    except UnicodeEncodeError:
        return False


def validate_export(files: dict[str, pd.DataFrame]) -> None:
    """Every import rule that can be checked without Neo4j. Raises ValueError on the first violation."""
    closed = {":LABEL": {f"Entity;{t}" for t in config.ENTITY_TYPES}, ":TYPE": set(config.RELATIONS.values())}
    enums = {("claims", "type"): set(config.CUES), ("cites", "method"): {"doi", "arxiv", "title"},
             ("sections", "section_type"): {"abstract"} | {t for t, _ in config.SECTION_RULES}}
    spaces: dict[str, list] = defaultdict(list)
    for name, df in files.items():
        if bad := [c for c in df.columns if not HEADER_FIELD.match(c)]:
            raise ValueError(f"{name}: header fields not in import syntax: {bad}")
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                continue
            if s.dtype == object:
                strings = [v for v in s if isinstance(v, str)]
                if any("\x00" in v for v in strings):
                    raise ValueError(f"{name}.{col}: NUL byte")
                if not all(map(_utf8_ok, strings)):
                    raise ValueError(f"{name}.{col}: not valid UTF-8")
            elif s.str.contains("\x00", regex=False, na=False).any():
                raise ValueError(f"{name}.{col}: NUL byte")
            allowed = closed.get(col) or enums.get((name, col))
            if allowed is not None and (extra := set(s.dropna()) - allowed):
                raise ValueError(f"{name}.{col}: values outside the closed set: {sorted(extra)[:5]}")
            if m := re.fullmatch(r"\w*:ID\((\w+)\)", col):
                if s.isna().any() or (s == "").any():
                    raise ValueError(f"{name}.{col}: empty node id")
                spaces[m.group(1)].append(s)
    ids = {space: pd.concat(cols) for space, cols in spaces.items()}
    for space, s in ids.items():
        if s.duplicated().any():
            raise ValueError(f"ID space {space}: duplicate ids {s[s.duplicated()].unique()[:5].tolist()}")
    for name, df in files.items():
        for col in df.columns:
            if m := re.fullmatch(r":(?:START|END)_ID\((\w+)\)", col):
                missing = ~df[col].isin(ids.get(m.group(1), pd.Series(dtype=object)))
                if missing.any():
                    raise ValueError(f"{name}.{col}: ids not in space {m.group(1)}: "
                                     f"{df.loc[missing, col].unique()[:5].tolist()}")


def write_csv(df: pd.DataFrame, path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip")
    os.replace(tmp, path)


def export(frames: dict[str, pd.DataFrame], out_dir) -> None:
    """Write the 23 out/*.csv.gz files, or nothing at all if any file would break the import."""
    files = {name: sanitize(df) for name, df in graph_files(frames).items()}
    validate_export(files)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in files.items():
        write_csv(df, out_dir / f"{name}.csv.gz")


PAPER_COLUMNS = ["corpus_id", "title", "authors", "doi", "arxiv_id", "acl_id", "abstract", "sections", "references"]


def load_inputs(n: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    papers = load_table(n, PAPER_COLUMNS).to_pandas()
    parts = [k for k, _, _ in part_ranges(len(papers), config.PART_SIZE)]
    missing = [f"part-{k:04d}" for k, lo, hi in part_ranges(len(papers), config.PART_SIZE) if not part_done(k, hi - lo)]
    if missing:
        raise SystemExit(f"extract parts not finished: {', '.join(missing)} (run extract.py first)")
    keep = set(papers["corpus_id"])
    frames = {}
    for name in PARTS:
        df = pa.concat_tables([pq.read_table(part_files(k)[0][name]) for k in parts]).to_pandas()
        frames[name] = df[df["paper_id"].isin(keep)].reset_index(drop=True)
    return papers, frames


def write_frames(frames: dict[str, pd.DataFrame]) -> None:
    config.GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        dest = config.GRAPH_DIR / f"{name}.parquet"
        tmp = dest.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, dest)


def run(n: int, embed_fn, communities=None) -> dict:
    papers, frames = load_inputs(n)
    graph = build_frames(papers, frames, embed_fn, communities)
    write_frames(graph)
    export(graph, config.OUT_DIR)
    return {"papers": len(papers), "parts": len(part_ranges(len(papers), config.PART_SIZE)),
            "papers_without_chunks": len(set(papers["corpus_id"]) - set(frames["chunks"]["paper_id"]))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-papers", type=int, default=config.N_PAPERS)
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(config.EMBED_ID, device="cuda" if torch.cuda.is_available() else "cpu")

    def embed_fn(texts):
        return st.encode(list(texts), batch_size=256, normalize_embeddings=True, convert_to_numpy=True)

    s = run(a.max_papers, embed_fn)
    print(f"processed {s['papers']} papers from {s['parts']} parts, skipped {s['papers_without_chunks']} "
          f"without chunks, failed 0; wrote {config.OUT_DIR}/*.csv.gz")
    if s["papers"] < a.max_papers:
        print(f"only {s['papers']} papers available (wanted {a.max_papers})")


if __name__ == "__main__":
    main()
