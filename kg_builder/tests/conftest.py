import pytest


def ext(**ids):
    base = {"arxiv": None, "mag": None, "acl": None, "pubmed": None,
            "pubmedcentral": None, "dblp": None, "doi": None}
    return base | ids


def row(cid, ids, title, abstract, sections, references=()):
    return {"corpus_id": cid, "external_ids": ids, "title": title, "authors": ["A. Author", "B. Author"],
            "abstract": abstract, "sections": [{"title": t, "content": c} for t, c in sections],
            "references": [{"text": t, "doi": d} for t, d in references]}


GERMAN = ("Diese Arbeit untersucht neuronale Netze für die Verarbeitung natürlicher Sprache. "
          "Wir zeigen, dass das vorgeschlagene Verfahren deutlich bessere Ergebnisse liefert "
          "als die bisherigen Ansätze und dabei weniger Rechenzeit benötigt.")


@pytest.fixture(scope="session")
def raw_rows():
    """S2ORC-shaped rows. 1-4 qualify; 5-8 must be dropped. Steps 6-9 reuse the references."""
    return [
        row(1, ext(dblp="conf/x/P1", doi="10.1000/P1"),
            "Learning Sparse Graph Representations with Attention",
            "We propose a sparse attention model for large graphs and show that it improves "
            "node classification accuracy on standard citation benchmarks.",
            [("1 Introduction", "Graph neural networks are widely used for node classification. "
                                "We study sparse attention for large graphs."),
             ("2 Proposed Method", "Our model computes attention over sampled neighbours. "
                                   "It is trained end to end with gradient descent."),
             ("Figure 1 : Overview of the model", "Figure text that must be dropped."),
             ("3 Experiments", "We evaluate on three citation benchmarks. "
                               "Results show consistent gains over strong baselines."),
             ("5 Conclusion and Future Work", "We presented a sparse attention model. "
                                              "In future work we plan to extend it to dynamic graphs.")],
            [("Efficient transformers for long documents. 2020", "https://doi.org/10.1000/P2"),
             ("C. Writer. Benchmarking graph embeddings. arXiv:2001.00003v2", None),
             ("Graph Networks for Molecule Property Prediction. A. Author, 2021", None),
             ("Efficient transformers for long documents, again. 2020", "10.1000/P2"),
             ("Our own earlier version", "10.1000/P1"),
             ("An external work with a DOI. 2018", "10.9999/ext1"),
             ("A Study of External Things in Depth. J Doe, Conf 2019", None)]),
        row(2, ext(acl="P20-1002", doi="10.1000/P2"),
            "Efficient Transformers for Long Document Summarization",
            "This paper presents an efficient transformer for summarizing long documents and "
            "reports strong results on two summarization datasets.",
            [("Introduction", "Long documents are hard to summarize. We introduce a sparse transformer."),
             ("Method", "The encoder uses local windows and a few global tokens."),
             ("Results", "Our model outperforms the baselines on both datasets.")],
            [("An external work with a DOI. 2018", "10.9999/ext1"),
             ("A study of external things in depth. Doe J. 2019", None),
             ("An Obscure Workshop Paper Nobody Else Cites. X Y, 2017", None)]),
        row(3, ext(dblp="journals/y/P3", arxiv="2001.00003"),
            "Benchmarking Graph Embeddings at Scale",
            "We benchmark graph embedding methods on large graphs and find that simple baselines "
            "remain surprisingly competitive.",
            [("I. INTRODUCTION", "Graph embeddings map nodes to vectors. We compare many methods."),
             ("II. RELATED WORK", "Prior surveys cover small graphs only."),
             ("π 0 ∆", "Garbled math heading content.")]),
        row(4, ext(dblp="conf/z/P4"),
            "Graph Networks for Molecule Property Prediction",
            "We predict molecular properties with\x00 graph networks.\tThe model uses message\n"
            "passing and attention, and it improves accuracy on several chemistry benchmarks.",
            [("1 Introduction", "Molecules can be represented as graphs of atoms and bonds.")]),
        row(5, ext(pubmed="12345"),
            "A Clinical Trial of Aspirin",
            "We report a randomized clinical trial of aspirin in patients with heart disease "
            "and find a reduced risk of stroke.",
            [("Introduction", "Aspirin is widely used to prevent heart attacks.")]),
        row(6, ext(dblp="conf/de/P6"), "Neuronale Netze für Sprache", GERMAN,
            [("Einleitung", GERMAN)]),
        row(7, ext(dblp="conf/de/P7"),
            "An English Abstract on a German Paper",
            "We study neural networks for language processing and show that the proposed method "
            "gives better results than earlier approaches.",
            [("Einleitung", GERMAN), ("Methode", GERMAN)]),
        row(8, ext(dblp="conf/x/P8"), "A Paper Without an Abstract", "",
            [("Introduction", "This paper has a body but no abstract.")]),
    ]


@pytest.fixture(scope="session")
def papers(raw_rows):
    """Fixture papers 1-4 as select_papers.py writes them (contract C1)."""
    import select_papers

    return [p for p in map(select_papers.select_row, raw_rows) if p is not None]

@pytest.fixture
def fake_embed():
    """One-hot vectors: names in a preset group share a vector (cosine 1.0); every other string gets its own."""
    import numpy as np

    groups = {"bert": 0, "bert model": 0, "resnet-50": 1, "resnet50": 1, "resnet-101": 1}
    own, dim = {}, 512

    def embed(xs):
        out = np.zeros((len(xs), dim), dtype=np.float32)
        for i, x in enumerate(xs):
            embed.seen.add(x)
            j = groups.get(x)
            if j is None:
                j = own.setdefault(x, 10 + len(own))
            assert j < dim, "fake_embed ran out of dimensions"
            out[i, j] = 1.0
        return out

    embed.seen = set()
    return embed


@pytest.fixture
def fake_communities():
    """Same contract as sentence_transformers.util.community_detection, for small inputs."""

    def communities(emb, threshold, min_community_size):
        communities.calls.append((threshold, min_community_size))
        sim, free, out = emb @ emb.T, list(range(len(emb))), []
        for i in range(len(emb)):
            if i in free:
                group = [j for j in free if sim[i, j] >= threshold]
                if len(group) >= min_community_size:
                    out.append(group)
                    free = [j for j in free if j not in group]
        return out

    communities.calls = []
    return communities


@pytest.fixture(scope="session")
def extract_frames(papers):
    """Hand-written extraction output (contract C2) for fixture papers 1-4, offsets found in the real text."""
    import pandas as pd

    import extract

    chunks = [c for p in papers for c in extract.make_chunks(p)]
    text = {p["corpus_id"]: p["text"] for p in papers}

    def at(cid, phrase, nth=0):
        start = -1
        for _ in range(nth + 1):
            start = text[cid].index(phrase, start + 1)
        c = next(c for c in chunks if c["paper_id"] == cid and c["start"] <= start < c["end"])
        return c["chunk_idx"], start, start + len(phrase)

    def mention(cid, phrase, label, nth=0):
        k, s, e = at(cid, phrase, nth)
        return {"paper_id": cid, "chunk_idx": k, "start": s, "end": e, "text": phrase, "label": label,
                "score": 0.9, "quote": phrase}

    def relation(cid, head, head_label, rel, tail, tail_label):
        k, hs, he = at(cid, head)
        _, ts, te = at(cid, tail)
        return {"paper_id": cid, "chunk_idx": k, "rel": rel, "head_start": hs, "head_end": he, "head_text": head,
                "head_label": head_label, "tail_start": ts, "tail_end": te, "tail_text": tail,
                "tail_label": tail_label, "score": 0.8, "quote": text[cid][min(hs, ts):max(he, te)]}

    def claim(cid, sentence, kind):
        k, s, e = at(cid, sentence)
        return {"paper_id": cid, "chunk_idx": k, "start": s, "end": e, "text": sentence, "type": kind, "score": 0.9}

    mentions = [
        mention(1, "sparse attention", "Method"), mention(1, "node classification", "Task"),
        mention(1, "citation benchmarks", "Dataset"), mention(1, "gradient descent", "Method"),
        mention(1, "sparse attention", "Method", nth=2),
        mention(2, "sparse transformer", "Model"), mention(2, "summarization datasets", "Dataset"),
        mention(3, "graph embedding", "Method"), mention(3, "Graph embeddings", "Method"),
        mention(4, "graph networks", "Model"), mention(4, "message passing", "Method"),
    ]
    relations = [
        relation(1, "sparse attention", "Method", "USED_FOR", "node classification", "Task"),
        relation(4, "message passing", "Method", "PART_OF", "graph networks", "Model"),
        relation(2, "efficient transformer", "Model", "USED_FOR", "summarization datasets", "Dataset"),
    ]
    claims = [
        claim(1, "In future work we plan to extend it to dynamic graphs.", "future_work"),
        claim(1, "We propose a sparse attention model for large graphs and show that it improves node "
                 "classification accuracy on standard citation benchmarks.", "contribution"),
    ]
    return {"chunks": pd.DataFrame(chunks), "mentions": pd.DataFrame(mentions),
            "relations": pd.DataFrame(relations), "claims": pd.DataFrame(claims)}
