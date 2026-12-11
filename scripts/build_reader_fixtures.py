"""Build tests/reader/fixtures/papers.json from arXiv PDFs.

    python scripts/build_reader_fixtures.py --pdf-dir ~/Documents/CS6983

One-off: the Reader's eval needs real papers in the CandidatePaper shape
(sections with text and character offsets), the way the Graph agent will
hand them over. Each PDF is split into sections at its numbered headings,
found by font (bold or larger than body text). Everything from the
References heading on (references, appendices) is dropped.

Offsets are character offsets into the paper's body text: the sections joined
with "\\n\\n", in order. That is what EvidenceSpan.offsets point into.

Needs PyMuPDF (pip install pymupdf). Not a dependency of litreview.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# arXiv file -> (S2ORC corpus_id, title). corpus_ids from the Semantic Scholar API.
PAPERS = {
    "2210.03629v3.pdf": ("252762395", "ReAct: Synergizing Reasoning and Acting in Language Models"),
    "2302.04761v1.pdf": ("256697342", "Toolformer: Language Models Can Teach Themselves to Use Tools"),
    "2303.11366v4.pdf": ("258833055", "Reflexion: Language Agents with Verbal Reinforcement Learning"),
    "2304.03442v2.pdf": ("258040990", "Generative Agents: Interactive Simulacra of Human Behavior"),
    "2305.16291v2.pdf": ("258887849", "Voyager: An Open-Ended Embodied Agent with Large Language Models"),
    "2308.00352v7.pdf": ("265301950", "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework"),
    "2310.08560v2.pdf": ("263909014", "MemGPT: Towards LLMs as Operating Systems"),
    "2307.03172v3.pdf": ("259360665", "Lost in the Middle: How Language Models Use Long Contexts"),
    "2401.15884v3.pdf": ("267312595", "Corrective Retrieval Augmented Generation"),
    "2403.14403v2.pdf": ("268553748", "Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large "
                                       "Language Models through Question Complexity"),
}

NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][^\n]{1,90})$")
NUMBER_ONLY = re.compile(r"^\d{1,2}(?:\.\d{1,2}){0,2}\.?$")
STOP = re.compile(r"^(references|bibliography|acknowledge?ments?)$", re.I)
ABSTRACT = re.compile(r"^abstract\.?$", re.I)


def _lines(doc):
    """Yield (text, size, bold) per visual line, page by page."""
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(s["text"].strip() for s in spans)
                size = max(s["size"] for s in spans)
                bold = all((s["flags"] & 16) or "Bold" in s["font"] or "Medi" in s["font"] for s in spans)
                yield text.strip(), round(size, 1), bold


def _clean(text: str) -> str:
    text = re.sub(r"-\n(?=[a-z])", "", text)        # re-join hyphenated words
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def _unsmallcap(text: str) -> str:
    """Small-caps headings come out as 'I NTRODUCTION' or 'R ELATED W ORK'."""
    text = re.sub(r"\b(?:[A-Z] ){2,}[A-Z]\b", lambda m: m.group().replace(" ", ""), text)
    while True:
        joined = re.sub(r"\b([A-Z]) ([A-Z]{2,})\b", r"\1\2", text)
        if joined == text:
            return text
        text = joined


def _title(h: str) -> str:
    """'3 METAGPT: A META-PROGRAMMING FRAMEWORK' -> '3 Metagpt: A Meta-Programming Framework'."""
    letters = [c for c in h if c.isalpha()]
    return h.title() if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8 else h


def _number(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.rstrip(".").split("."))


def _follows(prev: tuple[int, ...], new: tuple[int, ...]) -> bool:
    """Is `new` a plausible next section number after `prev`?

    Allows the next sibling at any level, the first child, and one missed
    heading (3.1 straight after 2.x). This is
    what rejects figure ticks ('1.0', '0.5') and affiliations ('3 Google').
    """
    ok = {prev + (1,)}
    for j in range(len(prev)):
        nxt = prev[:j] + (prev[j] + 1,)
        ok |= {nxt, nxt + (1,)}
    return new in ok


def split_sections(pdf_path: Path) -> tuple[str, list[dict]]:
    import pymupdf

    lines = [(_unsmallcap(t), s, b) for t, s, b in _lines(pymupdf.open(pdf_path))]
    body = Counter(size for _, size, _ in lines).most_common(1)[0][0]
    # Running headers/footers repeat on many pages: drop them everywhere.
    repeated = {t for t, n in Counter(t for t, _, _ in lines).items() if n >= 3 and len(t) > 25}
    lines = [ln for ln in lines if ln[0] not in repeated]

    def is_heading_style(size, bold):
        return bold or size > body + 0.4

    sections, heading, buf, last = [], None, [], (0,)
    i = 0
    while i < len(lines):
        text, size, bold = lines[i]
        new_heading = None
        if is_heading_style(size, bold):
            m = NUMBERED.match(text)
            if ABSTRACT.match(text):
                # Anything before the abstract is title block (affiliations
                # like '2 Google Research'): forget it and restart numbering.
                new_heading, sections, heading, buf, last = "Abstract", [], None, [], (0,)
            elif STOP.match(text) or STOP.match(re.sub(r"^\d+\.?\s*", "", text)):
                break
            elif (m and len(text.split()) <= 12 and not text.rstrip().endswith(".")
                  and not re.search(r",\s*\d", text) and _follows(last, _number(m.group(1)))):
                new_heading, last = f"{m.group(1)} {m.group(2).strip()}", _number(m.group(1))
            elif NUMBER_ONLY.match(text) and i + 1 < len(lines) and _follows(last, _number(text)):
                nxt, nsize, nbold = lines[i + 1]
                # A trailing single lowercase letter is a footnote marker in a
                # table cell ('Prompt Method a'), never a real heading.
                if (is_heading_style(nsize, nbold) and nsize >= body - 1 and nxt[:1].isupper()
                        and not re.search(r" [a-z]$", nxt) and len(nxt.split()) <= 12):
                    new_heading, last = f"{text.rstrip('.')} {nxt}", _number(text)
                    i += 1
        elif NUMBER_ONLY.match(text):        # page numbers in body style
            i += 1
            continue
        if new_heading:
            if heading and buf:
                sections.append((heading, _clean("\n".join(buf))))
            heading, buf = new_heading, []
        elif heading:
            buf.append(text)
        i += 1
    if heading and buf:
        sections.append((heading, _clean("\n".join(buf))))

    # Title-case shouted headings ("2 RELATED WORK" -> "2 Related Work").
    sections = [(_title(h), t) for h, t in sections if len(t) > 80]

    out, pos, abstract = [], 0, ""
    for h, t in sections:
        out.append({"heading": h, "text": t, "start": pos, "end": pos + len(t)})
        pos += len(t) + 2
        if h == "Abstract":
            abstract = t
    return abstract, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "tests/reader/fixtures/papers.json"))
    args = ap.parse_args()

    papers = []
    for name, (cid, title) in PAPERS.items():
        path = Path(args.pdf_dir).expanduser() / name
        if not path.exists():
            sys.exit(f"missing {path}")
        abstract, sections = split_sections(path)
        papers.append({"corpus_id": cid, "title": title, "abstract": abstract,
                       "arxiv_id": name.rsplit("v", 1)[0], "sections": sections})
        chars = sum(len(s["text"]) for s in sections)
        print(f"{name}: {len(sections):>2} sections, {chars:>6} chars  "
              + " | ".join(s["heading"][:28] for s in sections))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(papers, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
