import bisect
import re

import config
import itertools

_CTRL = {i: " " for i in [*range(32), *range(127, 160), 0x2028, 0x2029]}
_BOUNDARY = re.compile(r"[.!?](?:\s+(?=[A-Z0-9(\[])|(?<=[a-z0-9)\]][.!?])(?=[A-Z][a-z])|(?<=\w\s[.!?])(?=[A-Z][a-z]))")
_ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "Fig.", "Eq.", "vs.", "cf.", "Sec.", "Tab.")
_WORD = re.compile(r"\s*\S+\s*")


def clean(s: str) -> str:
    return s.translate(_CTRL)


def split_sentences(text: str, start: int, end: int) -> list[tuple[int, int]]:
    seg = text[start:end]
    cuts = [m.end() for m in _BOUNDARY.finditer(seg)
            if not seg[: m.start() + 1].endswith(_ABBREVIATIONS)]
    bounds = [0, *cuts, len(seg)]
    return [(start + a, start + b) for a, b in itertools.pairwise(bounds) if b > a]


def _pieces(text: str, start: int, end: int, max_words: int) -> list[tuple[int, int]]:
    """Sentence spans, with any sentence over max_words hard-split at word boundaries."""
    out = []
    for s, e in split_sentences(text, start, end):
        if len(text[s:e].split()) <= max_words:
            out.append((s, e))
            continue
        ws = list(_WORD.finditer(text, s, e))
        for i in range(0, len(ws), max_words):
            out.append((ws[i].start(), ws[min(i + max_words, len(ws)) - 1].end()))
    return out


def chunk_section(text: str, start: int, end: int, max_words: int | None = None) -> list[tuple[int, int]]:
    max_words = config.MAX_WORDS if max_words is None else max_words
    if not text[start:end].strip():
        return []
    chunks, cur_start, cur_end, cur_words = [], None, None, 0
    for s, e in _pieces(text, start, end, max_words):
        w = len(text[s:e].split())
        if cur_start is not None and cur_words + w > max_words:
            chunks.append((cur_start, cur_end))
            cur_start, cur_words = None, 0
        if cur_start is None:
            cur_start = s
        cur_end, cur_words = e, cur_words + w
    chunks.append((cur_start, cur_end))
    return chunks


def sentence_at(spans: list[tuple[int, int]], pos: int) -> tuple[int, int]:
    return spans[bisect.bisect_right([s for s, _ in spans], pos) - 1]
