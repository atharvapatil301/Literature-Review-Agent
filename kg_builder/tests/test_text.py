import itertools
import unicodedata

import pytest
from hypothesis import given
from hypothesis import strategies as st

import config
from textutils import chunk_section, clean, sentence_at, split_sentences


def words(s: str) -> int:
    return len(s.split())


def assert_tiles(spans, start, end):
    assert spans[0][0] == start
    assert spans[-1][1] == end
    for (_, e), (next_s, _) in itertools.pairwise(spans):
        assert e == next_s
    assert all(s < e for s, e in spans)


@pytest.mark.parametrize("text, expected", [
    ("\nabc", " abc"),
    ("He\tllo", "He llo"),
    ("\x00example", " example"),
    ("a\r\nb", "a  b"),
    ("no control", "no control"),
    ("a\x80b\x85c\x9fd", "a b c d"),
    ("x\u2028y\u2029z", "x y z"),
])
def test_clean(text, expected):
    assert clean(text) == expected
    assert len(clean(text)) == len(text)


@given(st.text())
def test_clean_keeps_length_and_drops_control_chars(s):
    out = clean(s)
    assert len(out) == len(s)
    assert not any(unicodedata.category(c) in {"Cc", "Zl", "Zp"} for c in out)


@pytest.mark.parametrize("text, expected", [
    ("We use e.g. BERT. It Works", ["We use e.g. BERT. ", "It Works"]),
    ("Zhang et al. theorize this.", ["Zhang et al. theorize this."]),
    ("Fig. 3 illustrates xyz. Tab. 5 confirms it. "
     "We pit A vs. B in Sec. 5 to highlight the differences, i.e. which one runs faster.",
     ["Fig. 3 illustrates xyz. ", "Tab. 5 confirms it. ",
      "We pit A vs. B in Sec. 5 to highlight the differences, i.e. which one runs faster."]),
])
def test_split_sentences(text, expected):
    spans = split_sentences(text, 0, len(text))
    assert [text[s:e] for s, e in spans] == expected
    assert_tiles(spans, 0, len(text))


@pytest.mark.parametrize("text, expected", [
    ("Work is done in large distances.Current tools are slow.In this paper we review them.",
     ["Work is done in large distances.", "Current tools are slow.", "In this paper we review them."]),
    ("A value in (a, b).Under this view it works.", ["A value in (a, b).", "Under this view it works."]),
    ("See Theorem 1.2.Suppose x holds.", ["See Theorem 1.2.", "Suppose x holds."]),
    ("Let H = R d .One often uses it.", ["Let H = R d .", "One often uses it."]),
    ("Smith et al.Proposed a model.", ["Smith et al.Proposed a model."]),
    ("We use e.g.Adam here.", ["We use e.g.Adam here."]),
    ("See Fig.3 for the details.", ["See Fig.3 for the details."]),
    ("The U.S.Army used it.", ["The U.S.Army used it."]),
])
def test_split_sentences_without_a_space_after_the_stop(text, expected):
    spans = split_sentences(text, 0, len(text))
    assert [text[s:e] for s, e in spans] == expected
    assert_tiles(spans, 0, len(text))


def test_split_sentences_empty_range_gives_no_spans():
    assert split_sentences("abc", 1, 1) == []


def test_split_sentences_returns_absolute_offsets():
    text = "Skip me. Keep this. And this."
    spans = split_sentences(text, len("Skip me. "), len(text))
    assert [text[s:e] for s, e in spans] == ["Keep this. ", "And this."]


def make_sentences(n_sentences: int, words_per_sentence: int) -> str:
    out, i = [], 0
    for _ in range(n_sentences):
        out.append(" ".join(f"W{i + k}" for k in range(words_per_sentence)) + ".")
        i += words_per_sentence
    return " ".join(out)


HAND_WRITTEN = (
    "The cat sat on the mat. It was a sunny day! Did the dog notice? "
    "Probably not. Birds sang outside the window."
)
SYNTHETIC_2000 = make_sentences(200, 10)
LONG_SENTENCE_700 = " ".join(f"w{i}" for i in range(700)) + "."


@pytest.mark.parametrize("text, start, end, max_words, expected_words", [
    ("Intro line. " + HAND_WRITTEN + " Outro line.",
     len("Intro line. "), len("Intro line. " + HAND_WRITTEN), 8, [6, 5, 6, 5]),
    (SYNTHETIC_2000, 0, len(SYNTHETIC_2000), 300, [300] * 6 + [200]),
    (LONG_SENTENCE_700, 0, len(LONG_SENTENCE_700), 300, [300, 300, 100]),
    ("  a b c d e f g.", 0, len("  a b c d e f g."), 3, [3, 3, 1]),
])
def test_chunk_section(text, start, end, max_words, expected_words):
    chunks = chunk_section(text, start, end, max_words=max_words)
    assert [words(text[s:e]) for s, e in chunks] == expected_words
    assert_tiles(chunks, start, end)
    assert "".join(text[s:e] for s, e in chunks) == text[start:end]


@pytest.mark.parametrize("text", ["", "   "])
def test_chunk_section_empty_or_blank_gives_no_chunks(text):
    assert chunk_section(text, 0, len(text)) == []


@given(st.text(alphabet="aZ1 .!?(", max_size=2000))
def test_chunks_tile_any_text(text):
    chunks = chunk_section(text, 0, len(text), max_words=5)
    if not text.strip():
        assert chunks == []
    else:
        assert_tiles(chunks, 0, len(text))
        assert all(words(text[s:e]) <= 5 for s, e in chunks)


def test_sentence_at_edges():
    text = "First one. Second one."
    spans = split_sentences(text, 0, len(text))
    assert spans == [(0, 11), (11, 22)]
    assert sentence_at(spans, 0) == (0, 11)
    assert sentence_at(spans, 10) == (0, 11)
    assert sentence_at(spans, 11) == (11, 22)
    assert sentence_at(spans, 21) == (11, 22)


def test_chunk_size_default_comes_from_config(monkeypatch):
    monkeypatch.setattr(config, "MAX_WORDS", 3)
    text = "  a b c d e f g."
    assert [len(text[s:e].split()) for s, e in chunk_section(text, 0, len(text))] == [3, 3, 1]
