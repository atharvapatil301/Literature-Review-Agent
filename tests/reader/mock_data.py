"""Small hand-built candidates for the unit tests (made-up text).

Three papers, in the KG agent's output shape (one record per paper, ranked).
P-RAG serves both sub-questions; P-COOK is an off-topic distractor.
"""

from litreview.schemas import CandidatePaper, PaperSection, SubQuestion

QUERY = "How does retrieval augmentation reduce hallucination in language models?"

SUB_QUESTIONS = [
    SubQuestion(sq_id="SQ1", text="Which retrieval methods reduce hallucination in language models?"),
    SubQuestion(sq_id="SQ2", text="How is hallucination measured for retrieval augmented generation?"),
]


def _sections(*pairs):
    out, pos = [], 0
    for heading, text in pairs:
        out.append(PaperSection(heading=heading, text=text, start=pos, end=pos + len(text)))
        pos += len(text) + 2
    return out


RAG_TEXT = (
    "Retrieval augmentation grounds a language model in retrieved documents. "
    "In our experiments, retrieval reduced hallucination rates from 21% to 9% on open-domain questions. "
    "The retriever is a dense bi-encoder trained on question-passage pairs. "
) * 6

RAG_EVAL = (
    "We measure hallucination as the share of generated claims not entailed by the retrieved passages. "
    "An NLI model scores each claim against the evidence. "
) * 5

RAG_ACK = "We thank the reviewers and our funding agencies for their support of this work. " * 3

HALL_TEXT = (
    "Hallucination in language models is measured with factual precision benchmarks. "
    "Human annotators label each generated sentence as supported or unsupported. "
) * 5

COOK_TEXT = (
    "Our recipe generator proposes cooking steps for pasta dishes. "
    "Users rated the generated recipes for taste and novelty. "
) * 5


def make_candidates() -> list[CandidatePaper]:
    rag = dict(corpus_id="1001", title="Retrieval Augmentation Reduces Hallucination",
               abstract="We show retrieval augmentation reduces hallucination in language models.",
               sections=_sections(("1 Method", RAG_TEXT), ("2 Evaluation", RAG_EVAL),
                                  ("Acknowledgements", RAG_ACK)))
    hall = dict(corpus_id="1002", title="Measuring Hallucination",
                abstract="A benchmark for measuring hallucination in generated text.",
                sections=_sections(("1 Benchmark", HALL_TEXT)))
    cook = dict(corpus_id="1003", title="Neural Recipe Generation",
                abstract="We generate cooking recipes with a language model.",
                sections=_sections(("1 Recipes", COOK_TEXT)))
    return [
        CandidatePaper(**rag, sq_ids=["SQ1", "SQ2"], score=0.032,
                       paths=["paper_ft", "cites<-s2:1002"]),
        CandidatePaper(**hall, sq_ids=["SQ2"], score=0.016, paths=["paper_ft"]),
        CandidatePaper(**cook, sq_ids=["SQ1"], score=0.016, paths=["s2_search"]),
    ]
