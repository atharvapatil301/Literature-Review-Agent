"""Reader agent: candidate papers in, re-ranked papers and evidence spans out.

Tool: get_evidence (hybrid dense + BM25 retrieval, RRF, Cohere rerank).
See src/litreview/reader/README.md.
"""

from .agent import MAX_ROUNDS, build_reader_graph, make_reader_node, run_reader
from .passages import body_text, chunk_paper, dedup_candidates
from .retrieval import (
    DEFAULT_STRATEGY, STRATEGIES, CloudflareEmbedder, CohereReranker, Retriever, get_evidence, rrf,
)

__all__ = [
    "build_reader_graph", "make_reader_node", "run_reader", "MAX_ROUNDS",
    "get_evidence", "Retriever", "CloudflareEmbedder", "CohereReranker", "rrf",
    "STRATEGIES", "DEFAULT_STRATEGY", "chunk_paper", "dedup_candidates", "body_text",
]
