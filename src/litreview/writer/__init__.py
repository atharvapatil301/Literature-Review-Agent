"""Writer agent: evidence in, cited claim-level draft out. Uses no tools."""

from .graph import build_writer_graph, make_writer_node
from .llm_generator import make_llm_generator
from .prompts import REVISION_INSTRUCTIONS, WRITER_INSTRUCTIONS
from .revision import MAX_REVISIONS, should_revise
from .stub_generator import stub_generator

__all__ = [
    "build_writer_graph", "make_writer_node", "make_llm_generator",
    "stub_generator", "should_revise", "MAX_REVISIONS",
    "WRITER_INSTRUCTIONS", "REVISION_INSTRUCTIONS",
]
