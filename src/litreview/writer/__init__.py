"""Writer agent: evidence in, cited claim-level draft out. Uses no tools."""

from .graph import build_writer_graph, make_writer_node
from .llm_generator import make_llm_generator
from .prompts import WRITER_INSTRUCTIONS
from .stub_generator import stub_generator

__all__ = [
    "build_writer_graph", "make_writer_node", "make_llm_generator",
    "stub_generator", "WRITER_INSTRUCTIONS",
]
