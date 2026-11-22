"""Writer agent: evidence in, cited claim-level draft out. Uses no tools."""

from .graph import build_writer_graph, make_writer_node
from .stub_generator import stub_generator

__all__ = ["build_writer_graph", "make_writer_node", "stub_generator"]
