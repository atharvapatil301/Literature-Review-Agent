"""Citation checker: verifies each claim of the Writer's draft against the spans it cites,
sends flagged claims back for one revision, and provides the round-0 faithfulness metrics."""

from .checker import CitationChecker
from .graph import MAX_REVISIONS, build_demo_graph, make_checker_node, route_after_check
from .verifier import CHECKER_INSTRUCTIONS, PROMPTS, LLMVerifier, OverlapVerifier, make_verify_citation

__all__ = [
    "CitationChecker", "CHECKER_INSTRUCTIONS", "LLMVerifier", "OverlapVerifier", "PROMPTS", "make_verify_citation",
    "make_checker_node", "route_after_check", "build_demo_graph", "MAX_REVISIONS",
]
