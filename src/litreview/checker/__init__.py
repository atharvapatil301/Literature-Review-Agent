"""Citation checker: verifies each claim of the Writer's draft against the spans it cites,
sends flagged claims back for one revision, and provides the round-0 faithfulness metrics."""

from .checker import CitationChecker
from .verifier import PROMPTS, LLMVerifier, OverlapVerifier, make_verify_citation

__all__ = ["CitationChecker", "LLMVerifier", "OverlapVerifier", "PROMPTS", "make_verify_citation"]
