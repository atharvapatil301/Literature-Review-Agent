"""Single-agent arm for RQ1: one ReAct agent with the multi-agent arm's tools and role instructions.

See src/litreview/single/README.md.
"""

from .agent import (
    DEFAULT_RECURSION_LIMIT, SingleAgentResult, SingleAgentRunner, build_react_agent,
    render_transcript, run_agent_loop,
)
from .prompts import ROLE_INSTRUCTIONS, build_system_prompt
from .session import ResearchSession
from .tools import make_tools

__all__ = [
    "SingleAgentRunner", "SingleAgentResult", "DEFAULT_RECURSION_LIMIT", "build_react_agent",
    "run_agent_loop", "render_transcript", "build_system_prompt", "ROLE_INSTRUCTIONS",
    "ResearchSession", "make_tools",
]
