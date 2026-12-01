"""Fake LLM / verifier objects for checker tests. No network."""

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from litreview.checker.verifier import Verdict
from litreview.schemas import Usage


@dataclass
class FakeResponse:
    content: Any
    usage_metadata: dict = None


class FakeLLM:
    """Mimics a LangChain chat model: returns scripted `content` values in order (the last one repeats)."""

    def __init__(self, outputs: Sequence[Any], usage: dict = None):
        self.outputs = list(outputs)
        self.usage = usage if usage is not None else {"input_tokens": 100, "output_tokens": 20}
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(list(messages))
        content = self.outputs.pop(0) if len(self.outputs) > 1 else self.outputs[0]
        return FakeResponse(content, dict(self.usage))


@dataclass
class ScriptedVerifier:
    """Verifier whose label comes from rule(claim, spans); records every call."""

    rule: Callable[[str, Sequence[str]], str]
    calls: list = field(default_factory=list)

    def verify(self, claim, spans):
        self.calls.append((claim, list(spans)))
        return Verdict(self.rule(claim, spans), "scripted", usage=Usage(input_tokens=10, output_tokens=2))
