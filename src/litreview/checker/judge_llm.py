"""The judge's chat model, built with the shared factory (litreview.llm).

The judge is also the evaluation instrument (round-0 results = faithfulness
metric), so it should stay FIXED while the backbone varies across conditions.
Configure it separately in .env:

    LITREVIEW_JUDGE_MODEL=ollama:qwen3.5:9b     # "provider:model"; falls back to LITREVIEW_MODEL

Judge validation favoured qwen3.5:9b with thinking off (see checker/README.md):
    get_judge_model("ollama:qwen3.5:9b", reasoning=False)
"""

import os
import re
from typing import Optional

from ..llm import get_chat_model

_OPENAI_REASONING = re.compile(r"^(o\d|gpt-5)", re.IGNORECASE)


def is_openai_reasoning_model(model: str) -> bool:
    provider, _, name = model.partition(":")
    return provider == "openai" and bool(_OPENAI_REASONING.match(name))


def get_judge_model(model: Optional[str] = None, temperature: Optional[float] = 0.0, **model_kwargs):
    """Chat model for LLMVerifier. Temperature 0 by default; omitted for OpenAI
    reasoning models (o1/o3/o4/gpt-5*), which reject it. model_kwargs go to the
    provider, e.g. reasoning=False (Ollama) or thinking_budget=0 (Gemini)."""
    from dotenv import load_dotenv

    load_dotenv()
    model = model or os.getenv("LITREVIEW_JUDGE_MODEL") or os.getenv("LITREVIEW_MODEL")
    if model and is_openai_reasoning_model(model):
        temperature = None
    return get_chat_model(model, temperature, **model_kwargs)
