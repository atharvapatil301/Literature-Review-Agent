"""Shared model factory. Every agent gets its chat model from here, so all
agents use the same backbone and decoding settings (a requirement of the
experimental design: models and decoding are held constant across variants).

Configure in .env:
    LITREVIEW_MODEL=anthropic:claude-sonnet-5-5      # "provider:model-name"
    LITREVIEW_TEMPERATURE=0                          # optional; leave empty to use the provider default

The provider package must be installed, e.g. pip install -e ".[anthropic]"
or pip install -e ".[openai]".
"""

import os
from typing import Optional


def get_chat_model(model: Optional[str] = None, temperature: Optional[float] = None, **model_kwargs):
    """Return a LangChain chat model. Arguments override the .env settings.

    model_kwargs are passed to init_chat_model, e.g. reasoning=False (Ollama) or
    thinking_budget=0 (Gemini) to switch off thinking.
    """
    from dotenv import load_dotenv
    from langchain.chat_models import init_chat_model

    load_dotenv()
    model = model or os.getenv("LITREVIEW_MODEL")
    if not model:
        raise RuntimeError(
            "No model configured. Set LITREVIEW_MODEL in .env, "
            "e.g. LITREVIEW_MODEL=anthropic:claude-sonnet-5-5"
        )

    kwargs = dict(model_kwargs)
    if temperature is None:
        env_temp = os.getenv("LITREVIEW_TEMPERATURE", "").strip()
        temperature = float(env_temp) if env_temp else None
    if temperature is not None:
        kwargs["temperature"] = temperature

    return init_chat_model(model, **kwargs)
