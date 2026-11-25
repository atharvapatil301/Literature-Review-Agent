"""Run the Writer once on the mock evidence with a real model.

    python scripts/try_writer.py                       # model from .env
    python scripts/try_writer.py openai:gpt-5-mini     # or pass one explicitly

Prints the draft as JSON so you can read what the model produced.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for tests.*

from litreview.llm import get_chat_model
from litreview.writer import build_writer_graph
from litreview.writer.llm_generator import make_llm_generator
from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else None
    llm = get_chat_model(model)
    writer = build_writer_graph(make_llm_generator(llm))
    out = writer.invoke({
        "query_id": QUERY_ID, "query": QUERY, "sub_questions": SUB_QUESTIONS,
        "evidence": EVIDENCE, "mode": "draft",
    })
    draft = out["draft"]
    print(json.dumps(draft.model_dump(), indent=2, default=list))
    v = draft.validation
    print(f"\nclaims: {len(draft.all_claims())}  uncited: {len(v.uncited_claims)}  "
          f"invalid-reference rate: {v.invalid_reference_rate:.2f}  "
          f"tokens: {draft.usage.total_tokens}  latency: {draft.usage.latency_s}s")


if __name__ == "__main__":
    main()
