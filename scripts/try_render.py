"""Run the Writer on the mock evidence and print the ScholarQA-CS2 answer JSON.

    python scripts/try_render.py                 # model from .env
    python scripts/try_render.py --gaps          # also render gap notes
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root, for tests.*

from litreview.llm import get_chat_model
from litreview.writer import build_writer_graph, make_llm_generator, to_sqa_json
from tests.writer.mock_data import EVIDENCE, QUERY, QUERY_ID, SUB_QUESTIONS


def main():
    include_gaps = "--gaps" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    llm = get_chat_model(args[0] if args else None)
    out = build_writer_graph(make_llm_generator(llm)).invoke({
        "query_id": QUERY_ID, "query": QUERY, "sub_questions": SUB_QUESTIONS,
        "evidence": EVIDENCE, "mode": "draft",
    })
    print(to_sqa_json(out["draft"], include_gaps=include_gaps, indent=2))


if __name__ == "__main__":
    main()
