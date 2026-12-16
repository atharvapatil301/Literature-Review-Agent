"""Inspect solvers for the benchmark tasks

    inspect eval astabench/sqa -T split=dev -T with_search_tools=false \
      -T scorer_model=google/gemini-3.5-flash \
      --solver src/litreview/pipeline/bench.py@answer -S variant=multi_kg \
      --limit 2 --max-samples 1

The multi-agent arms run the graph from `graph.build_pipeline`. The single-agent
arms are added in B2 and raise until then. One S2Client and one Neo4j driver are
shared for the whole eval, so keep `--max-samples` at 1-2.
"""

import asyncio
import atexit
import logging
import os

from dotenv import load_dotenv
from inspect_ai.solver import Generate, TaskState, solver

from litreview.checker import CitationChecker, LLMVerifier, make_checker_node
from litreview.checker.judge_llm import get_judge_model
from litreview.kg import build_kg_graph, make_kg_node
from litreview.kg.apis import ArxivClient, S2Client
from litreview.kg.neo4j_client import Neo4jKG
from litreview.llm import get_chat_model
from litreview.planner import make_planner_node
from litreview.reader import build_reader_graph, make_reader_node
from litreview.writer import build_writer_graph, make_llm_generator, make_writer_node, to_sqa_json
from litreview.pipeline.graph import build_pipeline

log = logging.getLogger(__name__)

USE_KG = {"multi_kg": True, "multi_nokg": False, "single_kg": True, "single_nokg": False}


def parse_variant(variant: str) -> bool:
    """Return use_kg for an RQ1 variant; the single-agent arms are B2."""
    if variant not in USE_KG:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(USE_KG)}")
    if variant.startswith("single"):
        raise NotImplementedError(f"{variant} is the single-agent arm; added in B2")
    return USE_KG[variant]


def build_answer_graph(variant: str):
    """The multi-agent graph for one variant. Clients live until the process exits."""
    use_kg = parse_variant(variant)
    load_dotenv()
    llm = get_chat_model()
    s2 = S2Client(os.getenv("S2_API_KEY"))
    kg = None
    if use_kg:
        password = os.getenv("NEO4J_PASSWORD")
        if not password:
            raise RuntimeError("Set NEO4J_PASSWORD in .env for KG arms.")
        kg = Neo4jKG.connect(
            os.getenv("NEO4J_URI") or "bolt://localhost:7687",
            os.getenv("NEO4J_USER") or "neo4j",
            password,
        )
        atexit.register(kg.close)
    return build_pipeline(
        planner_node=make_planner_node(llm),
        kg_node=make_kg_node(
            build_kg_graph(llm, kg, s2, ArxivClient(), use_kg=use_kg)
        ),
        reader_node=make_reader_node(build_reader_graph(llm)),
        writer_node=make_writer_node(build_writer_graph(make_llm_generator(llm))),
        checker_node=make_checker_node(CitationChecker(LLMVerifier(get_judge_model()))),
        s2=s2,
    )


async def run_answer(
    graph,
    *,
    query: str,
    query_id: str,
    insertion_date: str | None = None,
) -> tuple[str, dict]:
    """Run the pipeline on one question and return (SQA JSON, log metadata).

    `graph.invoke` is synchronous, so it runs in a worker thread to keep Inspect's
    event loop free.
    """
    state = {"query_id": query_id, "query": query}
    if insertion_date:
        state["insertion_date"] = insertion_date
    out = await asyncio.to_thread(graph.invoke, state)
    draft = out.get("draft")
    if draft is None:
        raise RuntimeError(f"pipeline produced no draft for {query_id}")
    metadata = {
        "budget_used": out.get("budget_used") or {},
        "date_filter_counts": out.get("date_filter_counts") or {},
        "candidates": [c.model_dump() for c in out.get("candidates") or []],
    }
    return to_sqa_json(draft), metadata


@solver
def answer(variant: str = "multi_kg"):
    graph = build_answer_graph(variant)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        query = state.metadata.get("initial_prompt") or state.metadata.get("raw_query")
        if not query:
            raise ValueError(f"sample {state.sample_id} has no initial_prompt/raw_query")
        try:
            completion, metadata = await run_answer(
                graph,
                query=query,
                query_id=str(state.sample_id),
                insertion_date=state.metadata.get("insertion_date"),
            )
        except Exception:
            log.exception("pipeline failed for sample %s", state.sample_id)
            raise
        state.metadata.update(metadata)
        state.output.completion = completion
        return state

    return solve
