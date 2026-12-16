"""Inspect solvers for the benchmark tasks.

    inspect eval astabench/sqa ... --solver src/litreview/pipeline/bench.py@answer \
      -S variant=multi_kg
    inspect eval astabench/paper_finder_validation ... \
      --solver src/litreview/pipeline/bench.py@find_papers -S use_kg=false

`answer` runs one RQ1 arm: the multi-agent graph (multi_kg, multi_nokg) or the
single ReAct agent (single_kg, single_nokg; tune its step limit with
-S recursion_limit=N).
`find_papers` runs Planner -> KG agent -> PFB adapter for PaperFindingBench and
LitSearch. One S2Client and one Neo4j driver are shared per eval, so keep
`--max-samples` at 1-2.
"""

import asyncio
import atexit
import json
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
from litreview.reader import build_reader_graph, make_reader_node
from litreview.single import DEFAULT_RECURSION_LIMIT, SingleAgentRunner
from litreview.writer import build_writer_graph, make_llm_generator, make_writer_node, to_sqa_json
from litreview.pipeline.cache import make_cached_planner_node
from litreview.pipeline.graph import build_pipeline
from litreview.pipeline.pfb import to_pfb_output

log = logging.getLogger(__name__)

USE_KG = {"multi_kg": True, "multi_nokg": False, "single_kg": True, "single_nokg": False}


def parse_variant(variant: str) -> bool:
    """Return use_kg for an RQ1 variant."""
    if variant not in USE_KG:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(USE_KG)}")
    return USE_KG[variant]


def is_single(variant: str) -> bool:
    parse_variant(variant)
    return variant.startswith("single")


def _cache_dir() -> str:
    return os.getenv("LITREVIEW_CACHE_DIR") or "data/cache"


def _connect_kg() -> Neo4jKG:
    password = os.getenv("NEO4J_PASSWORD")
    if not password:
        raise RuntimeError("Set NEO4J_PASSWORD in .env for KG arms.")
    kg = Neo4jKG.connect(
        os.getenv("NEO4J_URI") or "bolt://localhost:7687",
        os.getenv("NEO4J_USER") or "neo4j",
        password,
    )
    atexit.register(kg.close)
    return kg


def _s2_client(cache: str) -> S2Client:
    """S2 with pacing/retries tunable when the key is rate-limited."""
    return S2Client(
        os.getenv("S2_API_KEY"),
        cache_dir=f"{cache}/http",
        min_interval=float(os.getenv("LITREVIEW_S2_MIN_INTERVAL") or 1.1),
        max_retries=int(os.getenv("LITREVIEW_S2_RETRIES") or 3),
    )


def build_answer_graph(variant: str):
    """The multi-agent graph for one variant. Clients live until the process exits."""
    use_kg = parse_variant(variant)
    load_dotenv()
    cache = _cache_dir()
    llm = get_chat_model()
    s2 = _s2_client(cache)
    kg = _connect_kg() if use_kg else None
    return build_pipeline(
        planner_node=make_cached_planner_node(llm, f"{cache}/plans"),
        kg_node=make_kg_node(
            build_kg_graph(llm, kg, s2, ArxivClient(cache_dir=f"{cache}/http"), use_kg=use_kg)
        ),
        reader_node=make_reader_node(build_reader_graph(llm)),
        writer_node=make_writer_node(build_writer_graph(make_llm_generator(llm))),
        checker_node=make_checker_node(CitationChecker(LLMVerifier(get_judge_model()))),
        s2=s2,
    )


def build_single_runner(variant: str, recursion_limit: int = DEFAULT_RECURSION_LIMIT) -> SingleAgentRunner:
    """The single-agent arm, with the same model, clients, caches and judge as the multi arms."""
    use_kg = parse_variant(variant)
    load_dotenv()
    cache = _cache_dir()
    return SingleAgentRunner(
        get_chat_model(),
        s2=_s2_client(cache),
        arxiv=ArxivClient(cache_dir=f"{cache}/http"),
        verifier=LLMVerifier(get_judge_model()),
        kg=_connect_kg() if use_kg else None,
        use_kg=use_kg,
        recursion_limit=recursion_limit,
    )


def _round0_metadata(draft, check_report) -> dict:
    """Round-0 citation results, logged the same way for every arm."""
    out = {"validation_round0": draft.validation.model_dump()} if draft is not None else {}
    if check_report is not None:
        out["check_round0"] = check_report.model_dump()
    return out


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
    drafts, checks = out.get("draft_history") or [], out.get("check_history") or []
    if drafts:
        metadata.update(_round0_metadata(drafts[0], checks[0] if checks else None))
    return to_sqa_json(draft), metadata


async def run_single_answer(
    runner,
    *,
    query: str,
    query_id: str,
    insertion_date: str | None = None,
    check_for_metrics: bool = True,
) -> tuple[str, dict]:
    """Run the single agent on one question and return (SQA JSON, log metadata).

    With check_for_metrics, the checker also judges the final answer so the
    faithfulness metrics exist for this arm too. That check does not change the
    answer and is logged apart from budget_used.
    """
    result = await asyncio.to_thread(runner.run, query, query_id, insertion_date)
    metadata = {
        "budget_used": result.budget_used,
        "date_filter_counts": result.date_filter_counts,
        "candidates": [c.model_dump() for c in result.candidates],
        "single_agent": result.trace,
    }
    report = await asyncio.to_thread(runner.check, result.draft) if check_for_metrics else None
    metadata.update(_round0_metadata(result.draft, report))
    if report is not None:
        metadata["metrics_check_tokens"] = report.usage.total_tokens
    return to_sqa_json(result.draft), metadata


def build_find_papers(use_kg: bool):
    """Planner and KG agent for the PFB/LitSearch arms, sharing the request cache."""
    load_dotenv()
    cache = _cache_dir()
    llm = get_chat_model()
    s2 = _s2_client(cache)
    kg = _connect_kg() if use_kg else None
    planner = make_cached_planner_node(llm, f"{cache}/plans")
    kg_node = make_kg_node(
        build_kg_graph(llm, kg, s2, ArxivClient(cache_dir=f"{cache}/http"), use_kg=use_kg)
    )
    return planner, kg_node, s2


def _run_find_papers_sync(planner, kg_node, s2, state: dict, depth: int):
    budget: dict[str, int] = {}
    for node in (planner, kg_node):
        out = node(state)
        state.update(out)
        for key, value in (out.get("budget_used") or {}).items():
            budget[key] = budget.get(key, 0) + value
    candidates = state.get("candidates") or []
    cutoff = state.get("insertion_date")
    dates = s2.dates([c.corpus_id for c in candidates]) if candidates and cutoff else {}
    output, counts = to_pfb_output(
        candidates, dates, insertion_date=cutoff, depth=depth
    )
    return output, counts, budget, candidates


async def run_find_papers(
    planner,
    kg_node,
    s2,
    *,
    query: str,
    query_id: str,
    insertion_date: str | None = None,
    depth: int = 30,
) -> tuple[str, dict]:
    """Run Planner -> KG agent -> PFB adapter and return (envelope JSON, log metadata)."""
    state = {"query_id": query_id, "query": query}
    if insertion_date:
        state["insertion_date"] = insertion_date
    before = s2.cache_stats
    output, counts, budget, candidates = await asyncio.to_thread(
        _run_find_papers_sync, planner, kg_node, s2, state, depth
    )
    after = s2.cache_stats
    metadata = {
        "budget_used": budget,
        "date_filter_counts": counts,
        "candidates": [c.model_dump() for c in candidates],
        "cache": {k: after[k] - before[k] for k in after},
    }
    return json.dumps(output), metadata


@solver
def answer(variant: str = "multi_kg", recursion_limit: int = DEFAULT_RECURSION_LIMIT):
    single = is_single(variant)
    runner = build_single_runner(variant, recursion_limit) if single else build_answer_graph(variant)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        query = state.metadata.get("initial_prompt") or state.metadata.get("raw_query")
        if not query:
            raise ValueError(f"sample {state.sample_id} has no initial_prompt/raw_query")
        run = run_single_answer if single else run_answer
        try:
            completion, metadata = await run(
                runner,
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


@solver
def find_papers(use_kg: bool = False, depth: int = 30):
    planner, kg_node, s2 = build_find_papers(use_kg)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        query = state.metadata.get("raw_query") or state.metadata.get("initial_prompt")
        if not query:
            raise ValueError(f"sample {state.sample_id} has no raw_query/initial_prompt")
        try:
            completion, metadata = await run_find_papers(
                planner, kg_node, s2,
                query=query,
                query_id=str(state.sample_id),
                insertion_date=state.metadata.get("insertion_date"),
                depth=depth,
            )
        except Exception as exc:
            # PFB reads an error key in the answer as a failed sample, so log it and
            # return an empty, valid envelope instead (roadmap 4.2).
            log.exception("find_papers failed for sample %s", state.sample_id)
            state.metadata["error"] = f"{type(exc).__name__}: {exc}"
            completion, metadata = json.dumps({"output": {"results": []}}), {}
        state.metadata.update(metadata)
        state.output.completion = completion
        return state

    return solve
