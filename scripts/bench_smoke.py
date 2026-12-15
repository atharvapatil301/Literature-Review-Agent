"""Day-0 smoke solvers: fixed output, no pipeline. Used to check that an
AstaBench task loads and its scorer runs in this venv. Not used for measurements."""

import json

from inspect_ai.solver import Generate, TaskState, solver


@solver
def fixed_pfb(paper_id: str = "265660036"):
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.output.completion = json.dumps(
            {
                "output": {
                    "query_id": state.sample_id,
                    "results": [
                        {
                            "paper_id": str(paper_id),
                            "markdown_evidence": "Fixed smoke-test evidence (2024).",
                        }
                    ],
                }
            }
        )
        return state

    return solve


@solver
def fixed_sqa():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.output.completion = json.dumps(
            {
                "sections": [
                    {
                        "title": "Smoke",
                        "text": "Fixed smoke-test answer [1].",
                        "citations": [
                            {
                                "id": "[1]",
                                "title": "Fixed paper",
                                "snippets": ["Fixed snippet."],
                            }
                        ],
                    }
                ]
            }
        )
        return state

    return solve
