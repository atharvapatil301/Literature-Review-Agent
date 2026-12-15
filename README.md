# Group 13: Multi-agent literature-review assistant with KG retrieval

## Setup (everyone)
    git clone <repo-url> && cd <repo>
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e ".[dev,google]"   # or [dev,anthropic] / [dev,openai]
                                     # add kg to run the KG agent, e.g. [dev,google,kg]
    python -m pytest -v

## Layout
    src/litreview/
        schemas.py     shared data contracts (change only via a reviewed PR)
        state.py       shared LangGraph pipeline state (proposal)
        planner/       Planner agent: splits the query into at most 3 sub-questions
        writer/        Writer agent
        checker/       Citation checker (see src/litreview/checker/README.md)
        reader/        Reader agent (see src/litreview/reader/README.md)
        kg/            KG retrieval agent with corrective API fallback; reads the graph kg_builder builds
    tests/
        writer/        one test folder per component
        checker/
        reader/
        kg/
        planner/
    kg_builder/        offline S2ORC -> Neo4j graph builder; separate uv project
                       (Python 3.12, CUDA GPU), see kg_builder/README.md

## Workflow
- Never push to main. Work on a branch, open a pull request, get one review.
- Any change to schemas.py or state.py needs a review from everyone it affects.
- Put API keys in .env (see .env.example). Never commit keys or data files.

