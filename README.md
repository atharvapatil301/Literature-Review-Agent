# Group 13: Multi-agent literature-review assistant with KG retrieval

## Setup (everyone)
    git clone <repo-url> && cd <repo>
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -e ".[dev,google]"   # or [dev,anthropic] / [dev,openai]
    python -m pytest -v

## Layout
    src/litreview/
        schemas.py     shared data contracts (change only via a reviewed PR)
        state.py       shared LangGraph pipeline state (proposal)
        writer/        Writer agent
        checker/       Citation checker (to be added)
        kg/            Knowledge-graph builder and Graph agent (to be added)
    tests/
        writer/        one test folder per component

## Workflow
- Never push to main. Work on a branch, open a pull request, get one review.
- Any change to schemas.py or state.py needs a review from everyone it affects.
- Put API keys in .env (see .env.example). Never commit keys or data files.

## Status
| Component | Owner | Status |
|---|---|---|
| Writer | (your name) | draft + revision mode done; ScholarQA-CS2 renderer next |
| Citation checker | | not started |
| Knowledge graph | | not started |
| Planner / Search / Reader / pipeline graph | unassigned | not started |
