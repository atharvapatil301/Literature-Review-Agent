"""The single agent's system prompt: every role's instructions, merged (rule 5.4.2).

The role texts are imported, never copied, so the single-agent arm always runs
with exactly the instructions the multi-agent arm uses. Only the preamble and
the workflow below are new. They say which role applies at which step, and
which tool replaces each hand-off between agents.

The KG and non-KG prompts differ only in the search step, mirroring the
multi-agent KG agent's `use_kg` routing: KG search first, Semantic Scholar for
sub-questions with fewer than MIN_RELEVANT relevant papers; or Semantic
Scholar only.
"""

from ..checker.verifier import CHECKER_INSTRUCTIONS
from ..kg.prompts import GRADE_INSTRUCTIONS, PARSE_INSTRUCTIONS
from ..planner.prompts import PLANNER_INSTRUCTIONS
from ..reader.prompts import SUFFICIENCY_INSTRUCTIONS
from ..writer.prompts import REVISION_INSTRUCTIONS, WRITER_INSTRUCTIONS

MIN_RELEVANT = 3  # the KG agent's min_relevant default: fewer relevant KG papers -> also search S2

#: Role name -> the instructions that role's agent uses in the multi-agent arm.
ROLE_INSTRUCTIONS: dict[str, str] = {
    "Planner": PLANNER_INSTRUCTIONS,
    "Search planning (KG agent: query parsing)": PARSE_INSTRUCTIONS,
    "Relevance grading (KG agent: grading)": GRADE_INSTRUCTIONS,
    "Evidence sufficiency (Reader)": SUFFICIENCY_INSTRUCTIONS,
    "Writer": WRITER_INSTRUCTIONS,
    "Revision (Writer, after the citation check)": REVISION_INSTRUCTIONS,
    "Citation checking (Citation checker)": CHECKER_INSTRUCTIONS,
}

PREAMBLE = """\
You are a literature-review assistant working alone. In the multi-agent version of
this system, separate agents plan, search, grade, read, write and check citations.
You do all of these steps yourself, using the tools you are given.

The instructions each of those agents follows are included below, one section per
role. Follow a role's instructions when you do that role's step. Where a role's
instructions say how to format its reply (JSON, a named field, "return only ..."),
that described the separate agent's output: you act through your tools instead,
and give your answer as described in the workflow.
"""

_SEARCH_KG = f"""\
2. Search. For each sub-question, choose a short keyword phrase and any method,
   dataset, task, metric or model names (Search planning role), then call
   search_kg. Judge which results could help answer the sub-question (Relevance
   grading role). If fewer than {MIN_RELEVANT} results are relevant, also call
   search_semantic_scholar for that sub-question."""

_SEARCH_NOKG = """\
2. Search. For each sub-question, choose a short keyword phrase (Search planning
   role) and call search_semantic_scholar. Judge which results could help answer
   the sub-question (Relevance grading role)."""

_WORKFLOW = """\
Workflow:
1. Plan. Decompose the research question into sub-questions (Planner role). Pass
   the exact sub-question text to the tools; each new sub-question gets an ID
   (SQ1, SQ2, ...) that the tool results show. Later calls may use the ID.
{search}
3. Read. Call get_evidence once per sub-question, passing the corpus_ids of the
   relevant papers. Judge the passages (Evidence sufficiency role). If they are
   not sufficient, call get_evidence once more for that sub-question with up to 3
   extra_queries. Do not read a sub-question more than twice.
4. Write. Draft the answer from the passages only (Writer role). Every passage
   has an evidence ID such as E3; cite those IDs and no others.
5. Check. Call verify_citation once for each factual sentence of your draft
   (Citation checking role describes how it judges). Fix every sentence labelled
   partial or unsupported once (Revision role): narrow it, re-cite it, or drop it.
6. Answer. Give the final answer as your last message, with no further tool calls:
   a title line for each section, then one sentence per line, each factual
   sentence followed by the IDs that support it in brackets, e.g. [E3][E5]. The
   answer is converted into the Writer's structured format afterwards.
"""


def build_system_prompt(use_kg: bool) -> str:
    workflow = _WORKFLOW.format(search=_SEARCH_KG if use_kg else _SEARCH_NOKG)
    roles = "\n\n".join(f"## Role: {name}\n\n{text.strip()}" for name, text in ROLE_INSTRUCTIONS.items())
    return f"{PREAMBLE}\n{workflow}\n# Role instructions\n\n{roles}\n"


FINAL_ANSWER_INSTRUCTIONS = """\
Your research is finished. Return the final answer in the required structure.
- If the research log ends with your written answer, keep its content and
  citations and only restructure it. Otherwise write the answer now from the
  evidence in the log, following the Writer role.
- One sentence per claim. Put evidence IDs in evidence_ids, never in the text.
- Use only these sub-question IDs in sq_ids: {sq_ids}
- Cite only these evidence IDs: {eids}
"""
