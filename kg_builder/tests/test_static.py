import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SOURCES = sorted(ROOT.glob("*.py"))
TESTS = sorted((ROOT / "tests").glob("test_*.py"))

SINGLE_DEF: dict[str, str] = {"clean": "textutils.py", "to_mentions": "extract.py",
                              "to_relations": "extract.py", "norm_doi": "build_graph.py",
                              "find_arxiv": "build_graph.py", "norm_title": "build_graph.py",
                              "normalize": "build_graph.py", "validate_export": "build_graph.py"}


def functions(path: Path) -> list[ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]


def is_pytest_raises(node: ast.AST) -> bool:
    return isinstance(node, ast.With) and any(
        isinstance(item.context_expr, ast.Call)
        and ast.unparse(item.context_expr.func) == "pytest.raises"
        for item in node.items
    )


def test_every_test_asserts():
    offenders = [
        f"{path.name}:{fn.name}"
        for path in TESTS
        for fn in functions(path)
        if fn.name.startswith("test_")
        and not any(isinstance(n, ast.Assert) or is_pytest_raises(n) for n in ast.walk(fn))
    ]
    assert offenders == []

def test_no_oom_handler():
    offenders = [p.name for p in SOURCES if "OutOfMemoryError" in p.read_text(encoding="utf-8")]
    assert offenders == []


def test_single_definitions():
    defined = {p.name: [fn.name for fn in functions(p)] for p in SOURCES}
    for name, home in SINGLE_DEF.items():
        where = [file for file, names in defined.items() for n in names if n == name]
        assert where == [home], f"{name} defined in {where}, expected only in {home}"

def test_textutils_imports_no_ml_or_hf():
    code = "import textutils, sys; assert not {'torch', " \
    "'transformers', 'huggingface_hub'} & set(sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr

def test_hub_access_only_in_select_papers():
    offenders = [p.name for p in SOURCES if p.name != "select_papers.py"
                 and re.search(r"\b(hf_hub_download|HfApi)\b", p.read_text(encoding="utf-8"))]
    assert offenders == []


def test_no_hf_token_in_source():
    offenders = [p.name for p in [*SOURCES, *TESTS]
                 if re.search(r"hf_[A-Za-z0-9]{30,}", p.read_text(encoding="utf-8"))]
    assert offenders == []


ML_AND_HUB = {"torch", "gliner", "huggingface_hub", "sentence_transformers", "transformers"}
MAY_IMPORT_ML = {"select_papers.py", "extract.py", "build_graph.py"}


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    return {name.split(".")[0] for name in names}


def test_ml_and_hub_imports_only_in_pipeline_scripts():
    offenders = [p.name for p in SOURCES if p.name not in MAY_IMPORT_ML and imported_modules(p) & ML_AND_HUB]
    assert offenders == []


WALKTHROUGH = ROOT / "WALKTHROUGH.md"
needs_walkthrough = pytest.mark.skipif(not WALKTHROUGH.exists(),
                                       reason="WALKTHROUGH.md is gitignored, so a fresh clone has none")


def walkthrough_steps() -> list[str]:
    text = WALKTHROUGH.read_text(encoding="utf-8").split("\n## Appendix")[0]
    return re.split(r"^(?=## Step )", text, flags=re.M)[1:]


@needs_walkthrough
def test_walkthrough_hours():
    hours = [float(h) for st in walkthrough_steps()
             for h in re.findall(r"^## Step \d+:.*\((\d+(?:\.\d+)?) h\)$", st, re.M)]
    assert len(hours) == 11
    assert 18 <= sum(hours) <= 20


@needs_walkthrough
def test_walkthrough_steps_have_every_section():
    required = ("**Goal:**", "**Why", "**Pitfalls:**", "**Tests", "**Done when:**")
    missing = [(st.splitlines()[0], r) for st in walkthrough_steps() for r in required if r not in st]
    missing += [(st.splitlines()[0], "**Build or **Contents:**") for st in walkthrough_steps()
                if "**Build" not in st and "**Contents:**" not in st]
    assert missing == []


@needs_walkthrough
def test_walkthrough_code_blocks_are_short():
    lengths, n = [], None
    for line in WALKTHROUGH.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("```"):
            lengths, n = (lengths + [n], None) if n is not None else (lengths, 0)
        elif n is not None:
            n += 1
    assert lengths and max(lengths) <= 15


def test_no_orchestration_framework_container_image_or_multi_gpu():
    frameworks = {"airflow", "prefect", "luigi", "dagster", "ray", "dask", "kedro", "metaflow"}
    offenders = [p.name for p in SOURCES if imported_modules(p) & frameworks]
    offenders += [p.name for p in SOURCES
                  if re.search(r"torch\.distributed|DataParallel|accelerate", p.read_text(encoding="utf-8"))]
    offenders += [p.name for p in ROOT.iterdir() if p.name.startswith("Dockerfile") or "compose" in p.name]
    assert offenders == []


def script(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_import_script_loads_every_exported_file_with_its_label():
    import build_graph as bg

    args = re.findall(r"--(nodes|relationships)=(?:([\w:]+)=)?/import/(\w+)\.csv\.gz", script("import.sh"))
    assert len(args) == 23
    assert {name: (kind, label or None) for kind, label, name in args} == \
        {**{n: ("nodes", lab) for n, lab in bg.NODE_LABELS.items()},
         **{n: ("relationships", t) for n, t in bg.REL_TYPES.items()}}
    assert "--bad-tolerance=0" in script("import.sh")


def test_schema_has_a_uniqueness_constraint_per_node_key_and_three_fulltext_indexes():
    keys = set(re.findall(r"FOR \(\w+:(\w+)\) REQUIRE \w+\.(\w+) IS UNIQUE", script("schema.cypher")))
    assert keys == {("Work", "work_id"), ("Author", "author_id"), ("Section", "section_id"), ("Chunk", "chunk_id"),
                    ("Entity", "entity_id"), ("Claim", "claim_id"), ("Theme", "theme_id")}
    assert set(re.findall(r"CREATE FULLTEXT INDEX (\w+)", script("schema.cypher"))) == {"paper_ft", "chunk_ft", "entity_ft"}
    assert "db.awaitIndexes" in script("schema.cypher")


def test_checks_cover_the_six_sanity_queries_each_returning_violations():
    code = "\n".join(line for line in script("checks.cypher").splitlines() if not line.strip().startswith("//"))
    statements = [s for s in code.split(";") if s.strip()]
    names = [re.search(r"'(\w+)' AS check", s).group(1) for s in statements]
    assert sorted(names) == sorted(["orphan_chunks", "entity_sublabels", "branching_next_chunk",
                                    "papers_without_section", "claims_without_evidence", "indexes_online"])
    assert all("AS violations" in s or ", violations" in s for s in statements)
    assert all(re.search(r"WITH count\(\w+\) AS violations|sum\(CASE", s) for s in statements)
