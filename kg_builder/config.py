from pathlib import Path

ROOT = Path(__file__).parent
WORK = ROOT / "work"
PAPERS_DIR = WORK / "papers"
EXTRACT_DIR = WORK / "extract"
TMP_DIR = WORK / "tmp"
OUT_DIR = ROOT / "out"

REPO = "AlgorithmicResearchGroup/s2orc_full"
READ_COLS = ["corpus_id", "external_ids", "title", "authors", "abstract", "sections", "references"]

N_PAPERS = 200_000
PART_SIZE = 2000
MAX_CHARS = 16_000
MAX_WORDS = 300
BODY_LANG_CHARS = 3000
MAX_QUOTE = 300
MAX_AUTHOR_CHARS = 100  # longer S2ORC "names" are affiliations or parse junk; Neo4j keys stop at 8,164 bytes

SECTION_RULES = [
    ("introduction", r"introduction|motivation"),
    ("experiment", r"experiment|evaluation|result|empirical|benchmark"),
    ("conclusion", r"conclusion|discussion|summary|future work"),
    ("method", r"method|approach|proposed|model|framework|algorithm|architecture"),
]
SECTION_DROP = r"^(fig|figure|table)\b"
MAX_HEADING = 80

ENTITY_LABELS = {
    "Method": "technique, algorithm or approach",
    "Task": "problem or task being solved",
    "Dataset": "named dataset or benchmark",
    "Metric": "evaluation measure",
    "Model": "specific named trained model or architecture, e.g. BERT, ResNet-50",
}
RELATIONS = {
    "used for": "USED_FOR",
    "evaluated on": "EVALUATED_ON",
    "compared with": "COMPARED_WITH",
    "trained on": "TRAINED_ON",
    "part of": "PART_OF",
    "subclass of": "SUBCLASS_OF",
}
FAMILY = {"Method": "MM", "Model": "MM", "Dataset": "Dataset", "Task": "Task", "Metric": "Metric"}
DOMAIN_RANGE = {
    "USED_FOR": ({"Method", "Model", "Dataset"}, {"Task", "Method", "Model"}),
    "EVALUATED_ON": ({"Method", "Model"}, {"Dataset", "Task", "Metric"}),
    "COMPARED_WITH": ({"Method", "Model"}, {"Method", "Model"}),
    "TRAINED_ON": ({"Method", "Model"}, {"Dataset"}),
}
STOPLIST = {
    "method", "methods", "approach", "approaches", "model", "models", "task", "tasks", "dataset", "datasets",
    "algorithm", "algorithms", "framework", "system", "technique", "techniques", "analysis", "evaluation",
    "methodology", "result", "results", "performance", "experiment", "experiments", "data", "training",
    "simulation", "simulations", "simulation results", "experimental results", "state-of-the-art",
    "this paper", "this work", "our method", "our approach", "our model", "our framework", "our system", "our work",
    "proposed method", "proposed methods", "proposed approach", "proposed model", "proposed framework",
    "proposed system", "proposed algorithm", "previous work", "previous works", "previous approaches", "prior work",
    "existing methods", "existing approaches", "baseline", "baselines", "baseline models", "baseline methods",
    "state-of-the-art methods", "training set", "test set", "training data", "test data",
}
ENTITY_DROP = (r"^(section|sec|figure|fig|table|tab|lemma|theorem|corollary|proposition|definition|algorithm|eq"
               r"|equation|appendix|step|id)[\s.]+\d+(\.\d+)*$|arxiv:|\(\d{4}\)"
               r"|^(two|three|four|five|six|seven|eight|nine|ten|several|many|both|all|these|those)\s+(\w+\s+)?"
               r"(methods|models|datasets|approaches|baselines|algorithms|tasks|metrics|experiments|techniques)$")

ENT_THRESHOLD = 0.4
REL_THRESHOLD = 0.5
CLAIM_THRESHOLD = 0.7
MERGE_THRESHOLD = 0.9
CO_MENTION_MIN = 3
COUPLING_MAX_FRAC = 0.01
COUPLING_TOP_K = 20
EXTERNAL_TITLE_MIN_CITERS = 2

CUES = {
    "contribution": ({"abstract", "introduction"},
                     r"\b(we|this (paper|work|article)) (propose|present|introduce|develop)s?\b"
                     r"|\bour (main )?contributions?\b"),
    "finding": ({"abstract", "experiment", "conclusion"},
                r"\b(results?|experiments?) (show|demonstrate|indicate|suggest)s?\b"
                r"|\bwe (show|find|found|observe) that\b|\boutperform(s|ed)?\b|\bachiev(e|es|ed)\b"),
    "limitation": ({"experiment", "conclusion"},
                   r"(?<!space )\blimitations?\b|\bdrawbacks?\b|\bfails? to\b|\bdoes not (scale|generalize|handle)\b"
                   r"|\bhowever, (our|the proposed)\b"),
    "future_work": ({"conclusion"},
                    r"\bfuture (work|research|directions?)\b|\bin the future\b|\bwe plan to\b"
                    r"|\bremains? (an )?open\b"),
}
HYPOTHESES = {
    "contribution": "This sentence describes what the authors propose or contribute.",
    "finding": "This sentence reports how well a method performed.",
    "limitation": "This sentence describes a limitation or weakness of the work.",
    "future_work": "This sentence describes work the authors plan to do in the future.",
}

GLINER_ID = "knowledgator/gliner-relex-large-v1.0"
NLI_ID = "cross-encoder/nli-MiniLM2-L6-H768"
EMBED_ID = "sentence-transformers/all-MiniLM-L6-v2"
