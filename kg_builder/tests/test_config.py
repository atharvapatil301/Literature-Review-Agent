import subprocess
import sys
from pathlib import Path

import pytest

import config


def test_sizes():
    assert config.N_PAPERS == 200_000
    assert config.PART_SIZE == 2000
    assert config.MAX_CHARS == 16_000
    assert config.MAX_WORDS == 300
    assert config.BODY_LANG_CHARS == 3000
    assert config.MAX_QUOTE == 300

def test_thresholds():
    assert config.ENT_THRESHOLD == 0.4
    assert config.REL_THRESHOLD == 0.5
    assert config.CLAIM_THRESHOLD == 0.7
    assert config.MERGE_THRESHOLD == 0.9
    assert config.CO_MENTION_MIN == 3
    assert config.COUPLING_MAX_FRAC == 0.01
    assert config.COUPLING_TOP_K == 20
    assert config.EXTERNAL_TITLE_MIN_CITERS == 2

def test_entity_labels():
    assert set(config.ENTITY_LABELS.keys()) == {"Method", "Task", "Dataset", "Metric", "Model"}

def test_relations():
    assert config.RELATIONS == {
        "used for": "USED_FOR",
        "evaluated on": "EVALUATED_ON",
        "compared with": "COMPARED_WITH",
        "trained on": "TRAINED_ON",
        "part of": "PART_OF",
        "subclass of": "SUBCLASS_OF",
    }

def test_import_config_doesnt_load_torch():
    out = subprocess.run(
        [sys.executable, "-c", "import config, sys; assert 'torch' not in sys.modules"],
        check=False, cwd=Path(__file__).parent.parent, capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
