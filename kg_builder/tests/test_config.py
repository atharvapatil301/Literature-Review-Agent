import config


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
