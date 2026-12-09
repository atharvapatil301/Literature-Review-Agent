import pytest

import build_graph as bg
import claims
import config
import extract as ex
from textutils import split_sentences

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module", autouse=True)
def torch():
    """Imported here, not at module level: collection must not pay for torch when -m 'not gpu' deselects us."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    return torch


@pytest.fixture(scope="module")
def gliner(torch):
    from gliner import GLiNER

    return GLiNER.from_pretrained(config.GLINER_ID, map_location="cuda", dtype=torch.float16)


@pytest.fixture(scope="module")
def nli():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.NLI_ID, device="cuda")


def test_bert_squad_f1_entities_and_trained_on(gliner):
    text = "We fine-tune BERT on SQuAD and report F1."
    chunk = {"paper_id": 1, "chunk_idx": 0, "start": 0, "end": len(text), "text": text}
    ents, rels = ex.run_gliner(gliner, [chunk], batch_size=2)
    sents = split_sentences(text, 0, len(text))
    labels = {(m["text"], m["label"]) for m in ex.to_mentions(chunk, ents[0], sents, text)}
    assert {("BERT", "Model"), ("SQuAD", "Dataset"), ("F1", "Metric")} <= labels
    triples = {(r["head_text"], r["rel"], r["tail_text"]) for r in ex.to_relations(chunk, rels[0], sents, text)}
    assert ("BERT", "TRAINED_ON", "SQuAD") in triples


def test_future_work_sentence_is_classified_future_work(nli):
    s = "In future work, we plan to extend this to video."
    assert claims.classify_claims(nli, [(s, list(config.HYPOTHESES))], batch_size=64)[0][0] == "future_work"


def test_merge_names_with_real_community_detection(fake_embed):
    df = {"bert": 3, "bert model": 2, "resnet-50": 2, "resnet-101": 3, "gpt": 2}
    assert bg.merge_names(list(df), df, fake_embed) == \
        {"bert": "bert", "bert model": "bert", "resnet-50": "resnet-50", "resnet-101": "resnet-101", "gpt": "gpt"}
