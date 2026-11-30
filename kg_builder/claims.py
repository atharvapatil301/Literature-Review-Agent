import re

import config

_CUES = {t: (sections, re.compile(rx, re.I)) for t, (sections, rx) in config.CUES.items()}


def claim_candidates(sentence: str, section_type: str) -> list[str]:
    """Claim types whose cue matches the sentence in a section where that type is allowed."""
    return [t for t, (sections, rx) in _CUES.items() if section_type in sections and rx.search(sentence)]


def classify_claims(nli, items: list[tuple[str, list[str]]], batch_size: int = 256) -> list[tuple[str, float] | None]:
    """One NLI call for all (sentence, candidate types); keep the best type if its entailment passes."""
    pairs = [(s, config.HYPOTHESES[t]) for s, types in items for t in types]
    if not pairs:
        return [None] * len(items)
    probs = nli.predict(pairs, apply_softmax=True, batch_size=batch_size)
    out, i = [], 0
    for _, types in items:
        scores = [float(probs[i + k][1]) for k in range(len(types))]
        i += len(types)
        best = max(range(len(types)), key=scores.__getitem__, default=None)
        out.append((types[best], scores[best]) if best is not None and scores[best] >= config.CLAIM_THRESHOLD
                   else None)
    return out
