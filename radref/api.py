"""Validated interface to the primary paper equations. No model calls."""

import math
from .core import retained_scope, score_prepared
from .calibration import apply_offsets


def probability(value, label):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{label} must be a finite number in [0, 1]")
    return float(value)


def score_record(record, vocabulary, calibration=None):
    """Score one prepared record; vocabulary must include findings and parents.

    Input probabilities refer to opposed Yes questions. Relevance values are tiers,
    squared here. Five descriptions are required for this primary-config interface.
    Hierarchy filtering uses probe beliefs before adding description evidence.
    """
    names = vocabulary["findings"]
    if not names or len(set(names)) != len(names):
        raise ValueError("Vocabulary must have nonempty, unique findings")
    known = set(names)
    parents = vocabulary.get("parents", {})
    if any(
        not isinstance(n, str) or not n or not isinstance(p, str) or not p
        for n, p in parents.items()
    ):
        raise ValueError("Parent edges must use nonempty string labels")
    for node in parents:
        seen = set()
        while node in parents:
            if node in seen:
                raise ValueError("Vocabulary hierarchy contains a cycle")
            seen.add(node)
            node = parents[node]
    probes = record["probes"]
    if set(probes) != known:
        raise ValueError("Provide one opposed probe pair for every vocabulary finding")
    scope = {}
    for node in names:
        entry = probes[node]
        scope[node] = {
            key: probability(entry[key], f"{node}.{key}") for key in ("p", "a")
        }
    claims = record.get("claims", {})
    if not set(claims).issubset(known):
        raise ValueError("Unknown finding in claims")
    if any(v not in ("asserted", "denied", "unmentioned") for v in claims.values()):
        raise ValueError("Claims must be asserted, denied, or unmentioned")
    counts = record["description_counts"]
    if not set(counts).issubset(known):
        raise ValueError("Unknown finding in description_counts")
    for n, v in counts.items():
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= 5:
            raise ValueError(f"{n}: description count must be an integer from 0 to 5")
    tiers = record["relevance_tiers"]
    if set(tiers) != known:
        raise ValueError("Provide a relevance tier for every finding")
    for n, v in tiers.items():
        probability(v, f"{n}.relevance_tier")
        if v not in (1, 0.7, 0.5, 0.3, 0.1):
            raise ValueError("Relevance tiers must be 1, 0.7, 0.5, 0.3, or 0.1")
    if calibration is not None:
        scope = apply_offsets(scope, calibration)
    retained = retained_scope(scope, parents)
    result = score_prepared(retained, claims, counts, tiers)
    result.update(
        id=record.get("id"),
        configuration="calibrated" if calibration else "primary",
        retained_findings=len(retained),
        removed_findings=sorted(known - set(retained)),
    )
    return result
