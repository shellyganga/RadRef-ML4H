"""Half-offset centering from exp_level_shrinkage.py; no reader labels."""

import math
from statistics import mean


def _logit(x):
    x = min(max(x, 1e-4), 1 - 1e-4)
    return math.log(x / (1 - x))


def _sig(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


def fit_offsets(scopes, min_observations=6):
    """Fit once on a calibration cohort: list of {finding: {p,a}} objects.

    Each scope represents a distinct image, not one candidate report.
    """
    from .api import probability

    if min_observations < 1:
        raise ValueError("min_observations must be positive")
    samples = {}
    for scope in scopes:
        for n, e in scope.items():
            p = probability(e["p"], f"{n}.p")
            a = probability(e["a"], f"{n}.a")
            samples.setdefault(n, []).append(_logit((p + 1 - a) / 2))
    levels = {n: mean(v) for n, v in samples.items() if len(v) >= min_observations}
    if not levels:
        raise ValueError("No finding has enough calibration observations")
    grand = mean(levels.values())
    return {
        "offsets": {n: 0.5 * (v - grand) for n, v in levels.items()},
        "strength": 0.5,
        "n_images": len(scopes),
        "min_observations": min_observations,
        "probability_clip": 1e-4,
    }


def apply_offsets(scope, calibration):
    offsets = calibration["offsets"]
    if calibration.get("strength") != 0.5:
        raise ValueError("Expected half-offset calibration")
    if set(offsets) - set(scope):
        raise ValueError("Calibration and scoring vocabularies differ")
    for offset in offsets.values():
        if (
            isinstance(offset, bool)
            or not isinstance(offset, (int, float))
            or not math.isfinite(offset)
        ):
            raise ValueError("Offsets must be finite numbers")
    return {
        n: (
            dict(
                e,
                p=_sig(_logit(e["p"]) - offsets[n]),
                a=1 - _sig(_logit(1 - e["a"]) - offsets[n]),
            )
            if n in offsets
            else dict(e)
        )
        for n, e in scope.items()
    }
