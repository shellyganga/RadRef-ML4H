"""Primary paper equations only. No historical configurations or model dependencies."""

import math


def brier(report_value, image_belief):
    return -(
        image_belief * (report_value - 1) ** 2 + (1 - image_belief) * report_value**2
    )


def probe_belief(entry):
    return (entry["p"] + 1 - entry["a"]) / 2


def retained_scope(scope, parents):
    present = {n for n, e in scope.items() if probe_belief(e) >= 0.5}
    removed = set()
    for n in present:
        while n in parents:
            n = parents[n]
            if n in present:
                removed.add(n)
    return {n: e for n, e in scope.items() if n not in removed}


def score_prepared(scope, claims, counts, tiers):
    trace = []
    numerator = denominator = 0.0
    ff = 0
    for n, e in scope.items():
        probe = probe_belief(e)
        c = counts.get(n, 0) / 5
        image = max(probe, c)
        report = {"asserted": 1.0, "denied": 0.0, "unmentioned": 0.5}[
            claims.get(n, "unmentioned")
        ]
        s = brier(report, image) - brier(0.5, image)
        w = tiers[n] ** 2 * max(c, abs(2 * image - 1))
        g = math.sqrt(abs(image - 0.5))
        best = max(abs(image - 0.5) - 0.25, 0)
        num = w * g * s
        den = w * best
        numerator += num
        denominator += den
        ff -= int(report == 1 and image < 0.25)
        trace.append(
            {
                "node": n,
                "I_probe": probe,
                "c": c,
                "I_hat": image,
                "R": report,
                "s": s,
                "w": w,
                "g": g,
                "in_num": num,
                "in_den": den,
            }
        )
    return {
        "status": "ok" if denominator > 0 else "undefined_zero_denominator",
        "radref": numerator / denominator if denominator > 0 else None,
        "radref_ff": ff,
        "trace": trace,
    }
