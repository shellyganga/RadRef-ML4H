#!/usr/bin/env python3
"""check_paper_table1.py — recompute Table 1 (tab:within) from the SHIPPED BUNDLE and compare it,
row by row, with what the paper prints.

Why from the bundle and not from the result JSONs: the result JSONs are what produced the paper,
so checking the paper against them proves only that the writing step was faithful. Recomputing the
same-radiograph agreement from `cohort_rexval50.json` + `metrics_all.json` — per-report scores and
per-rater error counts — is an independent path to the same numbers.

Agreement = percentage of same-study report pairs, with distinct metric scores AND distinct
radiologist error counts, that the metric orders the way the radiologists did.
"""

from __future__ import annotations

import collections
import itertools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
import argparse

parser = argparse.ArgumentParser(
    description="Recompute Table 1 from authorized private exports."
)
parser.add_argument(
    "--export-dir",
    required=True,
    help="Directory with cohort_rexval50.json and metrics_all.json",
)
parser.add_argument(
    "--require-complete", action="store_true", help="Fail if any metric lacks coverage"
)
args = parser.parse_args()
EXPORT = args.export_dir

R = json.load(open(os.path.join(EXPORT, "cohort_rexval50.json")))
M = json.load(open(os.path.join(EXPORT, "metrics_all.json")))["rexval50"]
ROWS = {r["row_id"]: r for r in R["rows"]}
BY = collections.defaultdict(list)
for rid, r in ROWS.items():
    BY[r["study_id"]].append(rid)

# what the paper prints: metric -> (false findings, omissions, combined)
PAPER = {
    "GREEN": (71.4, 68.5, 73.9),
    "CRIMSON": (77.7, 68.7, 76.9),
    "RadFact": (76.9, 55.8, 72.6),
    "RadGraph": (67.2, 49.7, 65.3),
    "RadRef-Claim|kappa=0 [MedGemma-27B]": (69.8, 70.2, 73.1),
    "RadRef-Claim|kappa=0.5 [MedGemma-27B]": (71.3, 71.1, 76.1),
}
LABEL = {
    "RadGraph": "RadGraph-F1",
    "RadRef-Claim|kappa=0 [MedGemma-27B]": "RadRef",
    "RadRef-Claim|kappa=0.5 [MedGemma-27B]": "+ calibration",
}


def gamma(cell, target):
    ok = n = 0
    for rids in BY.values():
        for a, b in itertools.combinations(rids, 2):
            sa = M[a]["candidate"].get(cell)
            sb = M[b]["candidate"].get(cell)
            ta = ROWS[a]["radiologist_error_counts"]["targets"][target]
            tb = ROWS[b]["radiologist_error_counts"]["targets"][target]
            if sa is None or sb is None or ta == tb or sa == sb:
                continue
            n += 1
            ok += 1 if ((sa > sb) == (ta < tb)) else 0
    return (100.0 * ok / n if n else None), n


def main():
    print(
        "Table 1 (tab:within) recomputed from the shipped bundle.  TOL = 0.06 points.\n"
    )
    print(f"{'metric':<16}{'false findings':>22}{'omissions':>22}{'combined':>22}")
    bad, unver = [], []
    for cell, (ph, po, pb) in PAPER.items():
        got = [gamma(cell, t)[0] for t in ("hallucinations", "omissions", "both")]
        cov = sum(1 for r in M.values() if r["candidate"].get(cell) is not None)
        cells = []
        for g, p in zip(got, (ph, po, pb)):
            if g is None:
                cells.append(f"     n/a vs {p:5.1f}  ?")
            elif abs(g - p) <= 0.06:
                cells.append(f"{g:8.2f} vs {p:5.1f} OK")
            else:
                cells.append(f"{g:8.2f} vs {p:5.1f} **")
        if any(g is None for g in got):
            unver.append((cell, cov))
        elif any(abs(g - p) > 0.06 for g, p in zip(got, (ph, po, pb))):
            bad.append(cell)
        print(f"{LABEL.get(cell, cell):<16}" + "".join(f"{c:>22}" for c in cells))
    print()
    print(
        f"  rows reproducing the paper exactly : {len(PAPER) - len(bad) - len(unver)}"
        f" of {len(PAPER)}"
    )
    if bad:
        print(f"  ** DISAGREE: {bad}")
    for cell, cov in unver:
        print(f"  ?  NOT VERIFIABLE: {cell} has {cov}/200 values in the bundle")
    return 1 if bad or (args.require_complete and unver) else 0


if __name__ == "__main__":
    raise SystemExit(main())
