"""Same-image reader agreement for newly computed scores."""

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from .pipeline import atomic_json


def evaluate(scores, annotations, field="score"):
    if isinstance(scores, dict) and "rows" in scores:
        scores = scores["rows"]
    if not isinstance(scores, list) or not isinstance(annotations, list):
        raise ValueError("Scores and annotations must be lists")
    by_id = {}
    for row in scores:
        rid = row["id"]
        if rid in by_id:
            raise ValueError("Duplicate score ID")
        value = row[field]
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("Scores must be finite numbers or null")
        by_id[rid] = value
    groups = defaultdict(list)
    seen = set()
    for row in annotations:
        rid = row["id"]
        if not isinstance(rid, str) or not rid or rid in seen:
            raise ValueError("Annotation IDs must be unique nonempty strings")
        seen.add(rid)
        iid = row["image_id"]
        if not isinstance(iid, str) or not iid:
            raise ValueError("Image IDs must be nonempty strings")
        errors = dict(row["errors"])
        for key in ("false_findings", "omissions"):
            v = errors[key]
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
            ):
                raise ValueError("Error counts must be finite and nonnegative")
        errors["combined"] = errors["false_findings"] + errors["omissions"]
        groups[iid].append((by_id.get(rid), errors))
    if set(by_id) - seen:
        raise ValueError("Some score IDs have no reader annotation")
    result = {
        "reports": len(seen),
        "scored_reports": sum(by_id.get(rid) is not None for rid in seen),
        "targets": {},
    }
    for target in ("false_findings", "omissions", "combined"):
        correct = eligible = tied = missing = total = 0
        for rows in groups.values():
            for (sa, ea), (sb, eb) in itertools.combinations(rows, 2):
                total += 1
                if sa is None or sb is None:
                    missing += 1
                elif sa == sb or ea[target] == eb[target]:
                    tied += 1
                else:
                    eligible += 1
                    correct += (sa > sb) == (ea[target] < eb[target])
        result["targets"][target] = {
            "agreement_percent": 100 * correct / eligible if eligible else None,
            "concordant_pairs": correct,
            "eligible_pairs": eligible,
            "excluded_tied_pairs": tied,
            "missing_score_pairs": missing,
            "total_same_image_pairs": total,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument(
        "--field", default="score", choices=("score", "radref", "radref_ff")
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if Path(args.output).exists():
        parser.error("Output already exists; choose a new path")
    result = evaluate(
        json.loads(Path(args.scores).read_text()),
        json.loads(Path(args.annotations).read_text()),
        args.field,
    )
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
