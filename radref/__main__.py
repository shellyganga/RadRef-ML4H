import argparse, json, sys
from .api import score_record


def main():
    ap = argparse.ArgumentParser(
        description="Score prepared RadRef evidence (no model inference)."
    )
    ap.add_argument("--input", required=True, help="JSON object or list of objects")
    ap.add_argument("--vocabulary", required=True, help="Finding vocabulary JSON")
    ap.add_argument("--calibration", help="Optional fitted half-offset JSON")
    ap.add_argument("--output", help="Output JSON; otherwise stdout")
    args = ap.parse_args()
    try:
        with open(args.input) as f:
            records = json.load(f)
        with open(args.vocabulary) as f:
            vocabulary = json.load(f)
        calibration = None
        if args.calibration:
            with open(args.calibration) as f:
                calibration = json.load(f)
        result = (
            [score_record(r, vocabulary, calibration) for r in records]
            if isinstance(records, list)
            else score_record(records, vocabulary, calibration)
        )
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        if args.output:
            with open(args.output, "w") as f:
                f.write(text)
        else:
            sys.stdout.write(text)
    except (ValueError, KeyError, TypeError, OSError) as e:
        ap.exit(2, f"Invalid input: {e}\n")


if __name__ == "__main__":
    main()
