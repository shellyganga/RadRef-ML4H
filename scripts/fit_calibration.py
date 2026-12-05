"""Fit cohort offsets from prepared image probes, without report labels."""

import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from radref.calibration import fit_offsets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input",
        required=True,
        help="JSON list of probe dictionaries, one per distinct image",
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-observations", type=int, default=6)
    a = ap.parse_args()
    with open(a.input) as f:
        scopes = json.load(f)
    result = fit_offsets(scopes, a.min_observations)
    with open(a.output, "w") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
