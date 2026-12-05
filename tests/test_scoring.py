import copy, json, math, random, unittest
from pathlib import Path
from radref import score_record
from radref.core import brier

ROOT = Path(__file__).resolve().parents[1]


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.r = json.loads((ROOT / "examples/prepared_report.json").read_text())
        self.v = json.loads((ROOT / "examples/vocabulary.json").read_text())

    def test_example(self):
        self.assertAlmostEqual(score_record(self.r, self.v)["radref"], math.sqrt(0.4))

    def test_empty_report(self):
        self.r["claims"] = {}
        self.assertEqual(score_record(self.r, self.v)["radref"], 0)

    def test_false_finding(self):
        self.r["claims"] = {"pneumothorax": "asserted"}
        out = score_record(self.r, self.v)
        self.assertEqual(out["radref_ff"], -1)
        self.assertLess(out["radref"], 0)

    def test_undefined(self):
        for e in self.r["probes"].values():
            e.update(p=0.5, a=0.5)
        self.r["description_counts"] = {}
        self.assertEqual(
            score_record(self.r, self.v)["status"], "undefined_zero_denominator"
        )

    def test_bad_inputs(self):
        for x in (float("nan"), 1.1, -0.1, True):
            r = copy.deepcopy(self.r)
            r["probes"]["consolidation"]["p"] = x
            with self.assertRaises(ValueError):
                score_record(r, self.v)
        r = copy.deepcopy(self.r)
        r["description_counts"]["pleural effusion"] = 6
        with self.assertRaises(ValueError):
            score_record(r, self.v)

    def test_hierarchy(self):
        v = {
            "findings": ["parent", "child", "sibling"],
            "parents": {"child": "parent", "sibling": "parent"},
        }
        r = {
            "probes": {n: {"p": 1, "a": 0} for n in v["findings"]},
            "claims": {},
            "description_counts": {},
            "relevance_tiers": dict.fromkeys(v["findings"], 1),
        }
        out = score_record(r, v)
        self.assertEqual(out["removed_findings"], ["parent"])
        self.assertEqual(out["retained_findings"], 2)

    def test_bundled_vocabulary(self):
        v = json.loads((ROOT / "configs/chest_imagenome.json").read_text())
        r = {
            "probes": {n: {"p": 0.1, "a": 0.9} for n in v["findings"]},
            "claims": {},
            "description_counts": {},
            "relevance_tiers": dict.fromkeys(v["findings"], 1),
        }
        self.assertEqual(score_record(r, v)["radref"], 0)

    def test_independent_formula(self):
        rng = random.Random(7)
        for _ in range(100):
            r = copy.deepcopy(self.r)
            for n in self.v["findings"]:
                r["probes"][n] = {"p": rng.random(), "a": rng.random()}
                r["description_counts"][n] = rng.randrange(6)
                r["claims"][n] = rng.choice(["asserted", "denied", "unmentioned"])
            numerator = denominator = 0
            for n, e in r["probes"].items():
                c = r["description_counts"][n] / 5
                i = max((e["p"] + 1 - e["a"]) / 2, c)
                R = {"asserted": 1, "denied": 0, "unmentioned": 0.5}[r["claims"][n]]
                s = i - 0.75 if R == 1 else 0.25 - i if R == 0 else 0
                w = r["relevance_tiers"][n] ** 2 * max(c, abs(2 * i - 1))
                numerator += w * math.sqrt(abs(i - 0.5)) * s
                denominator += w * max(abs(i - 0.5) - 0.25, 0)
            out = score_record(r, self.v)
            if denominator:
                self.assertAlmostEqual(
                    out["radref"], numerator / denominator, places=12
                )
            else:
                self.assertIsNone(out["radref"])

    def test_brier(self):
        self.assertAlmostEqual(brier(1, 0.9) - brier(0.5, 0.9), 0.15)


if __name__ == "__main__":
    unittest.main()
