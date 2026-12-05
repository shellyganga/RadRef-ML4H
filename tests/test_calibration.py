import math, unittest
from radref.calibration import fit_offsets, apply_offsets


class CalibrationTests(unittest.TestCase):
    def test_balanced_offsets(self):
        cohort = [
            {"a": {"p": 0.8, "a": 0.2}, "b": {"p": 0.2, "a": 0.8}} for _ in range(6)
        ]
        fit = fit_offsets(cohort)
        self.assertAlmostEqual(fit["offsets"]["a"], math.log(4) / 2)
        self.assertAlmostEqual(fit["offsets"]["b"], -math.log(4) / 2)
        got = apply_offsets(cohort[0], fit)
        self.assertAlmostEqual(got["a"]["p"], 2 / 3)
        self.assertAlmostEqual(got["b"]["p"], 1 / 3)

    def test_insufficient_data(self):
        with self.assertRaises(ValueError):
            fit_offsets([{"a": {"p": 0.8, "a": 0.2}}])

    def test_no_offset_is_identity(self):
        scope = {"a": {"p": 1, "a": 0}}
        self.assertEqual(apply_offsets(scope, {"strength": 0.5, "offsets": {}}), scope)

    def test_invalid_offset(self):
        with self.assertRaises(ValueError):
            apply_offsets(
                {"a": {"p": 0.8, "a": 0.2}},
                {"strength": 0.5, "offsets": {"a": float("nan")}},
            )


if __name__ == "__main__":
    unittest.main()
