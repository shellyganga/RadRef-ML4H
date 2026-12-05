import unittest
from radref.evaluate import evaluate


class EvaluationTests(unittest.TestCase):
    def test_pair_exclusions_and_direction(self):
        scores = [
            {"id": i, "score": s}
            for i, s in [("a", 0.8), ("b", 0.4), ("c", 0.4), ("d", 1.0)]
        ]
        annotations = [
            {
                "id": i,
                "image_id": image,
                "errors": {"false_findings": e, "omissions": e},
            }
            for i, image, e in [
                ("a", "one", 0),
                ("b", "one", 1),
                ("c", "one", 2),
                ("d", "two", 99),
                ("e", "one", 3),
            ]
        ]
        out = evaluate(scores, annotations)
        self.assertEqual(out["scored_reports"], 4)
        target = out["targets"]["combined"]
        self.assertEqual(target["agreement_percent"], 100)
        self.assertEqual(target["eligible_pairs"], 2)
        self.assertEqual(target["excluded_tied_pairs"], 1)
        self.assertEqual(target["missing_score_pairs"], 3)
        self.assertEqual(target["total_same_image_pairs"], 6)

    def test_unknown_ids_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([{"id": "unknown", "score": 0.5}], [])
