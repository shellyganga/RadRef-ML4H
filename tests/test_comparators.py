import unittest
from unittest.mock import patch, MagicMock
from types import SimpleNamespace as NS
from contextlib import nullcontext
from radref.comparators import compute, validate_pairs

ROWS = [
    {"id": "a", "reference": "reference", "prediction": "candidate"},
    {"id": "b", "reference": "other reference", "prediction": "other candidate"},
]


class ComparatorTests(unittest.TestCase):
    def test_green(self):
        module = MagicMock()
        module.GREEN.return_value.return_value = (0, 0, [0.2, 0.7])
        with patch.dict("sys.modules", {"green_score": module}):
            out = compute("green", ROWS)
        self.assertEqual([r["score"] for r in out], [0.2, 0.7])
        module.GREEN.return_value.assert_called_once_with(
            refs=["reference", "other reference"], hyps=["candidate", "other candidate"]
        )

    def test_crimson(self):
        module = MagicMock()
        module.CRIMSONScore.return_value.evaluate.side_effect = [
            {"crimson_score": 0.8},
            None,
        ]
        with patch.dict(
            "sys.modules", {"CRIMSON": MagicMock(), "CRIMSON.generate_score": module}
        ):
            out = compute("crimson", ROWS)
        self.assertEqual([r["score"] for r in out], [0.8, None])
        module.CRIMSONScore.return_value.evaluate.assert_any_call(
            "reference", "candidate"
        )

    def test_radfact_order_and_missing(self):
        module = MagicMock()
        module.RadFactMetric.return_value.compute_results_per_sample.return_value = [
            NS(study_id="b", scores=NS(logical_precision=0.5, logical_recall=1))
        ]
        hydra = MagicMock()
        hydra.initialize_config_dir.side_effect = lambda **kw: nullcontext()
        with patch.dict(
            "sys.modules",
            {
                "hydra": hydra,
                "radfact": MagicMock(),
                "radfact.metric": MagicMock(),
                "radfact.metric.radfact": module,
                "radfact.llm_utils": MagicMock(),
                "radfact.llm_utils.prompt_tasks": MagicMock(),
            },
        ):
            out = compute("radfact", ROWS, radfact_config="configs/radfact")
        self.assertIsNone(out[0]["score"])
        self.assertAlmostEqual(out[1]["score"], 2 / 3)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            validate_pairs([ROWS[0], ROWS[0]])

    def test_output_length_rejected(self):
        module = MagicMock()
        module.GREEN.return_value.return_value = (0, 0, [0.2])
        with patch.dict("sys.modules", {"green_score": module}):
            with self.assertRaises(ValueError):
                compute("green", ROWS)
