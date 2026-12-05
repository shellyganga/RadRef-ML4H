import json, tempfile, unittest
from pathlib import Path
from radref.pipeline import image_stage, prepare, load_manifest
from radref.parsing import parse_claims
from radref import score_record


class PipelineTests(unittest.TestCase):
    def test_fresh_evidence_to_score(self):
        class Backend:
            def p_yes(self, path, question):
                return 0.9 if "present" in question else 0.1

            def describe(self, path, prompt, seed):
                return "Effusion present."

        vocab = {"findings": ["pleural effusion"], "parents": {}}
        images = {"image-1": "unused-with-fake-backend"}
        probes = dict(image_stage(images, vocab, Backend(), "probe"))
        desc = dict(image_stage(images, vocab, Backend(), "describe"))
        self.assertEqual(len(desc["image-1"]), 5)

        def ask(system, user):
            return {"findings": [{"name": "pleural effusion", "present": True}]}

        rows = [
            {
                "id": "report-1",
                "image_id": "image-1",
                "report": "Effusion present.",
                "indication": "",
            }
        ]
        prepared = prepare(rows, vocab, probes, desc, ask)
        self.assertEqual(prepared[0]["description_counts"], {"pleural effusion": 5})
        self.assertAlmostEqual(score_record(prepared[0], vocab)["radref"], 2**-0.5)
        with self.assertRaises(ValueError):
            prepare(rows, vocab, probes, {"image-1": desc["image-1"][:4]}, ask)

    def test_mapping_and_invalid_response(self):
        def ask(system, user):
            if system.startswith("Map"):
                return {"mapping": [{"source": "fluid", "target": "pleural effusion"}]}
            return {"findings": [{"name": "fluid", "present": True}]}

        self.assertEqual(
            parse_claims("fluid", ["pleural effusion"], ask),
            {"pleural effusion": "asserted"},
        )
        with self.assertRaises(ValueError):
            parse_claims(
                "fluid",
                ["pleural effusion"],
                lambda s, u: {"findings": [{"name": "fluid", "present": "yes"}]},
            )

    def test_shared_image_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "image.png").write_bytes(b"fake image; manifest validation only")
            row = {
                "id": "r1",
                "image_id": "i1",
                "image": "image.png",
                "report": "",
                "indication": "",
            }
            (p / "manifest.json").write_text(json.dumps([row, dict(row, id="r2")]))
            rows, images = load_manifest(p / "manifest.json")
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(images), 1)
            (p / "manifest.json").write_text(json.dumps([row, row]))
            with self.assertRaises(ValueError):
                load_manifest(p / "manifest.json")
