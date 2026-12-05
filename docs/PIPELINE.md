# From images to RadRef

Run commands from the repository root. Use Python 3.10 or 3.11 in a dedicated environment for model inference:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements/inference.txt
```

Requirements:

- A CUDA GPU with enough memory to load the full model on one device.
- Access to MedGemma and a RadVLM-7B checkpoint compatible with `LlavaOnevisionForConditionalGeneration`.
- Hugging Face authentication for restricted checkpoints.
- `OPENAI_API_KEY` in the environment for parsing.

Dependencies are listed in `requirements/inference.txt`; reproducibility limits are documented [here](REPRODUCING.md#reproducibility-notes).

## 1. Create a manifest

Use a JSON list, one record per candidate report:

```json
[
  {
    "id": "report-1",
    "image_id": "image-1",
    "image": "images/image-1.png",
    "report": "Small left pleural effusion. No pneumothorax.",
    "indication": "Dyspnea"
  }
]
```

Image paths are relative to the manifest. Give each report a unique `id`; reports for the same radiograph share `image_id`, image path, and indication. Parsing sends report text, descriptions, and indications to the API.

## 2. Probe each image

```bash
python -m radref.pipeline probe --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --output outputs/probes.json --model google/medgemma-27b-it --revision MODEL_COMMIT
```

Replace `MODEL_COMMIT` with the checkpoint revision used for your experiment. For each finding, the adapter asks whether it is present and whether the image is free of it. It takes the largest logit among supported single-token Yes variants and No variants, then normalizes the two logits with softmax.

## 3. Generate five descriptions

```bash
python -m radref.pipeline describe --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --output outputs/descriptions.json --model /path/to/RadVLM-7B --seed 0
```

The generator uses one general prompt and four prompts focused on terms from the vocabulary. If fewer focus terms are available, it repeats the general prompt. Sampling uses temperature 1.0, top-p 1.0, top-k 50, and a 220-token limit. Each image is generated once even if several candidate reports share it. Seeds are derived from image ID, draw index, and `--seed`.

Both image stages save after each image and resume when input hashes and settings match. Pin remote checkpoint revisions. If local weights change, use a new output path; the resume check does not hash model weights.

## 4. Parse text and score

```bash
python -m radref.pipeline parse --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --probes outputs/probes.json --descriptions outputs/descriptions.json --output outputs/prepared.json --model gpt-4o-mini
python -m radref --input outputs/prepared.json --vocabulary configs/chest_imagenome.json --output outputs/scores.json
```

Parsing extracts asserted and denied findings from the report and each description. A finding's description count is the number of descriptions that assert it, from zero to five. Clinical indication determines relevance tiers; an empty indication assigns 0.7 to every finding. Inputs are validated before scoring.

Unmatched finding names are mapped to the vocabulary through an additional API call. If conflicting claims map to the same finding, the assertion takes precedence. See [reproducibility notes](REPRODUCING.md#reproducibility-notes) for differences from the research pipeline.

The parse stage writes prepared records and a metadata file. Interrupted parsing restarts from the beginning.

## Optional calibration

`scripts/fit_calibration.py` accepts a JSON list of probe dictionaries, one per distinct calibration image. Convert the probe artifact with:

```bash
python -c 'import json; p=json.load(open("outputs/probes.json")); json.dump(list(p["images"].values()),open("outputs/cohort_probes.json","w"))'
python scripts/fit_calibration.py --input outputs/cohort_probes.json --output outputs/calibration.json
python -m radref --input outputs/prepared.json --vocabulary configs/chest_imagenome.json --calibration outputs/calibration.json --output outputs/calibrated_scores.json
```

Use one record per distinct calibration image. By default, a finding needs at least six observations; otherwise it receives no correction. Fitting fails if no finding qualifies. The calibration and scoring stages must use the same model and vocabulary.
