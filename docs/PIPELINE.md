# From images to RadRef

Run commands from the repository root. Use Python 3.10 or 3.11 in a dedicated environment for model inference:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -r requirements/inference.txt
```

These are compatibility ranges, not a recovered paper environment lockfile. Use a CUDA machine with enough GPU memory for the full model; the adapters load one model on one device and do not implement distributed inference. Obtain authorized access to MedGemma and a RadVLM-7B checkpoint compatible with `LlavaOnevisionForConditionalGeneration`. Set Hugging Face authentication using its supported credential mechanism. Set `OPENAI_API_KEY` in your environment for parsing. Never put credentials in a manifest.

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

This is a synthetic illustration. Image paths are relative to the manifest. Reports for one radiograph share `image_id` and the same image file. Report IDs must be unique. Use the same indication when comparing reports for one image. Run only on images and text you are authorized to process; parsing sends report/description text and indications to the configured API.

## 2. Probe each image

```bash
python -m radref.pipeline probe --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --output outputs/probes.json --model google/medgemma-27b-it --revision MODEL_COMMIT
```

Replace `MODEL_COMMIT` with the checkpoint revision used for your experiment. For each finding, the adapter asks whether it is present and whether the image is free of it. It takes the largest logit among supported single-token Yes variants and No variants, then normalizes the two logits with softmax. These probabilities are model evidence, not verified clinical probabilities.

## 3. Generate five descriptions

```bash
python -m radref.pipeline describe --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --output outputs/descriptions.json --model /path/to/RadVLM-7B --seed 0
```

The archive's prompt builder supplies one general prompt and four vocabulary-derived focus prompts, with general prompts filling any shortfall. Sampling uses temperature 1.0, top-p 1.0, top-k 50, and a 220-token limit. Each image is generated once even if several candidate reports share it. The seed is derived from image ID, draw index, and `--seed`. CUDA and library differences can still change outputs.

Probe and description stages checkpoint after each image and resume only when input hashes and requested settings match. Pin remote revisions; `main` can change without the requested revision string changing. For a local checkpoint, retain its file hashes yourself and choose a new output path if weights change.

## 4. Parse text and score

```bash
python -m radref.pipeline parse --manifest /path/to/manifest.json --vocabulary configs/chest_imagenome.json --probes outputs/probes.json --descriptions outputs/descriptions.json --output outputs/prepared.json --model gpt-4o-mini
python -m radref --input outputs/prepared.json --vocabulary configs/chest_imagenome.json --output outputs/scores.json
```

Parsing extracts asserted and denied findings from the report and each description. A finding's description count is the number of descriptions that assert it, from zero to five. Clinical indication determines relevance tiers; an empty indication uses the archive's same-system tier (0.7). Inputs are validated before scoring.

**Mapping difference:** extraction uses the original v12 prompts. Unmatched names are mapped by an explicit full-vocabulary API request, rather than the archive's cached canonicalization pipeline. This is a runnable portable implementation, not a claim of identical historical parser outputs. Assertions take precedence when extraction yields conflicting claims for the same finding.

The parse stage writes a metadata sidecar. It does not resume partial parsing after an interrupted run. API/model versions and sampling can alter generated evidence; retain outputs and an environment snapshot (`python -m pip freeze`) for each experiment.

## Optional calibration

`scripts/fit_calibration.py` accepts a JSON list of probe dictionaries, one per distinct calibration image. Convert the probe artifact with:

```bash
python -c 'import json; p=json.load(open("outputs/probes.json")); json.dump(list(p["images"].values()),open("outputs/cohort_probes.json","w"))'
python scripts/fit_calibration.py --input outputs/cohort_probes.json --output outputs/calibration.json
python -m radref --input outputs/prepared.json --vocabulary configs/chest_imagenome.json --calibration outputs/calibration.json --output outputs/calibrated_scores.json
```

Choose the calibration cohort before evaluating; the toy example or a single image cannot estimate useful cohort offsets. See [Method](METHOD.md) for minimum counts and the half-offset transform.
