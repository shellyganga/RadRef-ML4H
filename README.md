# RadRef

**Evaluate AI-generated radiology reports against the image, without a reference report.**

RadRef estimates image support for individual findings and scores the report's claims with a Brier-based rule. This repository includes image probing, description generation, report parsing, scoring, optional calibration, and comparator runners.

## Quick start

The numerical scorer uses Python 3.10+ and has no third-party runtime dependencies:

```bash
python -m radref --input examples/prepared_report.json --vocabulary examples/vocabulary.json
```

The synthetic example returns `radref ≈ 0.6324555320` and `radref_ff = 0`. To install the command:

```bash
python -m pip install -e .
radref --input examples/prepared_report.json --vocabulary examples/vocabulary.json
```

## Run from images and report text

| Stage | Implementation | Command |
|---|---|---|
| Opposed Yes/No probes | MedGemma-27B token logits | `python -m radref.pipeline probe` |
| Five image descriptions | RadVLM with diversified prompts | `python -m radref.pipeline describe` |
| Claims and clinical relevance | GPT-4o-mini with v12 extraction prompts | `python -m radref.pipeline parse` |
| RadRef and RadRef-FF | Explicit numerical scoring | `python -m radref` |
| Reference-based comparators | GREEN, CRIMSON, RadFact, RadGraph-F1, BERTScore, BLEU | `python -m radref.comparators` |

**[End-to-end instructions](docs/PIPELINE.md)** explain inputs, model access, dependencies, and all four stages. **[Comparator instructions](docs/COMPARATORS.md)** compute fresh scores through the upstream implementations. The model stages require suitable hardware or API access; they are separate from the lightweight scorer.

## Calibration and evaluation

```bash
python scripts/fit_calibration.py --input /path/to/cohort_probes.json --output /path/to/calibration.json
python -m radref --input /path/to/prepared.json --vocabulary configs/chest_imagenome.json --calibration /path/to/calibration.json --output /path/to/scores.json
```

For evaluation of newly computed scores, use `python -m radref.evaluate`; see [Reproduction](docs/REPRODUCING.md). The separate `scripts/reproduce_table1.py` checks the published table against authorized cached research exports.

## Method and reproducibility

- [Method and equations](docs/METHOD.md)
- [Prepared input schema](docs/INPUTS.md)
- [Reproduction, validation, and limitations](docs/REPRODUCING.md)
- [Release scope and source provenance](docs/RELEASE.md)

The primary scorer was checked against the original code on 1,000 synthetic cases, and calibration on 30 synthetic images. CPU tests cover scoring, pipeline wiring, and comparator adapters. **GPU inference and paid API paths have not been executed in this release environment.** The portable vocabulary mapping differs from the archive's mapping pipeline; fresh runs are not claimed to exactly regenerate the paper's cached outputs.

```bash
python -m unittest discover -s tests -v
```

## Layout

| Directory | Contents |
|---|---|
| `radref/` | Models, prompts, parsing, scoring, calibration, comparators, evaluation |
| `configs/` | 69 Chest ImaGenome findings and RadFact configuration |
| `requirements/` | Separate optional dependency sets |
| `examples/` | Synthetic examples |
| `scripts/` | Calibration fitting and published-table verification |
| `tests/` | CPU tests; model/API integrations use test doubles |
| `docs/` | Usage, method, and reproduction details |

A replacement vocabulary supplies `findings` and `parents`; all stages must use matching names. The same scoring rule applies. Performance should be evaluated again when changing vocabulary or image model.

## Paper

**RadRef: A Reference-Free Metric for Radiology Report Generation**

Shelly Schwartz, Alan Ropp, Michael B. Sneider, Nur Yildirim, Cree M. Gaskin, Chirag Agarwal.

Code is available under the [MIT license](LICENSE). Upstream metrics and model weights retain their respective licenses. No patient data, model weights, credentials, or private research outputs are included.
