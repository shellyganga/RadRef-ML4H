# Evaluation and reproducibility

## Evaluate newly computed scores

Create an annotations JSON list with report IDs matching your score output:

```json
[
  {"id":"report-1","image_id":"image-1","errors":{"false_findings":1,"omissions":2}},
  {"id":"report-2","image_id":"image-1","errors":{"false_findings":0,"omissions":1}}
]
```

Each image needs at least two reports for a pairwise comparison. Aggregate error counts consistently across readers before input. Combined errors are the sum of false findings and omissions.

```bash
python -m radref.evaluate --scores outputs/scores.json --field radref --annotations /path/to/annotations.json --output outputs/radref_agreement.json
python -m radref.evaluate --scores outputs/green.json --annotations /path/to/annotations.json --output outputs/green_agreement.json
```

Use `--field radref_ff` for RadRef-FF. The evaluator accepts RadRef result lists or comparator output files. It compares reports for the same image and excludes pairs tied on either score or reader error count. Output includes agreement, eligible pairs, excluded pairs, and score coverage. Choose a new output path for each run.

## Check the published table

With authorized copies of `cohort_rexval50.json` and `metrics_all.json` in one directory:

```bash
python scripts/reproduce_table1.py --export-dir /path/to/export_v2 --require-complete
```

This recomputes agreement from saved scores; it does not run inference. It checks six metric rows and exits with an error for mismatches or missing coverage. The export does not contain RadRef-FF scores.

## Validation

```bash
python -m unittest discover -s tests -v
```

| Check | Coverage |
|---|---|
| CPU tests | Scoring, calibration, input validation, pipeline wiring, comparator adapters, evaluation |
| Numerical comparison with research code | 1,000 scoring cases and 30 calibration images match within 1e-12 |
| Published-table check | Six rows match within rounding tolerance |
| Installation and CLI | Editable install, synthetic scoring example, and NLTK BLEU run |
| GPU models and paid APIs | Not run here; adapter tests use simulated responses |

## Reproducibility notes

- **Finding-name mapping changed.** This release maps unmatched names with a full-vocabulary API request. The research pipeline used cached canonicalization decisions.
- **Description generation changed.** The adapter decodes only new tokens and uses seeds derived from image ID and draw number. It does not recreate historical random streams.
- **Dependencies are not the paper's environment lockfile.** Some comparator sources are pinned; other packages use version ranges. Save `pip freeze`, model revisions, manifests, and generated outputs with each run.
- **Calibration depends on the cohort.** Fit once per distinct image, using the same finding vocabulary and model as scoring.

[Source hashes](source_manifest.json) record the research files used for this release. Additional reader-study and exploratory ablation scripts are not included. Obtain datasets through their authorized access processes; keep private data and outputs outside Git.
