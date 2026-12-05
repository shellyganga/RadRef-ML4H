# Reproducing results

## Tested locally

| Check | Result |
|---|---|
| Synthetic scoring example | RadRef 0.6324555320; RadRef-FF 0 |
| Simplified primary scorer vs canonical archive scorer | 1,000 random cases match within 1e-12, including hierarchy and omissions |
| Half-offset calibration vs original transform | 30 synthetic images match within 1e-12 |
| Main Table 1 comparison from private exports | All six selected rows match the paper within 0.06 percentage points |

Run the standalone checks with:

```bash
python3 -m unittest discover -s tests -v
python3 -m radref --input examples/prepared_report.json --vocabulary examples/vocabulary.json
```

CPU validation also includes a successful editable package install, the command-line scorer, a live NLTK BLEU run on synthetic text, and 23 unit tests. GPU/API adapters are tested with test doubles, not live services.

## Recompute the main comparison

Requires authorized copies of `cohort_rexval50.json` and `metrics_all.json`, located together. In the research archive they are under `rad_metric/export_v2`.

```bash
python3 scripts/reproduce_table1.py --export-dir /path/to/radref-remote/rad_metric/export_v2 --require-complete
```

Pairs must describe the same image. Agreement excludes pairs tied on metric score or radiologist error count. Higher metric scores should correspond to fewer errors.

| Metric | False findings | Omissions | Combined |
|---|---:|---:|---:|
| GREEN | 71.43 | 68.46 | 73.91 |
| CRIMSON | 77.65 | 68.67 | 76.92 |
| RadFact | 76.92 | 55.83 | 72.60 |
| RadGraph-F1 | 67.19 | 49.67 | 65.33 |
| RadRef | 69.77 | 70.18 | 73.13 |
| + calibration | 71.32 | 71.05 | 76.12 |

The checker fails on disagreement. `--require-complete` also fails if any selected metric lacks coverage. These are cached-score calculations, not regenerated model outputs. The saved export does not contain a RadRef-FF column, so this checker does not verify the paper's FF result.

## Fresh inference and evaluation

[Pipeline instructions](PIPELINE.md) generate new probes, descriptions, parsed claims, and scores. [Comparator instructions](COMPARATORS.md) generate new reference-based scores. The portable parser's vocabulary mapping and current upstream packages can differ from the historical pipeline. GPU/API execution has not been tested in this release environment; unit tests use test doubles for these integrations.

Evaluate fresh scores with a separate annotations JSON list:

```json
[{"id":"report-1","image_id":"image-1","errors":{"false_findings":1,"omissions":2}}]
```

Use unique report IDs matching the score output. Error counts should be aggregated consistently across readers before input; combined errors are their sum.

```bash
python -m radref.evaluate --scores outputs/green.json --annotations /path/to/annotations.json --output outputs/green_agreement.json
python -m radref.evaluate --scores outputs/scores.json --field radref --annotations /path/to/annotations.json --output outputs/radref_agreement.json
```

The evaluator compares only reports for the same image, excludes metric and reader ties, and reports eligible pairs and score coverage. It accepts the comparator output envelope or a list of RadRef results. Use `--field radref_ff` to evaluate RadRef-FF. It does not test a newly computed score against a hardcoded published target.

## Data

No patient reports, study-level outputs, or raw images are bundled. Obtain required data through its authorized access process. Keep private exports outside the repository. New model inference and stochastic description sampling need not exactly reproduce cached results even when the scoring code is identical.
