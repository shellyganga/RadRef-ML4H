# RadRef

**Evaluate generated radiology reports without a reference report.**

Code for *RadRef: A Reference-Free Metric for Radiology Report Generation*.

## Install and run

Requires Python 3.10+. From the repository root:

```bash
python -m pip install -e .
radref --input examples/prepared_report.json --vocabulary examples/vocabulary.json
```

The included example uses prepared synthetic inputs and requires no GPU or API key.

## Run the pipeline

| Step | Command | Output |
|---|---|---|
| Probe images with MedGemma | `python -m radref.pipeline probe` | Yes/No probabilities for each finding |
| Generate RadVLM descriptions | `python -m radref.pipeline describe` | Five descriptions per image |
| Parse reports and descriptions | `python -m radref.pipeline parse` | Claims, description counts, relevance tiers |
| Score reports | `python -m radref` | RadRef, RadRef-FF, and per-finding scores |

**[Pipeline setup and commands](docs/PIPELINE.md)** cover model dependencies, the image/report manifest, and optional calibration.

## Comparators and evaluation

- **[Run comparators](docs/COMPARATORS.md):** GREEN, CRIMSON, RadFact, RadGraph-F1, BERTScore, and BLEU.
- **[Evaluate scores](docs/REPRODUCING.md):** compare report rankings with reader annotations or verify the published table from saved research outputs.
- **[Input and output formats](docs/INPUTS.md):** prepare inputs or inspect scoring results.
- **[Code map](docs/METHOD.md):** locate model adapters, prompts, scoring, and evaluation code.

## Tests and validation

```bash
python -m unittest discover -s tests -v
```

CPU tests and numerical checks against the research code pass. GPU inference and paid API calls have not been run in this release environment. The parser's vocabulary mapping differs from the research pipeline; see [reproducibility notes](docs/REPRODUCING.md#reproducibility-notes).

## License

[MIT](LICENSE). Dependencies and model weights retain their own licenses. Patient data and model weights are not included.
