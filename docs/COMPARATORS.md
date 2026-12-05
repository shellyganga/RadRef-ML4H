# Compute fresh comparator scores

The runners call the original metric implementations. They do not substitute cached scores or ask RadRef to imitate another metric. Install each metric in a separate environment to avoid incompatible Torch, Transformers, OpenAI, and Pydantic requirements. Run commands from this repository's root.

Input is a JSON list of unique report IDs and two strings:

```json
[{"id":"report-1","reference":"No pleural effusion.","prediction":"Small pleural effusion."}]
```

`examples/report_pairs.json` is synthetic. Each runner writes a JSON object with `rows`, `coverage`, and `total`. Failed/nonfinite metric values are `null`, never replaced with zero. Exceptions stop the run. Output paths must be new. Empty reports are passed as `.` for model metrics; BLEU returns zero if either report is empty.

## GREEN

```bash
python -m pip install -e . -r requirements/green.txt
python -m radref.comparators --metric green --input examples/report_pairs.json --output outputs/green.json
```

Uses [Stanford-AIMI/GREEN](https://github.com/Stanford-AIMI/GREEN), pinned to `29567040fba813e1d62503954ec234e056807d05`, with `StanfordAIMI/GREEN-radllama2-7b`. Requires model access and suitable GPU memory. Override the checkpoint with `--model`.

## CRIMSON

```bash
python -m pip install -e . -r requirements/crimson.txt
git clone https://github.com/rajpurkarlab/CRIMSON.git /path/to/CRIMSON
git -C /path/to/CRIMSON checkout 07e333152f2cb9c3429ec4d4eba12a1a7fce979e
PYTHONPATH=/path/to/CRIMSON python -m radref.comparators --metric crimson --input examples/report_pairs.json --output outputs/crimson.json --model gpt-5.2
```

Uses the upstream API implementation with `OPENAI_API_KEY`. The source checkout is required in addition to the minimal API dependencies. The runner supplies reference text before candidate text. Calls incur API charges. Current upstream prompts may differ from the version that produced archived paper scores.

## RadFact

Use a separate Python 3.10/3.11 environment:

```bash
python -m pip install -e . -r requirements/radfact.txt
python -m radref.comparators --metric radfact --input examples/report_pairs.json --output outputs/radfact.json --radfact-config-dir configs/radfact
```

Uses [microsoft/RadFact](https://github.com/microsoft/RadFact), pinned to `887724f460522a4d47b68f58e73458a237425e23`. The bundled Hydra configuration uses an OpenAI-compatible endpoint: `OPENAI_API_KEY`, optional `OPENAI_BASE_URL`, and `RADFACT_MODEL` (default `gpt-4o-mini`). Set the model through this environment variable, not `--model`. It parses narrative CXR reports and computes logical F1 from logical precision and recall, with negative filtering disabled. It returns results by report ID, including missing results. API calls incur charges. Upstream installs substantial Azure and LangChain dependencies even for an OpenAI endpoint.

## RadGraph-F1, BERTScore, BLEU

```bash
python -m pip install -e . -r requirements/text-metrics.txt
python -m radref.comparators --metric radgraph --input examples/report_pairs.json --output outputs/radgraph.json
python -m radref.comparators --metric bertscore --input examples/report_pairs.json --output outputs/bertscore.json
python -m radref.comparators --metric bleu --input examples/report_pairs.json --output outputs/bleu.json
```

RadGraph uses its partial reward (entity match with relation-presence agreement). BERTScore reports F1 with `roberta-large`, no IDF weighting or baseline rescaling. BLEU uses lowercased whitespace tokenization, default BLEU-4 weights, and NLTK method-1 smoothing. RadGraph and BERTScore download model weights. These package requirements are not a historical lockfile; retain `pip freeze` and model revisions with your results.

## Validation boundary

Adapters are checked with CPU test doubles and upstream source inspection. Live GPU inference and paid API scoring have not been validated in this release environment. New versions, checkpoint revisions, API models, and parser responses can change results. To check the published numbers from their original saved inputs, use the separate table checker described in [Reproduction](REPRODUCING.md).
