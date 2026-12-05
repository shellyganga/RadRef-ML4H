# Release scope

This repository contains the primary RadRef scorer, RadRef-FF, half-offset calibration, the 69-finding vocabulary, MedGemma probing, RadVLM descriptions, v12 report extraction, relevance assignment, and fresh-score comparator runners. Upstream comparator implementations are installed as dependencies rather than copied into this repository.

The existing MIT license is retained. Upstream dependencies and checkpoints retain their own terms. No patient inputs, private research outputs, credentials, or model weights are included.

## Important differences from the archive

- Vocabulary mapping uses a full-vocabulary language-model request instead of the archive's cached canonicalization pipeline.
- RadVLM decodes only newly generated tokens, excluding the prompt explicitly.
- Description seeds are stable per image and draw; they do not reconstruct historical random streams.
- Requirements define portable environments, not an exact recovered paper lockfile. Some comparator sources are pinned to current upstream commits.
- Additional reader-study and exploratory ablation scripts remain outside this focused release.

Scoring and calibration have numerical parity checks. Model/API stages require live validation on the target hardware before claiming exact paper reproduction. Record checkpoint revisions, package versions, cohort selection, and generated artifacts for each experiment. A final public paper URL and verified citation can be added when available.

## Source provenance

[Source hashes](source_manifest.json) identify the original research files used for the numerical scorer, prompts, and adapters. [Pipeline](PIPELINE.md) and [Comparators](COMPARATORS.md) document installation and execution.
