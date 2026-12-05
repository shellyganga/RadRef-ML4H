# Code map

| Component | File | Responsibility |
|---|---|---|
| Image models | [models.py](../radref/models.py) | MedGemma Yes/No probabilities and RadVLM generation |
| Prompts | [prompts.py](../radref/prompts.py) | Description prompts, v12 extraction, relevance rubric |
| Text parsing | [parsing.py](../radref/parsing.py) | Extract claims, map finding names, assign relevance tiers |
| Pipeline | [pipeline.py](../radref/pipeline.py) | Read manifests, reuse image evidence, save prepared inputs |
| Scoring | [core.py](../radref/core.py) | RadRef, RadRef-FF, and per-finding contributions |
| Input validation | [api.py](../radref/api.py) | Validate prepared records and apply optional calibration |
| Calibration | [calibration.py](../radref/calibration.py) | Fit and apply cohort offsets |
| Comparators | [comparators.py](../radref/comparators.py) | Call upstream metric implementations |
| Reader evaluation | [evaluate.py](../radref/evaluate.py) | Compare same-image report rankings with reader annotations |

## Run individual components

- [Pipeline commands](PIPELINE.md)
- [Comparator commands](COMPARATORS.md)
- [Evaluation commands](REPRODUCING.md)
- [Input and output schemas](INPUTS.md)

The finding vocabulary is in [configs/chest_imagenome.json](../configs/chest_imagenome.json). To use another vocabulary, supply the same replacement file to every pipeline stage.
