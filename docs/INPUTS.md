# Input format

The command accepts a JSON object or list of objects. See `examples/prepared_report.json` for a complete example.

| Field | Meaning |
|---|---|
| `id` | Optional caller-supplied identifier |
| `probes` | Every vocabulary finding maps to `p` and `a` probabilities in [0,1] |
| `claims` | Finding names mapped to `asserted`, `denied`, or `unmentioned`; missing names mean unmentioned |
| `description_counts` | Number of the five descriptions mentioning each finding, integer 0–5; missing names mean zero |
| `relevance_tiers` | Every finding has tier 1, 0.7, 0.5, 0.3, or 0.1; the adapter squares the tier |

`p` is P(Yes) for the presence question. `a` is P(Yes) for the absence question. Both are probabilities, not raw logits. In the original model runner, Yes/No logits are normalized with a two-way softmax. Do not invert `a` before providing it.

The five descriptions are generated independently of the candidate report. Count each finding at most once per description. Do not send a mention fraction where an integer count is required. This interface fixes the primary setting at five descriptions.

The vocabulary file contains a nonempty unique list `findings` and a `parents` object mapping child names to parent names. Parent relationships may include broader concepts outside the scored finding list. Use `{}` for a flat vocabulary. The bundled vocabulary matches the archive's 69 labels; the synthetic example deliberately uses only three.

## Outputs

- `radref`: signed normalized score, or `null` when no positive denominator exists.
- `radref_ff`: negative count of retained assertions with final image belief below 0.25.
- `status`: `ok` or `undefined_zero_denominator`. Undefined scores must not be silently converted to zero.
- `retained_findings` and `removed_findings`: scope after hierarchy filtering.
- `trace`: one row per retained finding. `I_probe`, `c`, `I_hat`, `R`, `w`, `g`, `in_num`, and `in_den` expose the calculation.

`trace.s` is the paper's ungated finding score. `g` is applied separately in `in_num`.

Scores are not probabilities or percentages. An empty report scores zero when the denominator is positive. All-uncertain evidence can produce an undefined score even for an empty report.

## Calibration input

`fit_calibration.py` accepts a JSON list of probe dictionaries, one per distinct image. Each dictionary has the same shape as the `probes` field in a scoring record. Its output is an offset file passed to `--calibration`. Use the same finding vocabulary and image model for fitting and scoring.
