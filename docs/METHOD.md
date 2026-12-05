# Method

## Image evidence

For finding n, combine the opposed presence/absence probabilities and description mention fraction:

```math
I_n=\tfrac12(p_n+1-a_n),\qquad \hat I_n=\max(I_n,c_n).
```

The report value R_n is 1 for asserted, 0 for denied, and 1/2 for unmentioned.

## Brier-based scoring

```math
B(R,I)=-[I(R-1)^2+(1-I)R^2],\qquad
s_n=B(R_n,\hat I_n)-B(\tfrac12,\hat I_n).
```

Unmentioned findings contribute zero. Assertions earn positive credit above image belief 3/4; denials earn positive credit below 1/4.

```math
w_n=t_n^2\max(c_n,|2\hat I_n-1|),\qquad
g_n=|\hat I_n-\tfrac12|^{1/2},\qquad
s_n^\star=\max(|\hat I_n-\tfrac12|-\tfrac14,0),
```

```math
\mathrm{RadRef}=\frac{\sum_n w_ng_ns_n}{\sum_n w_ns_n^\star}.
```

The denominator excludes the gate. The primary score is bounded above by sqrt(0.5), has no fixed lower bound, and is not a probability. A zero denominator produces `null`, not zero.

The scope retains the most-specific supported findings along each hierarchy chain. Support uses probe belief I_n >= 0.5 before description evidence is added. Separate branches remain distinct.

## RadRef-FF

```math
\mathrm{RadRef\text{-}FF}=-\sum_n\mathbf{1}[R_n=1\land\hat I_n<\tfrac14].
```

This is an unweighted negative count of unsupported assertions in the retained scope. Higher is better. It is distinct from the overall RadRef score.

## Calibration

Let L_n be the cohort mean of logit(I_n), and G the mean across finding-level means. Apply the half-offset d_n = (L_n-G)/2 to both complementary probe probabilities:

```math
p'_n=\sigma(\operatorname{logit}(p_n)-d_n),\qquad
1-a'_n=\sigma(\operatorname{logit}(1-a_n)-d_n).
```

Then recompute the image evidence and score. The implementation follows `exp_level_shrinkage.py`: probabilities are clipped to [0.0001, 0.9999] for the logit transform, with at least six observations per finding by default. Findings without enough observations receive no correction. The fit fails if no finding qualifies.

Use one observation per distinct image. Repeating an image for every candidate report changes the calibration cohort weights. For exact paper reproduction, use the original cohort and model outputs. A new cohort can produce different offsets and results.

## Source correspondence

The primary scorer corresponds to `radref_settings.CLAIM` with κ=0 in the archive. Calibration uses the same scoring rule with κ=0.5. Historical variants are deliberately excluded.

The archive's `lift_gate` is the uncertainty multiplier above. Its separately named `charge_gate` is a historical reference-fitted adjustment, disabled in the paper's primary configuration. This simplified implementation contains only the uncertainty multiplier.
