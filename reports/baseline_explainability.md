# Layer B explainability

This analysis describes how the estimated brand-share contrast varies with 2022 characteristics. The outcome is the midpoint brand-name share among prescribers who would appear in the 2024 Part D file under each payment scenario.

The adjustment models used 336,447 prescribers. The effect model and tree used 176,138 different prescribers, and the held-out evaluation used 117,573. Learning and evaluation used prescribers with estimated payment probabilities between 10% and 90%.

## Which features drive the model's predictions?

The chart summarizes mean absolute SHAP contributions for 3,000 held-out prescribers. These contributions explain the model's predictions.

![SHAP contributions to the modeled brand-share contrast](figures/model/baseline/c06_effect_shap.png)

## Short policy tree

The tree summarizes the fitted predictions in groups defined by baseline characteristics. The estimates below use adjusted outcome scores in the held-out sample.

![Two-level tree of predicted responses](figures/model/baseline/c07_policy_tree.png)

| Group | Held-out prescribers | Tree prediction (points) | Held-out estimate (95% CI) |
|---|---:|---:|---:|
| 2022 female patient share unavailable = yes and 2022 brand share imputed = yes | 21,757 | +1.000 | +0.155 (-0.300 to +0.611) |
| 2022 female patient share unavailable = no and specialty is Nurse Practitioner | 14,885 | +0.544 | +0.731 (+0.448 to +1.014) |
| 2022 female patient share unavailable = yes and 2022 brand share imputed = no | 14,840 | +0.389 | +0.391 (-0.200 to +0.981) |
| 2022 female patient share unavailable = no and specialty outside Nurse Practitioner | 66,091 | +0.231 | +0.338 (+0.212 to +0.463) |

The highest-predicted tree group has a held-out interval that includes zero.

## Held-out check of the model ranking

| Predicted effect band | Held-out prescribers | Mean prediction (points) | Held-out estimate (95% CI) |
|---|---:|---:|---:|
| 1 | 23,300 | -1.226 | +0.066 (-0.327 to +0.459) |
| 2 | 23,656 | +0.119 | +0.106 (-0.062 to +0.274) |
| 3 | 23,393 | +0.307 | +0.314 (+0.114 to +0.514) |
| 4 | 23,688 | +0.561 | +0.617 (+0.358 to +0.876) |
| 5 | 23,536 | +2.399 | +0.695 (+0.265 to +1.126) |

**Highest minus lowest band (points):** +0.630 (+0.047 to +1.212).

The ranking check uses a held-out split of the same observational cohort. These exploratory results use the midpoint outcome and share its uncertainty from claim suppression and unmeasured confounding.

The separation of adjustment and effect fitting follows the sample-splitting approach in [Kennedy's work on heterogeneous effects](https://arxiv.org/abs/2004.14497).
