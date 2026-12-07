# Unmeasured-confounding sensitivity

The revised midpoint contrast is **+0.492 percentage points** among 600,633 prescribers retained after overlap trimming (95% confidence interval +0.434 to +0.550 points).
The estimated range first reaches zero at an equal strength of **1.65%** on the outcome and payment-weight scales, assuming the most adverse alignment of the two.

Outcome strength is the share of residual outcome variation a hidden factor could explain. Payment-weight strength is the share of the richer model's inverse-weight second moment attributable to adding that factor, measured separately for unpaid and paid prescribers.

![Estimated midpoint sensitivity range](figures/model/baseline/c05_unmeasured_confounding.png)

| Equal strength on both scales | Estimated contrast range (points) |
|---:|---:|
| 0.00% | +0.492 to +0.492 |
| 0.50% | +0.344 to +0.640 |
| 1.00% | +0.195 to +0.790 |
| 1.65% | +0.000 to +0.984 |
| 2.00% | -0.106 to +1.090 |
| 5.00% | -1.026 to +2.012 |

## Observed benchmarks

Each benchmark refits the outcome and payment models after omitting the named feature. The outcome benchmark uses reported brand share multiplied by follow-up presence, centered at a candidate share of 10.44%.

| Benchmark | Outcome strength | Unpaid weight strength | Paid weight strength | Estimated contrast range (points) |
|---|---:|---:|---:|---:|
| 2022 specialty | 3.09% | 0.72% | 7.36% | -0.607 to +1.593 |
| 2022 brand share | 14.33% | 0.02% | 0.26% | +0.074 to +0.911 |

The ranges are estimated worst-case bias bounds for the midpoint. They allow the two payment scenarios to move in opposite directions and exclude sampling uncertainty. The separate claim-suppression range is -1.912 to +2.892 points. These analyses assess distinct sources of uncertainty.

The method uses the omitted-variable bias bounds of [Chernozhukov et al.](https://arxiv.org/abs/2112.13398).
