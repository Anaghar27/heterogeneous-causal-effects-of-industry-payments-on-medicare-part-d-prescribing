# Practice-size check

The comparison uses 2022 claim volumes and the same propensity overlap rule and outcome models as Step 15. The reported gap subtracts the larger-practice payment contrast from the smaller-practice payment contrast.
For the lower suppression endpoint, the larger-practice upper contrast is subtracted from the smaller-practice lower contrast. The opposite endpoints give the upper bound. Confidence intervals use prescriber-level influence scores.

The midpoint gap is **+0.56 (+0.38 to +0.74) percentage points** (95% CI in parentheses). The estimated suppression range is **-4.75 to +5.87 points**. The suppression range includes zero, so the practice-size difference remains suggestive.

![Midpoint estimates and suppression bounds for both practice-size groups and their gap](figures/model/baseline/c08_practice_size.png)

| 2022 claims | Midpoint (95% CI) | Suppression range | 95% interval around suppression bounds |
|---|---:|---:|---:|
| Fewer than 50 | +0.82 (+0.65 to +0.99) | -3.83 to +5.47 | -4.01 to +5.68 |
| 500 or more | +0.26 (+0.19 to +0.33) | -0.39 to +0.92 | -0.46 to +0.98 |
| Smaller minus larger | +0.56 (+0.38 to +0.74) | -4.75 to +5.87 | -4.94 to +6.08 |

## 2024 follow-up, suppression, and balance

A wide interval spans more than 10 percentage points of brand share.

| 2022 claims | Payment status | Before trimming | Retained | In 2024 file | Wide bounds among observed | Weighted effective sample size |
|---|---|---:|---:|---:|---:|---:|
| Fewer than 50 | unpaid | 165,076 | 120,280 | 66.9% | 14.7% | 118,302 |
| Fewer than 50 | paid | 37,065 | 35,320 | 79.1% | 12.4% | 29,462 |
| 500 or more | unpaid | 118,648 | 113,921 | 94.9% | 1.4% | 111,815 |
| 500 or more | paid | 41,020 | 40,763 | 98.4% | 0.7% | 35,651 |

| 2022 claims | Adjusted difference in 2024 presence (95% CI, points) | Largest weighted covariate imbalance (absolute SMD) |
|---|---:|---:|
| Fewer than 50 | +10.43 (+9.90 to +10.96) | 0.013 |
| 500 or more | +3.36 (+3.17 to +3.54) | 0.016 |

Brand share is averaged among prescribers who would appear under each payment scenario. Differences in 2024 presence can therefore contribute to the practice-size contrast. The crossed suppression endpoints account for hidden claims among observed prescribers. The practice-size analysis uses the same cohort as Step 15 and remains exploratory.
