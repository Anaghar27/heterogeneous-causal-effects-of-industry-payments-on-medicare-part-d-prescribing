# For Whom Do Industry Payments Change Prescribing? Industry General Payments and Brand-Name Prescribing in Medicare Part D

Drug and device companies often give doctors money or gifts, such as sponsored meals, speaking fees and consulting fees. The government publishes every one of these payments through the CMS Open Payments program. Earlier studies found that doctors who receive payments prescribe more brand-name drugs, which usually cost more than generics [1, 2]. Those studies could not tell whether the payment *causes* the extra prescribing, or whether companies simply pay doctors who already prescribe many brand names.

This project asks two questions:

1. **Does a payment cause doctors to prescribe more brand-name drugs?**
2. **For which doctors is the effect largest?**

We link two public CMS datasets by each doctor's ID number (NPI): Open Payments [3] and Medicare Part D prescribing [4].

**DS5500 Data Science Capstone, Group 16:** Anagha Raveendra, Rohan Chandrashekhar, Sri Sai Charan Yarlagadda. Sponsor: Prof. Kylie Bemis.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [How the study works](#how-the-study-works)
3. [Project status](#project-status)
4. [Repository layout](#repository-layout)
5. [Data](#data)
6. [How to run](#how-to-run)
7. [What each script does](#what-each-script-does)
8. [Key data decisions](#key-data-decisions)
9. [Limitations](#limitations)
10. [Next steps](#next-steps)
11. [Data handling and privacy](#data-handling-and-privacy)
12. [References](#references)

## Results at a glance

The **[results/](results/)** folder walks through every result, one chart at a time, in plain language.

**Two terms used below:**
- **Brand-name share:** the percentage of a doctor's prescriptions that are brand-name drugs rather than generics.
- **"+0.5 points":** the share moved by half a percentage point, for example from 10.2% to 10.7%.

**Payments do cause a small rise in brand-name prescribing.** Out of every 100 prescriptions, a doctor who got a first payment in 2023 wrote about half of one extra brand-name prescription in 2024.

| What we compared | Change in 2024 brand-name share |
|---|---|
| Paid vs unpaid doctors, no adjustment | +0.75 points |
| **Paid vs similar unpaid doctors (main result)** | **+0.49 points** (very likely between +0.43 and +0.55) |
| A second method, as a check | +0.41 points |

- **About a third of the simple gap is due to *who* gets paid,** not to the payment. The rest is the payment's effect: about a 5% relative rise on a typical 10% brand-name share.
- **The effect is larger** for optometrists (+1.2), ophthalmologists (+1.0), internal medicine (+1.0) and nurse practitioners (+0.9). It is **about zero** for dentists and emergency doctors.
- **Doctors who write few prescriptions respond more.** The effect is +0.8 points for doctors with fewer than 50 prescriptions a year, compared with +0.3 for those with 500 or more.
- **Most payments are small.** The typical paid doctor received $210 in the year, and 3 in 4 received only food and drinks.
- **We tested the method on two datasets where the true answer is already known** (IHDP and Twins). It came about twice as close to the truth as a simple comparison.
- **The result holds up reasonably well against things we could not measure.** A hidden factor as strong as a doctor's past prescribing habits would not erase it. One as strong as specialty could.

![Main result](results/images/09_main_result.png)

**How good are the models?** All scores come from prescribers the model did not see during training.

| Check | Result | What it means |
|---|---|---|
| Payment model (gradient boosting): AUC | 0.68 (logistic regression 0.66) | Ranks a paid prescriber above an unpaid one 68% of the time |
| Payment model: Brier score / log loss | 0.159 / 0.487 (logistic regression 0.162 / 0.496) | Error of the predicted chance of payment; lower is better |
| Payment model: calibration error | 0.0024 | Predicted chances are off by about 0.2 percentage points |
| Overlap | 87% have a chance of payment between 10% and 90% | Almost every paid prescriber has comparable unpaid prescribers |
| Effect method on Twins: error in the average effect | 0.44 deaths per 100 (simple comparison 0.80) | About half the error of a simple comparison |
| Effect method on IHDP: error in each child's effect | 1.91 (simple comparison 3.90) | Individual effects are about twice as accurate |

Accuracy, F1, precision and recall are not used. They score yes/no predictions against a known answer, but a prescriber's true effect is never observed, and the payment model is used for its probabilities rather than yes/no calls.

## How the study works

| Year | What we use it for |
|---|---|
| 2022 | Describe every doctor *before* any payment: specialty, location, practice size, patients and prescribing habits |
| 2023 | Record whether the doctor received any payment |
| 2024 | Measure the doctor's brand-name share |

1. **Who is compared.** We keep doctors who received **no payment in 2022**: 672,895 of them. 22% were then paid for the first time in 2023.
2. **Making it a fair comparison.** Paid doctors differ from unpaid doctors before any payment. We use 82 traits from 2022 to predict each doctor's chance of being paid. We then weight the unpaid doctors so they look like the paid ones. After weighting, the two groups match closely on all 82 traits.
3. **Estimating the effect.** We use a "doubly robust" method [17, 18]. It combines a model of who gets paid with a model of what doctors prescribe. The answer stays reliable if either one of the two models is right. For differences between doctors we use the DR-learner [7] and, as a check, a causal forest [6].
4. **Checking the result.** We test the method on two datasets with known answers (IHDP [11] and Twins [13]). We also measure how strong a hidden factor would need to be to erase the result [14].

## Project status

| Stage | Status |
|---|---|
| Data download, cleaning and linking (2022–2024) | Done |
| Exploring the data | Done |
| Predicting who gets paid, and making groups comparable | Done |
| Testing the method on IHDP and Twins | Done |
| Main effect, effect by specialty and practice size | Done |
| What drives the differences, and checks for hidden factors | Done |
| Final report and presentation | In progress |

## Repository layout

```
.
├── README.md                 this file
├── results/                  plain-language results with charts (start here)
├── requirements.txt          pinned package versions
├── scripts/                  01-21, run in order (see below); config.py holds paths and years
├── data/
│   ├── README.md             raw-file checksums and row counts (generated)
│   ├── logs/                 summary numbers from every step, as JSON (committed)
│   ├── external/             IHDP and Twins test datasets (git-ignored, downloaded)
│   ├── interim/, processed/  row-level working files (git-ignored, regenerated)
└── reports/
    ├── figures/              all charts produced by the scripts (revised ones in model/baseline/)
    └── *.md                  detailed tables for sensitivity, explainability and practice size
```

## Data

All inputs are public. Download them into `~/Downloads` under the names below. The scripts read them from there and never change them; file names are set in [scripts/config.py](scripts/config.py).

| Dataset | One row per | Years | File name | Source |
|---|---|---|---|---|
| Open Payments, General Payments | payment | 2022, 2023 | `OP_DTL_GNRL_PGYR{year}_P06302026_06032026.csv` (7–8 GB each) | https://openpaymentsdata.cms.gov |
| Medicare Part D Prescribers by Provider | doctor | 2022, 2023, 2024 | `Medicare_Part_D_Prescribers_by_Provider_{year}.zip` (about 250 MB each) | https://data.cms.gov |
| IHDP test data | child | – | `ihdp_npci_1.csv` … `ihdp_npci_10.csv` → `data/external/ihdp/` | [CEVAE repository](https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/IHDP/csv) |
| Twins test data | twin pair | 1989–1991 | `twin_pairs_{X,T,Y}_3years_samesex.csv` → `data/external/twins/` | [CEVAE repository](https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/TWINS) |

Use Part D **by Provider**, not *by Provider and Drug*. Use only the **General** Open Payments file.

## How to run

```
pip install -r requirements.txt

python scripts/02_reduce_payments.py 2022     # ~11 min
python scripts/02_reduce_payments.py 2023     # ~12 min
python scripts/03_reduce_partd.py all
python scripts/04_link.py
python scripts/05_manifest.py                 # record checksums before deleting any raw file
python scripts/06_low_payment_check.py
python scripts/07_clean_features.py
python scripts/08_eda.py
python scripts/09_feature_check.py
python scripts/10_eda_extended.py
python scripts/12_propensity.py               # build the cohort; predict who gets paid
python scripts/13_balance.py                  # check that paid and unpaid groups match
python scripts/14_ihdp_benchmark.py           # test on IHDP (needs data/external/ihdp/)
python scripts/20_twins_benchmark.py          # test on Twins (needs data/external/twins/), ~40 min
python scripts/15_causal.py dr                # main effect, by specialty and size
python scripts/15_causal.py forest            # second method, as a check
python scripts/16_sensitivity.py              # how strong a hidden factor would need to be
python scripts/17_explain_effects.py          # what drives differences between doctors
python scripts/18_practice_size.py            # small vs large practices
python scripts/19_final_figures.py            # charts for the first version of the analysis
python scripts/21_results_charts.py           # simple charts in results/images/ (used by results/, the report and the deck)
python scripts/11_build_report.py             # local PDF summary
```

- Runs on a 16 GB laptop: the large payment files are read in pieces.
- Long scripts write a `.done` file in `data/logs/` when they finish.
- Python 3.10; package versions are pinned in [requirements.txt](requirements.txt).

## What each script does

| Script | What it does |
|---|---|
| `01`–`05` | Read the raw files, shrink them to one row per doctor, link payments to prescribing, record checksums |
| `06` | Check whether even small payments (meals) go with more brand-name prescribing. They do, so any payment counts |
| `07`–`10` | Clean the data, build doctor traits, explore the data |
| `11` | Build a local PDF summary |
| `12` | Build the 2022 cohort and predict each doctor's chance of being paid |
| `13` | Weight the groups and check they match on all traits |
| `14`, `20` | Test the methods on IHDP and Twins, where the true effect is known |
| `15` | Estimate the main effect and the effect by specialty and practice size |
| `16` | Measure how strong a hidden factor would need to be to erase the result |
| `17` | Find which traits drive differences between doctors, and check this on unseen doctors |
| `18` | Compare small and large practices directly |
| `19` | Draw charts for the first version of the analysis |
| `21` | Draw the simple charts in `results/images/` |

Summary numbers from each step are saved in `data/logs/`. The detailed tables are in [reports/baseline_sensitivity.md](reports/baseline_sensitivity.md), [reports/baseline_explainability.md](reports/baseline_explainability.md) and [reports/baseline_practice_size.md](reports/baseline_practice_size.md).

## Key data decisions

- **Hidden counts.** For privacy, CMS hides any count between 1 and 10. Total claims always equal brand + generic + other, so we can work out the smallest and largest possible value of each hidden brand count. For example, a total of 60 with 55 generic means brand is between 1 and 5. Main results use the middle value, and we also report the result at the extremes.
- **Linking.** Doctor IDs are read as text. Read as numbers, they turn into decimals and no records match.
- **Who is included.** Individual prescribers with no 2022 payment. Prescribers with no comparable match, such as pharmacists, who are almost never paid, are removed at the overlap step, because there is no one to compare them with.
- **Doctors missing in 2024.** Some doctors stop appearing in Part D by 2024. We report this separately: 91% of paid and 85% of unpaid doctors were still prescribing.
- **Earlier version.** A first version of the analysis used a slightly different cohort and found +0.35 points. The revised design above gives +0.49. Run steps 12, 13 and 15 with `--legacy` to reproduce the earlier version.

## Limitations

- **This is observational data, not an experiment.** The result assumes we measured the main ways paid and unpaid doctors differ. The hidden-factor check shows how much this assumption matters.
- **Hidden counts add uncertainty.** If every hidden count were at its extreme, the effect could lie anywhere from −1.9 to +2.9 points.
- **Specialty results are early findings.** Some specialties are small, and their ranges are wide.
- **The results show *where* the effect is larger, not *why*.**
- **Years in practice is not in these files.** It would need the national provider registry (NPPES).

## Next steps

1. Use payment **amount and type** as the treatment, instead of paid / not paid.
2. Finish the final report and presentation.

## Data handling and privacy

- This repository contains **no row-level data**: only code, summary numbers and charts. Data folders and file types (`*.parquet`, `*.csv`, `*.zip`, `*.xlsx`, `*.pdf`, `*.docx`, `*.pptx`) are git-ignored.
- Results are reported for groups of doctors only. We make no claims about any individual doctor.

## References
[1] DeJong C, Aguilar T, Tseng CW, Lin GA, Boscardin WJ, Dudley RA. Pharmaceutical industry sponsored meals and physician prescribing patterns for Medicare beneficiaries. JAMA Internal Medicine, 176(8), 1114–1122, 2016.
[2] Yeh JS, Franklin JM, Avorn J, Landon J, Kesselheim AS. Association of industry payments to physicians with the prescribing of brand name statins in Massachusetts. JAMA Internal Medicine, 176(6), 763–768, 2016.
[3] Centers for Medicare & Medicaid Services. Open Payments Data, General Payment Data, Program Years 2022 and 2023. https://openpaymentsdata.cms.gov
[4] Centers for Medicare & Medicaid Services. Medicare Part D Prescribers by Provider, 2022, 2023 and 2024. https://data.cms.gov
[5] Battocchi K, Dillon E, Hei M, Lewis G, Oka P, Oprescu M, Syrgkanis V. EconML: A Python package for ML based heterogeneous treatment effects estimation. PyWhy, 2019.
[6] Wager S, Athey S. Estimation and inference of heterogeneous treatment effects using random forests. Journal of the American Statistical Association, 113(523), 1228–1242, 2018.
[7] Kennedy EH. Towards optimal doubly robust estimation of heterogeneous causal effects. Electronic Journal of Statistics, 17(2), 3008–3049, 2023.
[8] Künzel SR, Sekhon JS, Bickel PJ, Yu B. Metalearners for estimating heterogeneous treatment effects using machine learning. PNAS, 116(10), 4156–4165, 2019.
[9] van der Laan MJ, Rubin D. Targeted maximum likelihood learning. International Journal of Biostatistics, 2(1), 2006.
[10] Semenova V, Chernozhukov V. Debiased machine learning of conditional average treatment effects and other causal functions. The Econometrics Journal, 24(2), 264–289, 2021.
[11] Hill JL. Bayesian nonparametric modeling for causal inference. Journal of Computational and Graphical Statistics, 20(1), 217–240, 2011.
[12] Dorie V, Hill J, Shalit U, Scott M, Cervone D. Automated versus do it yourself methods for causal inference: Lessons learned from a data analysis competition. Statistical Science, 34(1), 43–68, 2019.
[13] Louizos C, Shalit U, Mooij JM, Sontag D, Zemel R, Welling M. Causal effect inference with deep latent variable models. NeurIPS, 2017.
[14] Cinelli C, Hazlett C. Making sense of sensitivity: Extending omitted variable bias. Journal of the Royal Statistical Society, Series B, 82(1), 39–67, 2020.
[15] Crump RK, Hotz VJ, Imbens GW, Mitnik OA. Dealing with limited overlap in estimation of average treatment effects. Biometrika, 96(1), 187–199, 2009.
[16] Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score weighting. Journal of the American Statistical Association, 113(521), 390–400, 2018.
[17] Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients when some regressors are not always observed. Journal of the American Statistical Association, 89(427), 846–866, 1994.
[18] Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W, Robins J. Double/debiased machine learning for treatment and structural parameters. The Econometrics Journal, 21(1), C1–C68, 2018.
[19] Almond D, Chay KY, Lee DS. The costs of low birth weight. Quarterly Journal of Economics, 120(3), 1031–1083, 2005.
