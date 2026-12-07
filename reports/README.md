# Results

**Question:** do payments from drug companies lead doctors to prescribe more brand-name drugs in Medicare? And for which doctors is the effect largest?

**Short answer:** yes, but only a little. Out of every 100 prescriptions, a doctor who got a first payment in 2023 wrote about **half of one extra brand-name prescription** in 2024 (10.7 instead of 10.2). The effect is larger for nurse practitioners, internal medicine doctors, eye doctors and doctors who write few prescriptions. It is about zero for dentists and emergency doctors.

**How the study works:** we start with doctors who got no payment in 2022. Some of them were paid in 2023 and some were not. We then compare their prescribing in 2024, after making the two groups alike on everything we knew about them in 2022.

The Medicare charts use the study cohort of 2022 Part D prescribers with no recorded 2022 payment. Charts of 2024 brand-name prescribing include cohort members who appear in the 2024 file and use the midpoint of each hidden count's range.

**Two terms used below:**
- **Brand-name share:** the percentage of a doctor's prescriptions that are brand-name drugs rather than cheaper generics. "+0.5 points" means the share moved from, say, 10.2% to 10.7%.
- **Likely range:** the range the true value probably falls in. We are 95% sure the true value is inside it. A range that does not include zero means the effect is very unlikely to be chance.

---

## 1. Who gets paid

![Share of doctors paid, by specialty](figures/01_who_gets_paid.png)

**How to read it:** each bar is one specialty. The number is the percentage of its prescribers who were paid.

**What it shows:** the percentage of doctors in each specialty who received any payment in 2023.

**What it means:** among the specialties shown, the share who were paid ranges from about 12 to 40 in 100. The difference is one reason the analysis compares prescribers with similar 2022 characteristics.

## 2. How much doctors are paid

![Payment amounts](figures/02_payment_amounts.png)

**How to read it:** each bar is a range of total 2023 payments. The number is the share of paid prescribers in that range.

**What it shows:** how much each paid doctor received in total during 2023.

**What it means:** most payments are small. The median paid prescriber in the study cohort received **$61** for the year, and **86%** received only food and drinks, such as a sponsored lunch.

## 3. What goes with brand-name prescribing

![Doctor traits against brand-name share](figures/03_what_goes_with_brand_use.png)

**How to read it:** each bar is one trait. The number is its correlation with 2024 brand-name share: 0 means no link, 1 means a perfect link, and a negative number means the two move in opposite directions.

**What it shows:** how closely each trait goes with brand-name prescribing.

**What it means:** the same traits that go with brand-name prescribing also go with getting paid. We have to account for them before blaming the payment.

## 4. Prescribing habits last from year to year

![2022 vs 2024 brand-name share](figures/04_habits_last.png)

**How to read it:** prescribers observed in 2024 are split into five groups by their 2022 brand-name share. The label gives each group's 2022 average. The bar shows the same group's 2024 average.

**What it shows:** whether prescribers who used many brand names in 2022 still did in 2024.

**What it means:** groups with higher brand-name use in 2022 also had higher average use in 2024. The study uses 2022 prescribing to help account for these differences.

## 5. Predicting who gets paid

![How many prescribers have a comparable match](figures/05_propensity_calibration.png)

**How to read it:** each bar is a share of the 672,895 prescribers with no 2022 payment. "Good match" means the model's predicted chance of payment is between 10% and 90%, so similar prescribers exist in both the paid and unpaid groups.

**What it shows:** we built a model that predicts each prescriber's chance of being paid from their 2022 traits, then checked how many prescribers have comparable prescribers in the other group.

**What it means:** 87 in 100 prescribers have a good match. The 11% with no comparable prescriber, such as pharmacists who are almost never paid, are left out so that every comparison is fair. The model's predictions are accurate: when it says "30% chance", about 30% of those prescribers really were paid (average error 0.2 percentage points). Its scores are in the table at the end of this page.

## 6. Making paid and unpaid doctors comparable

![Differences between groups before and after weighting](figures/06_balance_after_weighting.png)

**How to read it:** the bars show the largest gap between paid and unpaid prescribers on any of the 82 traits, before and after weighting. The gap is measured in standard deviations, so traits on different scales can be compared. The dashed line at 0.1 is the usual limit for "well balanced".

**What it shows:** how different the paid and unpaid groups are, before and after we adjust them.

**What it means:** we give more weight to unpaid doctors who look like paid doctors, and less weight to those who do not. Before this adjustment, some traits differ noticeably between the groups. Before, the largest gap is 0.171 and 6 traits are above the limit. After, the largest gap is 0.007 and none are above it. The comparison is now like-for-like on everything we measured.

## 7–8. Testing the method where the answer is known

![IHDP test](figures/07_benchmark_ihdp.png)
![Twins test](figures/08_benchmark_twins.png)

**How to read it:** each bar is one method; shorter is better. Teal is our main method.
- IHDP chart: the typical error in each child's own effect (√PEHE). This tests how well a method tells people apart.
- Twins chart: how far the estimated average effect is from the true one, in deaths per 100 births.

**What it shows:** two public datasets where the true effect is already known. IHDP is an infant health programme; Twins uses US twin births, where the heavier twin is the "treated" one. Each bar shows how far a method's answer lands from the truth. Shorter bars are better.

**What it means:** our main method (the DR-learner) did better than a simple comparison on both tests, so we can trust it more on the Medicare data.

- **Twins:** being the heavier twin truly means 2.5 fewer deaths per 100 babies. The simple comparison was off by 0.8 deaths per 100. Our main method and our second method (causal forest) were each off by only 0.4, about half the error.
- **IHDP:** here the useful test is how well each method predicts the effect *for each child*. Our main method's predictions were about twice as accurate as the simple comparison's. The causal forest did less well on IHDP's average effect, which is one reason it is only our second method.

| Test | Simple comparison | Our main method (DR-learner) |
|---|---|---|
| Twins: error in the average effect | 0.8 deaths per 100 | **0.4 deaths per 100** |
| IHDP: error in each child's effect (on the dataset's outcome scale) | 3.9 | **1.9** |

## 9. Main result: the effect of a first payment

![Main result](figures/09_main_result.png)

**How to read it:** each bar is one way of measuring the effect. Teal is the main result. The black line on it is its likely range: we are 95% sure the true effect is between 0.43 and 0.55.

**What it shows:** how much a first payment in 2023 changed a doctor's 2024 brand-name share, with a likely range for each estimate.

| Comparison | Change in brand-name share |
|---|---|
| Simple difference, paid minus unpaid | +0.75 points |
| **After making the groups comparable (main result)** | **+0.49 points, likely range 0.43 to 0.55** |
| Second method, as a check | +0.41 points |

**What it means:** paid doctors prescribe more brand names partly because of *who they are*. That explains about a third of the simple difference. The rest, about half a point, is the effect of the payment itself. On a typical brand-name share of 10%, that is about a 5% relative increase. That is small for one doctor, but it adds up across the hundreds of thousands of doctors who are paid.

**Two notes:**
- Paid doctors were also more likely to still be prescribing in Medicare in 2024: 91 in 100, compared with 85 in 100 unpaid doctors.
- CMS hides some small counts to protect privacy. If every hidden count fell at its extreme, the result could lie anywhere from −1.9 to +2.9. The +0.49 assumes the hidden counts sit in the middle of their possible range.

## 10. Which specialties are affected most

![Effect by specialty](figures/10_effect_by_specialty.png)

**How to read it:** each bar is one specialty's estimated effect. Teal means the effect is clearly above zero; grey means its likely range includes zero, so it could be no effect.

**What it shows:** the effect of a payment within each large specialty.

| Larger effect | About no effect |
|---|---|
| Optometrists +1.2 points | Dentists +0.1 |
| Ophthalmologists +1.0 | Emergency doctors 0.0 |
| Internal medicine +1.0 | OB/GYN −0.3 |
| Nurse practitioners +0.9 | |

**What it means:** the effect is strongest in specialties that prescribe many brand-name drugs, such as eye drops and long-term medicines. These are early findings, and some specialties have small numbers of doctors and wide ranges.

## 11. Doctors who write few vs many prescriptions

![Effect by practice size](figures/11_effect_by_practice_size.png)

**How to read it:** each bar is a group of prescribers by how many Medicare prescriptions they wrote in 2022. The gap between the smallest and largest groups is +0.56 points (likely range 0.38 to 0.74).

| 2022 prescriptions | Change in brand-name share |
|---|---|
| Fewer than 50 | +0.82 points |
| 50 to 499 | +0.58 points |
| 500 or more | +0.26 points |

**What it means:** a payment has about three times the effect on low-volume prescribers as on high-volume ones. One possible reason is that a single sales visit makes up a bigger part of what a low-volume prescriber hears about drugs.

Small prescribers have more counts hidden by CMS, so their worst-case range is wide (−3.8 to +5.5). Read the size difference as a strong hint, not settled.

## 12. What explains the differences between doctors

![What drives the effect](figures/12_what_drives_the_effect.png)

**How to read it:** each bar is one trait. The number is how much, on average, that trait moves a prescriber's predicted effect up or down, in percentage points. These numbers come from SHAP, a standard method for explaining a model's predictions.

**What it means:** specialty matters most. After that come the prescriber's own 2022 brand-name share, how sick their patients are and how expensive their prescriptions are. We also checked this on prescribers the model had never seen. Those it predicted would respond most really did respond more, by +0.63 points compared with those it predicted would respond least.

## 13. What if we missed something?

![Sensitivity to hidden factors](figures/13_sensitivity_hidden_confounding.png)

**How to read it:** each bar is the range the effect could take. The black line is zero (no effect). Teal bars stay above zero; the grey bar crosses it.
- Top: our result, with nothing missing.
- Middle: if a hidden factor as strong as the prescriber's own past prescribing had been left out.
- Bottom: if a hidden factor as strong as specialty had been left out.

**What it shows:** how strong an unmeasured factor would have to be to make the effect disappear.

**What it means:** we cannot measure everything, such as a doctor's personal attitude toward drug reps. To cancel the effect, such a hidden factor would have to explain about 1.65% of both who gets paid and what they prescribe. Here is what that would take in practice:
- A hidden factor **as strong as a doctor's past prescribing**, our strongest measured trait, would still leave the effect positive.
- A hidden factor **as strong as specialty** could cancel it.

So the result holds up reasonably well, but it is strong evidence, not proof.

---

## How good are the models?

| Check | Result | What it means |
|---|---|---|
| Payment model: AUC | 0.68 (logistic regression 0.66) | It ranks a paid doctor above an unpaid one 68% of the time |
| Payment model: Brier score | 0.159 (logistic regression 0.162) | Average squared error of the predicted chance; lower is better |
| Payment model: calibration error | 0.0024 | Predicted chances are off by about 0.2 percentage points |
| Overlap | 87% of doctors have a chance between 10% and 90% | Almost every paid doctor has similar unpaid doctors |
| Effect methods: Twins and IHDP | See section 7–8 | Error measured against the known true effect |

All scores come from doctors the model did not see during training.

**Why not accuracy, F1, precision or recall?** These measures check yes/no predictions against a known answer. They do not fit here for two reasons:
- We never see a doctor's true effect, because no doctor is both paid and unpaid.
- We use the payment model for its probabilities, not for yes/no calls.

So the payment model is judged on how good its probabilities are, and the effect methods are judged on test data where the true answer is known.

## Limitations

- This uses real-world records, not an experiment. The result assumes we measured the main ways paid and unpaid doctors differ.
- Hidden small counts in the CMS data add uncertainty.
- The results describe groups of doctors, not any individual doctor.
