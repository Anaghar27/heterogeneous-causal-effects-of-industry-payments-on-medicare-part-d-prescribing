# Results

**Question:** do payments from drug companies lead doctors to prescribe more brand-name drugs in Medicare? And for which doctors is the effect largest?

**Short answer:** yes, but only a little. Out of every 100 prescriptions, a doctor who got a first payment in 2023 wrote about **half of one extra brand-name prescription** in 2024 (10.7 instead of 10.2). The effect is larger for nurse practitioners, internal medicine doctors, eye doctors and doctors who write few prescriptions. It is about zero for dentists and emergency doctors.

**How the study works:** we start with doctors who got no payment in 2022. Some of them were paid in 2023 and some were not. We then compare their prescribing in 2024, after making the two groups alike on everything we knew about them in 2022.

The charts are copied here from `reports/` so this folder can be read on its own. Every number comes from the scripts and logs in this repository.

**Two terms used below:**
- **Brand-name share:** the percentage of a doctor's prescriptions that are brand-name drugs rather than cheaper generics. "+0.5 points" means the share moved from, say, 10.2% to 10.7%.
- **Likely range:** the range the true value probably falls in. We are 95% sure the true value is inside it. A range that does not include zero means the effect is very unlikely to be chance.

---

## 1. Who gets paid

![Share of doctors paid, by specialty](images/01_who_gets_paid.png)

**How to read it:** each bar is one specialty. Bar length is the percentage of its doctors who were paid. Orange marks the highest and the lowest.

**What it shows:** the percentage of doctors in each specialty who received any payment in 2023.

**What it means:** payments are not handed out at random. In some specialties only 14 in 100 doctors are paid; in others 83 in 100 are. Paid and unpaid doctors are different kinds of doctors to start with, so a simple comparison between them would be misleading.

## 2. How much doctors are paid

![Payment amounts](images/02_payment_amounts.png)

**What it shows:** how much each paid doctor received in total during 2023.

**What it means:** most payments are small. The typical (middle) doctor received **$210** for the year, and **3 in 4** paid doctors received nothing but food and drinks, such as a sponsored lunch.

## 3. What goes with brand-name prescribing

![Doctor traits against brand-name share](images/03_what_goes_with_brand_use.png)

**What it shows:** how brand-name share differs by doctor traits such as specialty, patient mix and drug cost.

**What it means:** the same traits that go with brand-name prescribing also go with getting paid. We have to account for them before blaming the payment.

## 4. Prescribing habits last from year to year

![2022 vs 2024 brand-name share](images/04_habits_last.png)

**How to read it:** doctors are split into 20 equal groups by their 2022 brand-name share, and each dot is one group. The dashed line means "no change since 2022". Teal is doctors paid in 2023; grey is doctors not paid.

**What it shows:** each doctor's brand-name share in 2022 against their share in 2024.

**What it means:** habits barely change. Doctors who prescribed many brand names in 2022 nearly always did so again in 2024. Their past prescribing is the best single predictor of their future prescribing, so the study takes it into account.

## 5. Predicting who gets paid

![Predicted vs actual chance of being paid](images/05_propensity_calibration.png)

**How to read it:**
- *lr* = logistic regression, *gb* = gradient boosting (the model we use), *gb + isotonic* = gradient boosting with an extra adjustment step.
- *AUC* = how often the model ranks a paid doctor above an unpaid one (0.5 is a coin flip, 1.0 is perfect).
- *ECE* (calibration error) = the average gap between predicted and actual payment rates.
- Dots on the grey diagonal mean the predictions are right.

**What it shows:** a model's predicted chance that a doctor gets paid, compared with how often doctors with that prediction were actually paid.

**What it means:** when the model says "30% chance", about 30% of those doctors really were paid. The points sit on the diagonal line, so the predictions are trustworthy. This matters because we use these chances to make the groups comparable in the next step. Most doctors (87 in 100) have a chance between 10% and 90%, so almost every paid doctor has similar unpaid doctors to compare against.

## 6. Making paid and unpaid doctors comparable

![Differences between groups before and after weighting](images/06_balance_after_weighting.png)

**How to read it:**
- Each row is one trait.
- The x-axis is the *standardized mean difference*: the gap between paid and unpaid doctors, measured in standard deviations (0 means no gap).
- Orange is before weighting; blue and green are after the two weighting methods.
- The shaded band from −0.1 to +0.1 is the usual "well balanced" zone.

**What it shows:** for each of 82 doctor traits, how different the paid and unpaid groups are. Each trait is shown before and after we adjust the groups.

**What it means:** we give more weight to unpaid doctors who look like paid doctors, and less weight to those who do not. Before this adjustment, some traits differ noticeably between the groups. After it, every trait is almost identical: all dots fall well inside the "good match" line. The comparison is now like-for-like on everything we measured.

## 7–8. Testing the method where the answer is known

![IHDP test](images/07_benchmark_ihdp.png)
![Twins test](images/08_benchmark_twins.png)

**How to read it:**
- *Naive* = simple comparison. *IPW* = weighting only. *DR-learner* = our main method. *Causal forest* = our second method.
- *Error in the average effect* = how far the estimated average is from the true average.
- *√PEHE* = the typical error in each person's own effect, so it tests how well a method tells people apart.
- The thin lines on the bars show how much the error varied across the 10 repeated runs.

**What it shows:** two public datasets where the true effect is already known. IHDP is an infant health programme; Twins uses US twin births, where the heavier twin is the "treated" one. Each bar shows how far a method's answer lands from the truth. Shorter bars are better.

**What it means:** our main method (the DR-learner) did better than a simple comparison on both tests, so we can trust it more on the Medicare data.

- **Twins:** being the heavier twin truly means 2.5 fewer deaths per 100 babies. The simple comparison was off by 0.8 deaths per 100. Our main method and our second method (causal forest) were each off by only 0.4, about half the error.
- **IHDP:** here the useful test is how well each method predicts the effect *for each child*. Our main method's predictions were about twice as accurate as the simple comparison's. The causal forest did less well on IHDP's average effect, which is one reason it is only our second method.

| Test | Simple comparison | Our main method (DR-learner) |
|---|---|---|
| Twins: error in the average effect | 0.8 deaths per 100 | **0.4 deaths per 100** |
| IHDP: error in each child's effect (on the dataset's outcome scale) | 3.9 | **1.9** |

## 9. Main result: the effect of a first payment

![Main result](images/09_main_result.png)

**How to read it:**
- *Midpoint with 95% CI* is our estimate when each hidden count is set to the middle of its possible range. The blue dot is +0.49. Its likely range (0.43 to 0.55) is so narrow that it hides behind the dot.
- *Suppression range* is the worst case if every hidden count were at its extreme.
- The vertical line at 0 means "no effect".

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

![Effect by specialty](images/10_effect_by_specialty.png)

**How to read it:** each dot is the estimated effect for one specialty. The line through it is the likely range (95% CI). If a line crosses 0, that specialty's effect could be zero. Longer lines mean fewer doctors and more uncertainty.

**What it shows:** the effect of a payment within each large specialty.

| Larger effect | About no effect |
|---|---|
| Optometrists +1.2 points | Dentists +0.1 |
| Ophthalmologists +1.0 | Emergency doctors 0.0 |
| Internal medicine +1.0 | OB/GYN −0.3 |
| Nurse practitioners +0.9 | |

**What it means:** the effect is strongest in specialties that prescribe many brand-name drugs, such as eye drops and long-term medicines. These are early findings, and some specialties have small numbers of doctors and wide ranges.

## 11. Doctors who write few vs many prescriptions

![Effect by practice size](images/11_effect_by_practice_size.png)

**How to read it:**
- The blue dot and its whiskers are the estimate and its likely range.
- The grey bar is the worst case for hidden counts. Small practices have the widest grey bars, because more of their counts are hidden.
- *Smaller minus larger* is the gap between the two groups: +0.56 points.
- The chart compares only the smallest and largest groups; the 50–499 group appears in the table below.

**What it shows:** the effect for doctors grouped by how many Medicare prescriptions they wrote in 2022.

| Prescriptions in 2022 | Change in brand-name share |
|---|---|
| Fewer than 50 | +0.8 points |
| 50 to 499 | +0.6 points |
| 500 or more | +0.3 points |

**What it means:** a payment has about three times the effect on low-volume prescribers as on high-volume ones. One possible reason is that a single sales visit makes up a bigger part of what a low-volume prescriber hears about drugs.

## 12. What explains the differences between doctors

![What drives the effect](images/12_what_drives_the_effect.png)

**How to read it:**
- *Mean absolute SHAP contribution* is, on average, how many points a trait moves a doctor's predicted effect up or down. Longer bars mean the trait matters more.
- "Unavailable" rows mean the value was hidden by CMS for that doctor.

**What it shows:** which doctor traits best explain why a payment affects some doctors more than others. Longer bars mean the trait matters more.

**What it means:** specialty matters most. After that come the doctor's own 2022 brand-name share, how sick their patients are and how expensive their prescriptions are. We also checked this on doctors the model had never seen. Those it predicted would respond most really did respond more, by +0.6 points compared with those it predicted would respond least.

## 13. What if we missed something?

![Sensitivity to hidden factors](images/13_sensitivity_hidden_confounding.png)

**How to read it:**
- The x-axis is the strength of an imaginary hidden factor: the percentage of the variation in both prescribing and payment that it would explain.
- The blue band is the range of effects that would still be possible at that strength.
- The red dashed line is where the band first touches 0, at 1.65%.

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
