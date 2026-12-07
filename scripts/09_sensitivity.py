"""Sensitivity to unmeasured confounding for the revised midpoint estimate.

Apply the Chernozhukov et al. omitted-variable bound to each exposure-specific
mean of Z - r*S, where S indicates 2024 observation and Z is the observed
midpoint share times S. Invert the bounds over candidate shares r. Crossing
the two arms' endpoints gives a conservative range for the ratio contrast.
https://arxiv.org/abs/2112.13398
"""
import importlib
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression

from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.baseline_effects import arm_scores, observed_share
from shared.config import LOGS, PROJECT
from shared.report_versions import archive_outputs

causal = importlib.import_module("08_causal")
propensity = importlib.import_module("03_propensity")

BENCHMARKS = {
    "2022 specialty": ["specialty"],
    "2022 brand share": ["x_brand_share_22", "x_brand_imputed_22"],
}


def riesz_norms(t, e):
    """Orthogonal second-moment estimates for 1(T=a) / P(T=a|X)."""
    probability = np.column_stack((1 - e, e))
    assigned = np.column_stack((~t, t))
    norms = (2 / probability - assigned / probability**2).mean(axis=0)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("The estimated payment-weight second moments must be positive.")
    return norms


def ratio_bounds(numerator, presence, residual_moments, norm, cf_y, cf_d):
    """Invert the omitted-variable bound for E[Z(a) - r*S(a)] over r in [0, 100]."""
    if not (presence > 0 and 0 <= numerator <= 100 * presence):
        raise ValueError("The adjusted presence and midpoint share are outside their supported ranges.")
    if not (0 <= cf_y <= 1 and 0 <= cf_d < 1):
        raise ValueError("Outcome strength must be in [0, 1] and payment strength in [0, 1).")
    midpoint = numerator / presence
    multiplier = np.sqrt(norm * cf_y * cf_d / (1 - cf_d))
    if multiplier == 0:
        return midpoint, midpoint

    def margin(r, direction):
        direction_vector = np.array([1, -r])
        residual_sd = np.sqrt(max(0, direction_vector @ residual_moments @ direction_vector))
        return presence * (midpoint - r) + direction * multiplier * residual_sd

    lower = 0.0 if margin(0, -1) <= 0 else brentq(margin, 0, midpoint, args=(-1,))
    upper = 100.0 if margin(100, 1) >= 0 else brentq(margin, midpoint, 100, args=(1,))
    return lower, upper


def contrast_bounds(numerator, presence, residual_moments, norms, cf_y, cf_d):
    unpaid, paid = [ratio_bounds(n, p, residual_moments, norm, cf_y, strength)
                    for n, p, norm, strength in zip(numerator, presence, norms, cf_d)]
    return paid[0] - unpaid[1], paid[1] - unpaid[0]


def tipping_strength(bounds):
    """At equal strength, find the first point where the range contains zero."""
    lo, hi = bounds(0)
    if lo <= 0 <= hi:
        return 0.0
    endpoint, sign = (0, 1) if lo > 0 else (1, -1)

    def distance(strength):
        return sign * bounds(strength)[endpoint]

    return brentq(distance, 0, 0.999999) if distance(0.999999) <= 0 else None


def refit_propensity(X, t, fold, model_name):
    """Refit the selected learner on the same retained rows and folds for each benchmark."""
    output = np.empty(len(t))
    rng = np.random.default_rng(propensity.SEED)
    categorical = X.select_dtypes(include="category").columns.tolist()
    numeric = X.select_dtypes(exclude="category").columns.tolist()
    use_calibration = model_name.endswith("_cal")
    for k in np.unique(fold):
        train, test = np.flatnonzero(fold != k), fold == k
        if use_calibration:
            calibration = rng.random(len(train)) < propensity.CAL_FRACTION
            fit = train[~calibration]
        else:
            fit = train
        model = propensity.logistic(numeric, categorical) if model_name.startswith("lr") else propensity.boosting()
        model.fit(X.iloc[fit], t[fit])
        scores = model.predict_proba(X.loc[test])[:, 1]
        if use_calibration:
            calibration_rows = train[calibration]
            calibrator = IsotonicRegression(out_of_bounds="clip").fit(
                model.predict_proba(X.iloc[calibration_rows])[:, 1], t[calibration_rows]
            )
            scores = calibrator.predict(scores)
        output[test] = scores
    return np.clip(output, baseline.MIN_PROPENSITY, 1 - baseline.MIN_PROPENSITY)


def benchmark_reference(X, t, fold, outcome, model_name):
    prediction0, prediction1 = causal.cross_fit_mu(X, t, outcome, fold)
    residuals = outcome - np.where(t, prediction1, prediction0)
    propensity_scores = refit_propensity(X, t, fold, model_name)
    return np.mean(residuals**2), riesz_norms(t, propensity_scores)


def estimate(m, model_name, saved):
    spec = baseline.SPEC
    keep = m[f"keep_{spec}"].to_numpy(bool)
    if int(keep.sum()) != saved["n"]:
        raise ValueError("The propensity sample differs from the saved step 08 result. Rerun step 08 first.")

    X = baseline.features(m)
    t = m["treated"].to_numpy(bool)
    fold = m[f"fold_{spec}"].to_numpy()
    e = m[f"ps_{spec}"].to_numpy()
    presence = m["observed_2024"].to_numpy(float)
    contribution = np.where(presence, 100 * m[baseline.OUTCOMES["mid"]].to_numpy(), 0)

    print("Refitting the step 08 midpoint and presence models ...", flush=True)
    mu0_s, mu1_s = causal.cross_fit_mu(X, t, presence, fold)
    mu0_z, mu1_z = causal.cross_fit_mu(X, t, contribution, fold)
    s_scores = arm_scores(presence, t, e, mu0_s, mu1_s)[keep]
    z_scores = arm_scores(contribution, t, e, mu0_z, mu1_z)[keep]
    share, _ = observed_share(z_scores, s_scores)
    midpoint = float(share[1] - share[0])
    saved_share = saved["brand_share_among_observed_pp"]
    if not np.isclose(midpoint, saved_share["midpoint"]["est"], rtol=0, atol=0.0002):
        raise ValueError("Could not reproduce the saved step 08 midpoint. Rerun step 08 before sensitivity analysis.")

    residuals = np.column_stack((contribution - np.where(t, mu1_z, mu0_z),
                                 presence - np.where(t, mu1_s, mu0_s)))[keep]
    residual_moments = residuals.T @ residuals / len(residuals)
    norms = riesz_norms(t[keep], e[keep])
    z_means, s_means = z_scores.mean(axis=0), s_scores.mean(axis=0)

    def bounds(cf_y, cf_d):
        return contrast_bounds(z_means, s_means, residual_moments, norms, cf_y, cf_d)

    def equal_bounds(strength):
        return bounds(strength, (strength, strength))

    tipping = tipping_strength(equal_bounds)
    strengths = {0.0, 0.005, 0.01, 0.02, 0.05}
    if tipping is not None:
        strengths.add(tipping)
    equal_scenarios = [{"strength": strength, "bounds_pp": equal_bounds(strength)} for strength in sorted(strengths)]

    # Calibrate at a candidate share between the estimated arm-specific shares.
    # Fit both full and reduced nuisance models on the same trimmed rows.
    share_reference = float(share.mean())
    X = X.loc[keep].reset_index(drop=True)
    t, fold = t[keep], fold[keep]
    reference_outcome = (contribution - share_reference * presence)[keep]
    print("Fitting the full benchmark model on the overlap sample ...", flush=True)
    full_mse, full_norm = benchmark_reference(X, t, fold, reference_outcome, model_name)
    if full_mse <= 0:
        raise ValueError("Cannot calibrate benchmarks with zero residual outcome variance.")
    benchmarks = []
    for label, columns in BENCHMARKS.items():
        print(f"Refitting without {label} ...", flush=True)
        reduced_mse, reduced_norm = benchmark_reference(X.drop(columns=columns), t, fold, reference_outcome, model_name)
        outcome_gain = max(0.0, (reduced_mse - full_mse) / full_mse)
        cf_y = min(outcome_gain, 1.0)
        cf_d = np.maximum(0, (full_norm - reduced_norm) / full_norm)
        benchmarks.append({"omitted_features": label, "cf_y": float(cf_y), "outcome_residual_gain": float(outcome_gain),
                           "cf_d_unpaid": float(cf_d[0]),
                           "cf_d_paid": float(cf_d[1]), "bounds_pp": bounds(cf_y, cf_d)})

    return {
        "n": int(keep.sum()),
        "midpoint_pp": midpoint,
        "midpoint_ci_95_pp": [saved_share["midpoint"]["ci_lo"], saved_share["midpoint"]["ci_hi"]],
        "suppression_range_pp": [saved_share["suppression_lower"]["est"], saved_share["suppression_upper"]["est"]],
        "equal_strength_to_include_zero": tipping,
        "equal_strength_scenarios": equal_scenarios,
        "benchmark_reference_share": share_reference,
        "benchmarks": benchmarks,
    }, equal_bounds


def format_range(bounds):
    return f"{bounds[0]:+.3f} to {bounds[1]:+.3f}"


def report_text(result):
    tipping = result["equal_strength_to_include_zero"]
    threshold = f"**{tipping:.2%}**" if tipping is not None else "above the evaluated range"
    lines = [
        "# Unmeasured-confounding sensitivity",
        "",
        f"The revised midpoint contrast is **{result['midpoint_pp']:+.3f} percentage points** among "
        f"{result['n']:,} prescribers retained after overlap trimming "
        f"(95% confidence interval {format_range(result['midpoint_ci_95_pp'])} points).",
        f"The estimated range first reaches zero at an equal strength of {threshold} "
        "on the outcome and payment-weight scales, assuming the most adverse alignment of the two.",
        "",
        "Outcome strength is the share of residual outcome variation a hidden factor could explain. "
        "Payment-weight strength is the share of the richer model's inverse-weight second moment "
        "attributable to adding that factor, measured separately for unpaid and paid prescribers.",
        "",
        "![Estimated midpoint sensitivity range](figures/model/baseline/c05_unmeasured_confounding.png)",
        "",
        "| Equal strength on both scales | Estimated contrast range (points) |",
        "|---:|---:|",
    ]
    for scenario in result["equal_strength_scenarios"]:
        lines.append(f"| {scenario['strength']:.2%} | {format_range(scenario['bounds_pp'])} |")
    lines += [
        "",
        "## Observed benchmarks",
        "",
        "Each benchmark refits the outcome and payment models after omitting the named feature. "
        "The outcome benchmark uses reported brand share multiplied by follow-up presence, "
        f"centered at a candidate share of {result['benchmark_reference_share']:.2f}%.",
        "",
        "| Benchmark | Outcome strength | Unpaid weight strength | Paid weight strength | Estimated contrast range (points) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in result["benchmarks"]:
        lines.append(f"| {row['omitted_features']} | {row['cf_y']:.2%} | {row['cf_d_unpaid']:.2%} | "
                     f"{row['cf_d_paid']:.2%} | {format_range(row['bounds_pp'])} |")
    lines += [
        "",
        "The ranges are estimated worst-case bias bounds for the midpoint. "
        "They allow the two payment scenarios to move in opposite directions and exclude sampling uncertainty. "
        f"The separate claim-suppression range is {format_range(result['suppression_range_pp'])} points. "
        "These analyses assess distinct sources of uncertainty.",
        "",
        "The method uses the omitted-variable bias bounds of "
        "[Chernozhukov et al.](https://arxiv.org/abs/2112.13398).",
        "",
    ]
    return "\n".join(lines)


def plot_sensitivity(result, equal_bounds, path):
    tipping = result["equal_strength_to_include_zero"]
    max_strength = min(0.999999, max(0.025, 1.8 * tipping)) if tipping is not None else 0.05
    grid = np.linspace(0, max_strength, 151)
    lower, upper = np.array([equal_bounds(strength) for strength in grid]).T
    fig, ax = plt.subplots(figsize=(7.7, 4.1))
    ax.fill_between(100 * grid, lower, upper, color=style.PAID, alpha=0.20, label="Estimated sensitivity range")
    ax.plot(100 * grid, lower, color=style.PAID)
    ax.plot(100 * grid, upper, color=style.PAID)
    ax.axhline(0, color=style.INK2, linewidth=1)
    if tipping is not None:
        ax.axvline(100 * tipping, color=style.UNPAID, linestyle="--", label=f"Range reaches zero at {tipping:.2%}")
    ax.set_xlim(0, 100 * max_strength)
    ax.set_xlabel("Equal outcome and payment-weight strength (%)")
    ax.set_ylabel("Brand-share contrast (percentage points)")
    ax.set_title("Sensitivity of the midpoint to unmeasured confounding")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    start = time.monotonic()
    m = pd.read_parquet(baseline.MODEL)
    saved = json.loads((LOGS / "baseline_causal_dr.json").read_text(encoding="utf-8"))
    model_name = json.loads((LOGS / "baseline_propensity.json").read_text(encoding="utf-8"))[baseline.SPEC]["primary"]
    result, equal_bounds = estimate(m, model_name, saved)

    report = PROJECT / "reports" / "baseline_sensitivity.md"
    figure = baseline.FIG / "c05_unmeasured_confounding.png"
    log = LOGS / "baseline_sensitivity.json"
    archive_outputs("09_sensitivity", report, figure, log)
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot_sensitivity(result, equal_bounds, figure)
    report.write_text(report_text(result), encoding="utf-8")
    log.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved {report.relative_to(PROJECT)} in {time.monotonic() - start:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
