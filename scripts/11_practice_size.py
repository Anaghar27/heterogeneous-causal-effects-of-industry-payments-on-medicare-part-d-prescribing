"""Compare smaller and larger 2022 practices on the revised overlap sample."""
import importlib
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared import baseline_effects as effects
from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.config import LOGS, PROJECT
from shared.report_versions import archive_outputs

causal = importlib.import_module("08_causal")
balance = importlib.import_module("05_balance")

SMALL = "Fewer than 50"
LARGE = "500 or more"


def practice_groups(m):
    return {SMALL: m["x_log_clms"].lt(np.log(50)), LARGE: m["x_log_clms"].ge(np.log(500))}


def group_contrasts(brand_scores, presence_scores, selected):
    """The paid and unpaid arms can take different suppression endpoints."""
    presence = presence_scores[selected]
    shares = {}
    for endpoint, scores in brand_scores.items():
        means, influence = effects.observed_share(scores[selected], presence)
        shares[endpoint] = tuple(zip(means, influence.T))
    presence_pp = 100 * presence
    return {
        "midpoint": shares["mid"],
        "suppression_lower": (shares["hi"][0], shares["lo"][1]),
        "suppression_upper": (shares["lo"][0], shares["hi"][1]),
        "followup": tuple(zip(presence_pp.mean(axis=0), presence_pp.T)),
    }


def difference_between_groups(smaller, larger):
    """Subtract two arm contrasts, using the influence scores from disjoint groups."""
    estimates, variances = [], []
    for unpaid, paid in (smaller, larger):
        difference = paid[1] - unpaid[1]
        estimates.append(paid[0] - unpaid[0])
        variances.append(difference.var(ddof=1) / len(difference))
    return effects.normal_interval(estimates[0] - estimates[1], np.sqrt(sum(variances)))


def brand_summary(midpoint, lower, upper):
    if not lower["est"] <= midpoint["est"] <= upper["est"]:
        raise ValueError("The estimated suppression endpoints do not enclose the midpoint.")
    return {
        "midpoint": midpoint,
        "suppression_range": [lower["est"], upper["est"]],
        "suppression_ci_95": [lower["ci_lo"], upper["ci_hi"]],
    }


def diagnostics(eligible, retained, X):
    """Count follow-up and wide outcomes and assess balance within a practice-size group."""
    counts = baseline.followup_summary(retained)
    weights = retained[f"w_ate_{baseline.SPEC}"].to_numpy()
    treated = retained["treated"].to_numpy(bool)
    for label, arm in (("unpaid", ~treated), ("paid", treated)):
        observed = counts[label]["observed_2024"]
        counts[label]["eligible_before_trimming"] = int(eligible["treated"].eq(label == "paid").sum())
        counts[label]["effective_sample_size"] = round(balance.ess(weights[arm]))
        counts[label]["observed_pct"] = 100 * observed / counts[label]["eligible"]
        counts[label]["wide_among_observed_pct"] = 100 * counts[label]["wide_bounds_2024"] / observed
    features = balance.covariates(retained, X, baseline.NUM + baseline.FLAGS)
    smd = features.apply(lambda column: balance.wsmd(column.to_numpy(), treated, weights)).abs()
    return {
        "counts": counts,
        "balance": {"max_abs_smd": round(float(smd.max()), 4), "worst": smd.idxmax(),
                    "n_at_or_above_0_10": int(smd.ge(0.10).sum())},
    }


def estimate(m, saved, outcome_models):
    keep = m[f"keep_{baseline.SPEC}"]
    retained = m.loc[keep]
    masks = practice_groups(retained)
    eligible_masks = practice_groups(m)
    old = {row["group"]: row for row in saved["subgroup_midpoint_exploratory"]["baseline_claim_volume"]}
    if len(retained) != saved["n"] or any(mask.sum() != old[label]["n"] for label, mask in masks.items()):
        raise ValueError("Practice groups differ from the saved step 08 results. Rerun step 08 first.")
    for mask in masks.values():
        observed = retained.loc[mask & retained["observed_2024"], "treated"]
        if min(observed.sum(), (~observed).sum()) < 2:
            raise ValueError("Both payment groups need observed outcomes within each practice-size group.")

    print("Refitting the step 08 outcome models on the stored folds ...", flush=True)
    presence_scores, brand_scores = effects.fit_arm_scores(m, outcome_models)
    X = baseline.features(m)
    X[baseline.NUM] = X[baseline.NUM].fillna(X[baseline.NUM].median()).fillna(0)
    results, paired = {}, {}
    for label, mask in masks.items():
        contrasts = group_contrasts(brand_scores, presence_scores, mask.to_numpy())
        midpoint = effects.contrast(*contrasts["midpoint"])
        if abs(midpoint["est"] - old[label]["est"]) > 0.0002:
            raise ValueError(f"The {label} midpoint differs from step 08. Rerun step 08 before comparing.")
        results[label] = {
            "n": int(mask.sum()),
            "brand_share_pp": brand_summary(midpoint, effects.contrast(*contrasts["suppression_lower"]),
                                            effects.contrast(*contrasts["suppression_upper"])),
            "followup_pp": effects.contrast(*contrasts["followup"]),
            **diagnostics(m.loc[eligible_masks[label]], retained.loc[mask], X.loc[retained.loc[mask].index]),
        }
        paired[label] = contrasts

    smaller, larger = paired[SMALL], paired[LARGE]
    gap = brand_summary(
        difference_between_groups(smaller["midpoint"], larger["midpoint"]),
        difference_between_groups(smaller["suppression_lower"], larger["suppression_upper"]),
        difference_between_groups(smaller["suppression_upper"], larger["suppression_lower"]),
    )
    return {"groups": results, "practice_size_gap_pp": gap,
            "followup_gap_pp": difference_between_groups(smaller["followup"], larger["followup"])}


def format_range(bounds):
    return f"{bounds[0]:+.2f} to {bounds[1]:+.2f}"


def format_estimate(result):
    return f"{result['est']:+.2f} ({format_range([result['ci_lo'], result['ci_hi']])})"


def report_text(result):
    gap = result["practice_size_gap_pp"]
    lower, upper = gap["suppression_range"]
    if lower <= 0 <= upper:
        conclusion = "The suppression range includes zero, so the practice-size difference remains suggestive."
    else:
        conclusion = "The direction of the practice-size difference holds across the estimated suppression range."
    lines = [
        "# Practice-size check",
        "",
        "The comparison uses 2022 claim volumes and the same propensity overlap rule and outcome models as step 08. "
        "The reported gap subtracts the larger-practice payment contrast from the smaller-practice payment contrast.",
        "For the lower suppression endpoint, the larger-practice upper contrast is subtracted from the smaller-practice "
        "lower contrast. The opposite endpoints give the upper bound. Confidence intervals use prescriber-level influence scores.",
        "",
        f"The midpoint gap is **{format_estimate(gap['midpoint'])} percentage points** (95% CI in parentheses). "
        f"The estimated suppression range is **{format_range(gap['suppression_range'])} points**. {conclusion}",
        "",
        "![Midpoint estimates and suppression bounds for both practice-size groups and their gap](figures/model/baseline/c08_practice_size.png)",
        "",
        "| 2022 claims | Midpoint (95% CI) | Suppression range | 95% interval around suppression bounds |",
        "|---|---:|---:|---:|",
    ]
    for label, group in result["groups"].items():
        estimates = group["brand_share_pp"]
        lines.append(f"| {label} | {format_estimate(estimates['midpoint'])} | "
                     f"{format_range(estimates['suppression_range'])} | {format_range(estimates['suppression_ci_95'])} |")
    lines.append(f"| Smaller minus larger | {format_estimate(gap['midpoint'])} | "
                 f"{format_range(gap['suppression_range'])} | {format_range(gap['suppression_ci_95'])} |")
    lines += [
        "",
        "## 2024 follow-up, suppression, and balance",
        "",
        "A wide interval spans more than 10 percentage points of brand share.",
        "",
        "| 2022 claims | Payment status | Before trimming | Retained | In 2024 file | Wide bounds among observed | Weighted effective sample size |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, group in result["groups"].items():
        for payment, counts in group["counts"].items():
            lines.append(f"| {label} | {payment} | {counts['eligible_before_trimming']:,} | {counts['eligible']:,} | "
                         f"{counts['observed_pct']:.1f}% | {counts['wide_among_observed_pct']:.1f}% | "
                         f"{counts['effective_sample_size']:,} |")
    lines += ["", "| 2022 claims | Adjusted difference in 2024 presence (95% CI, points) | Largest weighted covariate imbalance (absolute SMD) |",
              "|---|---:|---:|"]
    for label, group in result["groups"].items():
        lines.append(f"| {label} | {format_estimate(group['followup_pp'])} | {group['balance']['max_abs_smd']:.3f} |")
    lines += [
        "",
        "Brand share is averaged among prescribers who would appear under each payment scenario. "
        "Differences in 2024 presence can therefore contribute to the practice-size contrast. "
        "The crossed suppression endpoints account for hidden claims among observed prescribers. "
        "The practice-size analysis uses the same cohort as step 08 and remains exploratory.",
        "",
    ]
    return "\n".join(lines)


def plot_practice_size(result, path):
    rows = {label: group["brand_share_pp"] for label, group in result["groups"].items()}
    rows["Smaller minus larger"] = result["practice_size_gap_pp"]
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    for i, (label, row) in enumerate(rows.items()):
        y = len(rows) - i - 1
        point = row["midpoint"]
        ax.hlines(y, *row["suppression_range"], color=style.MUTED, alpha=0.6, linewidth=6,
                  label="Suppression range" if i == 0 else None)
        ax.errorbar(point["est"], y, xerr=[[point["est"] - point["ci_lo"]], [point["ci_hi"] - point["est"]]],
                    fmt="o", color=style.PAID, capsize=4, label="Midpoint (95% CI)" if i == 0 else None)
    ax.set_yticks(range(len(rows)), list(reversed(rows)))
    ax.axvline(0, color=style.AXIS, linewidth=1)
    ax.set_title("Brand-share contrast by 2022 practice size")
    ax.set_xlabel("Difference in brand-name claim share (percentage points)")
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    start = time.monotonic()
    m = pd.read_parquet(baseline.MODEL)
    saved = json.loads((LOGS / "baseline_causal_dr.json").read_text(encoding="utf-8"))
    result = estimate(m, saved, causal.cross_fit_mu)
    log = LOGS / "baseline_practice_size.json"
    report = PROJECT / "reports" / "baseline_practice_size.md"
    figure = baseline.FIG / "c08_practice_size.png"
    archive_outputs("11_practice_size", log, report, figure)
    figure.parent.mkdir(parents=True, exist_ok=True)
    plot_practice_size(result, figure)
    report.write_text(report_text(result), encoding="utf-8")
    log.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(report_text(result), flush=True)
    print(f"Saved {report.relative_to(PROJECT)} in {time.monotonic() - start:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
