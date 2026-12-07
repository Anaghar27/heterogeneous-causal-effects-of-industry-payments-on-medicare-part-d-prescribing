"""Generate the plain-language charts and dataset snapshot in reports/figures/.

Charts 01-04 describe the 2022 study cohort. Charts 05-13 use the analysis and benchmark summaries in data/logs/.
"""
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from shared import causal_cohort as baseline  # noqa: E402
from shared.config import LOGS, PROCESSED, PROJECT  # noqa: E402

OUT = PROJECT / "reports" / "figures"
TEAL, GREY, INK, MUTED = "#0F6E78", "#A3ABB4", "#1F2A37", "#6B7280"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": "#C9CED4", "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def log(name):
    return json.loads((LOGS / f"{name}.json").read_text())


def titles(fig, title, subtitle):
    """Title and subtitle at the top left of the figure, a fixed distance apart whatever the figure height."""
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.22 / h, title, fontsize=15, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.02, 1 - 0.55 / h, subtitle, fontsize=11, color=MUTED, ha="left", va="top")
    return 1 - 0.85 / h


def hbar(file, labels, values, title, subtitle, xlabel, fmt, colors=None, lines=None, ranges=None, xlim=None, note=None, h=None):
    """Horizontal bars, largest first, value written at the end of each bar."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(9, h or max(2.6, 0.48 * n + 1.6)))
    y = np.arange(n)[::-1]
    cols = colors or [TEAL] * n
    ax.barh(y, values, color=cols, height=0.62)
    if ranges:
        for yi, (lo, hi) in zip(y, ranges):
            if lo is not None:
                ax.plot([lo, hi], [yi, yi], color=INK, lw=1.6, solid_capstyle="butt")
                ax.plot([lo, lo], [yi - 0.12, yi + 0.12], color=INK, lw=1.6)
                ax.plot([hi, hi], [yi - 0.12, yi + 0.12], color=INK, lw=1.6)
    span = (xlim[1] - xlim[0]) if xlim else max(abs(v) for v in values)
    for yi, v, r in zip(y, values, ranges or [None] * n):
        end = max(v, r[1]) if (r and r[0] is not None and v >= 0) else (min(v, r[0]) if (r and r[0] is not None) else v)
        ax.text(end + (0.015 * span if v >= 0 else -0.015 * span), yi, fmt(v), va="center", ha="left" if v >= 0 else "right",
                color=INK, fontsize=12, fontweight="bold")
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    if xlim:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(min(0, min(values) * 1.25), max(values) * 1.22)
    if min(values) < 0 or (xlim and xlim[0] < 0):
        ax.axvline(0, color=INK, lw=1)
    for x, text in (lines or []):
        ax.axvline(x, color=INK, lw=1.2, ls="--")
        ax.text(x, n - 0.35, f" {text}", color=INK, fontsize=10.5, va="bottom")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6))
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color="#ECEEF0")
    ax.set_axisbelow(True)
    top = titles(fig, title, subtitle)
    if note:
        fig.text(0.02, 0.005, note, fontsize=9.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04 if note else 0, 1, top))
    fig.savefig(OUT / file, dpi=170)
    plt.close(fig)


def plot_dataset_snapshot(m, n_columns):
    """Summarize selected modeling fields using cohort-level statistics."""
    observed = m["observed_2024"]
    outcome = baseline.OUTCOMES["mid"]
    rows = [
        ("NPI", "Identifier", f"{m['NPI'].nunique():,} unique prescribers"),
        ("x_log_clms", "2022 predictor", f"Median {np.exp(m['x_log_clms']).median():,.0f} claims"),
        ("x_brand_share_22", "2022 predictor", f"Median brand-name share {m['x_brand_share_22'].median():.1%}"),
        ("treated", "2023 exposure", f"{m['treated'].sum():,} paid ({m['treated'].mean():.1%})"),
        ("observed_2024", "2024 follow-up", f"{observed.sum():,} present, {(~observed).sum():,} absent"),
        (outcome, "2024 outcome", f"Mean midpoint {m.loc[observed, outcome].mean():.1%} among those present"),
        ("wide_bounds_2024", "2024 outcome flag",
         f"{m['wide_bounds_2024'].sum():,} observed rows had bounds wider than {100 * baseline.WIDE_BOUND:g} pp"),
        ("keep_baseline", "Overlap", f"{m['keep_baseline'].sum():,} retained ({m['keep_baseline'].mean():.1%})"),
    ]

    fig = plt.figure(figsize=(9, 4.5))
    top = titles(fig, "Final Medicare Part D modeling table",
                 f"{len(m):,} prescribers | {n_columns} columns | Selected fields shown")
    ax = fig.add_axes((0.02, 0.10, 0.96, top - 0.10))
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=["Field", "Role", "Summary"], cellLoc="left", colLoc="left",
                     colWidths=[0.27, 0.21, 0.52], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#EEF2F6" if row % 2 == 0 else "white")
            cell.set_text_props(color=INK, family="DejaVu Sans Mono" if column == 0 else "DejaVu Sans")
    fig.text(0.02, 0.045, f"Source file {baseline.MODEL.name}  |  pp = percentage points", fontsize=9, color=MUTED)
    fig.savefig(OUT / "t01_final_table_snapshot.png", dpi=320)
    plt.close(fig)


def descriptive():
    outcome = baseline.OUTCOMES["mid"]
    corr = {"Brand-name share in 2022": "x_brand_share_22", "Drug cost per prescription": "x_log1p_drug_cost_per_clm",
            "Practice size (claims)": "x_log_clms", "Patients' health risk": "x_risk_score", "Opioid prescribing rate": "x22_opioid_rate"}
    columns = ["NPI", "specialty", "treated", "observed_2024", "wide_bounds_2024", "keep_baseline", outcome, *corr.values()]
    with pq.ParquetFile(baseline.MODEL) as parquet:
        m = parquet.read(columns=columns).to_pandas()
        n_columns = parquet.metadata.num_columns

    payments = pd.read_parquet(PROCESSED / "payments_by_npi_2023.parquet",
                               columns=["NPI", "total_payment_usd", "payment_count", "food_bev_count"])
    m = m.merge(payments, on="NPI", how="left", validate="one_to_one")
    if not m["total_payment_usd"].fillna(0).gt(0).equals(m["treated"]):
        raise ValueError("2023 payment totals disagree with the study cohort. Run scripts/03_propensity.py again.")

    plot_dataset_snapshot(m, n_columns)

    keep = ["Orthopedic Surgery", "Cardiology", "Ophthalmology", "Optometry", "Obstetrics & Gynecology", "Nurse Practitioner",
            "Dentist", "Internal Medicine", "Emergency Medicine", "Student in an Organized Health Care Education/Training Program"]
    short = {"Obstetrics & Gynecology": "OB/GYN", "Student in an Organized Health Care Education/Training Program": "Students / trainees"}
    rate = m[m["specialty"].isin(keep)].groupby("specialty")["treated"].mean().mul(100).sort_values(ascending=False)
    hbar("01_who_gets_paid.png", [short.get(s, s) for s in rate.index], rate.tolist(),
         "Share of prescribers paid in 2023, by specialty", "Selected specialties in the 2022 study cohort",
         "Prescribers who received any payment (%)", lambda v: f"{v:.0f}%", xlim=(0, 100))

    paid = m.loc[m["treated"]]
    amount = paid["total_payment_usd"]
    food_only = paid["food_bev_count"].eq(paid["payment_count"]).mean()
    bins = pd.cut(amount, [0, 25, 100, 1000, np.inf])
    share = bins.value_counts(normalize=True, sort=False).mul(100)
    labels = [r"Up to \$25", r"Over \$25 to \$100", r"Over \$100 to \$1,000", r"Over \$1,000"]
    hbar("02_payment_amounts.png", labels, share.tolist(), "Total 2023 payments per paid prescriber",
         rf"Median \${amount.median():,.0f} for the year. {food_only:.0%} received only food and drinks.",
         "Paid prescribers in the study cohort (%)", lambda v: f"{v:.0f}%", xlim=(0, 60))

    observed = m.loc[m["observed_2024"]]
    r = {label: float(observed[column].corr(observed[outcome])) for label, column in corr.items()}
    hbar("03_what_goes_with_brand_use.png", list(r), list(r.values()),
         "How strongly each trait is linked to 2024 brand-name share",
         "Study cohort members observed in 2024. Midpoints used for hidden claim counts.",
         "Correlation with 2024 brand-name share", lambda v: f"{v:+.2f}", xlim=(-0.45, 1.0))

    d = observed.dropna(subset=["x_brand_share_22", outcome])
    groups = pd.qcut(d["x_brand_share_22"], 5, duplicates="drop")
    g = d.groupby(groups, observed=True)[["x_brand_share_22", outcome]].mean().mul(100)
    labels = [f"Group {i + 1}: {a:.0f}% in 2022" for i, a in enumerate(g["x_brand_share_22"])]
    hbar("04_habits_last.png", labels, g[outcome].tolist(),
         "Average 2024 brand-name share, by 2022 brand-name share",
         "Study cohort members observed in 2024, grouped by 2022 brand-name share", "Average brand-name share in 2024 (%)",
         lambda v: f"{v:.1f}%", xlim=(0, g[outcome].max() * 1.25))


def revised():
    pr = log("baseline_propensity")["baseline"]
    mid = pr["pct_ps_0.1_0.9"]
    trimmed = pr["pct_trimmed_crump"]
    hbar("05_propensity_calibration.png", ["Good match (chance of payment 10% to 90%)", "Kept, chance near 0% or 100%",
                                           "Removed: no comparable prescriber"],
         [mid, 100 - mid - trimmed, trimmed], "How many prescribers have a comparable match",
         "Share of the 672,895 prescribers with no 2022 payment", "Prescribers (%)", lambda v: f"{v:.0f}%",
         colors=[TEAL, TEAL, GREY], xlim=(0, 100))

    bal = log("baseline_balance")["baseline"]["summary"]
    hbar("06_balance_after_weighting.png", ["Before weighting", "After weighting"],
         [bal["unweighted"]["max_abs_smd"], bal["IPW (trimmed)"]["max_abs_smd"]],
         "Largest difference between paid and unpaid prescribers, across 82 traits",
         f"Traits above the limit: {bal['unweighted']['n_above_0.1']} before weighting, {bal['IPW (trimmed)']['n_above_0.1']} after",
         "Difference in standard deviations (standardized mean difference)", lambda v: f"{v:.3f}",
         colors=[GREY, TEAL], lines=[(0.1, "acceptable limit (0.1)")], xlim=(0, 0.22), h=3.4)

    names = {"naive": "Simple comparison", "IPW": "Weighting only (IPW)", "DR-learner": "DR-learner (our main method)",
             "causal forest": "Causal forest (our check)"}
    ih = {r["estimator"]: r for r in log("ihdp_benchmark")["summary"]}
    order = ["naive", "IPW", "DR-learner", "causal forest"]
    hbar("07_benchmark_ihdp.png", [names[k] for k in order], [ih[k]["pehe_out"] for k in order],
         "IHDP test: error in each child's estimated effect", "Lower is better; true effects are known; average of 10 runs",
         "Error in individual effects (√PEHE, outcome units)", lambda v: f"{v:.2f}",
         colors=[GREY, GREY, TEAL, GREY], xlim=(0, 5))
    tw = {r["estimator"]: r for r in log("twins_benchmark")["summary"]}
    hbar("08_benchmark_twins.png", [names[k] for k in order], [100 * tw[k]["ate_error"] for k in order],
         "Twins test: error in the estimated average effect", "True effect: 2.5 fewer deaths per 100 heavier twins; lower is better; 10 runs",
         "Error in the average effect (deaths per 100 births)", lambda v: f"{v:.2f}",
         colors=[GREY, GREY, TEAL, GREY], xlim=(0, 1.0))

    dr = log("baseline_causal_dr")["brand_share_among_observed_pp"]
    cf = log("baseline_causal_forest")
    hbar("09_main_result.png", ["Simple difference (unfair)", "After making groups comparable (main result)", "Second method (causal forest)"],
         [dr["unadjusted_midpoint"], dr["midpoint"]["est"], cf["ate"]],
         "Effect of a first payment on 2024 brand-name share",
         "Main result: 10.19% unpaid vs 10.68% paid; black line = likely range (95%)",
         "Change in brand-name share (percentage points)", lambda v: f"{v:+.2f}",
         colors=[GREY, TEAL, GREY], ranges=[(None, None), (dr["midpoint"]["ci_lo"], dr["midpoint"]["ci_hi"]), (None, None)],
         xlim=(0, 1.0))

    subgroups = log("baseline_causal_dr")["subgroup_midpoint_exploratory"]
    spec = subgroups["specialty"]
    show = {"Optometry": "Optometry", "Ophthalmology": "Ophthalmology", "Psychiatry & Neurology": "Psychiatry & Neurology",
            "Internal Medicine": "Internal Medicine", "Nurse Practitioner": "Nurse Practitioner", "Hospitalist": "Hospitalist",
            "Psychiatry": "Psychiatry", "Physician Assistant": "Physician Assistant", "Family Practice": "Family Practice",
            "Student in an Organized Health Care Education/Training Program": "Students / trainees", "Dentist": "Dentist",
            "Emergency Medicine": "Emergency Medicine", "Obstetrics & Gynecology": "OB/GYN"}
    rows = sorted([r for r in spec if r["group"] in show], key=lambda r: -r["est"])
    hbar("10_effect_by_specialty.png", [show[r["group"]] for r in rows], [r["est"] for r in rows],
         "Effect of a first payment, by specialty", "Teal = clearly above zero; grey = could be zero (likely range includes 0)",
         "Change in brand-name share (percentage points)", lambda v: f"{v:+.2f}",
         colors=[TEAL if r["ci_lo"] > 0 else GREY for r in rows], xlim=(-0.6, 1.45))

    vol = {r["group"]: r["est"] for r in subgroups["baseline_claim_volume"]}
    vals = [vol["Fewer than 50"], next(v for k, v in vol.items() if k.startswith("50")), vol["500 or more"]]
    hbar("11_effect_by_practice_size.png", ["Fewer than 50 prescriptions", "50 to 499", "500 or more"], vals[:3],
         "Effect of a first payment, by 2022 practice size", "Practice size = Medicare prescriptions written in 2022",
         "Change in brand-name share (percentage points)", lambda v: f"{v:+.2f}", xlim=(0, 1.0))

    shap = log("baseline_explainability")["shap"]["mean_abs_points"]
    plain = {"specialty": "Specialty", "2022 brand share (%)": "Brand-name share in 2022", "patient risk score": "Patients' health risk",
             "2022 cost per claim ($)": "Drug cost per prescription", "2022 claim count": "Practice size (claims)",
             "patient mean age": "Patients' average age"}
    top = [(plain[k], v) for k, v in shap.items() if k in plain]
    hbar("12_what_drives_the_effect.png", [k for k, _ in top], [v for _, v in top],
         "Which traits change the size of the effect most",
         "Average amount each trait moves a prescriber's predicted effect up or down",
         "Average contribution (percentage points)", lambda v: f"{v:.2f}", xlim=(0, 0.38))

    fig, ax = plt.subplots(figsize=(9, 3.4))
    rows = [("No hidden factor (main result)", 0.434, 0.550, 0.492, TEAL),
            ("Hidden factor as strong as\npast prescribing", 0.074, 0.911, None, TEAL),
            ("Hidden factor as strong as\nspecialty", -0.607, 1.593, None, GREY)]
    for i, (lab, lo, hi, pt, c) in enumerate(rows[::-1]):
        ax.barh(i, hi - lo, left=lo, color=c, height=0.5)
        ax.text(hi + 0.04, i, f"{lo:+.2f} to {hi:+.2f}", va="center", fontsize=12, fontweight="bold", color=INK)
    ax.axvline(0, color=INK, lw=1.2)
    ax.text(0, 2.45, " no effect", fontsize=10.5, color=INK, va="bottom")
    ax.set_yticks(range(3), [r[0] for r in rows[::-1]])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.9, 2.6)
    ax.set_xlabel("Possible effect on brand-name share (percentage points)")
    top = titles(fig, "Possible effect if an unmeasured factor were missing from the analysis",
                 "Teal = stays above zero; grey = could be zero")
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT / "13_sensitivity_hidden_confounding.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    descriptive()
    revised()
    print("wrote", OUT)
