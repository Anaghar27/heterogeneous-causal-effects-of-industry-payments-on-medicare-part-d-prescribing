"""Simple charts for results/, the final report and the deck: one message per chart, plain labels, values written on the bars.

Charts 01-04 describe all 2024 Part D prescribers (data/processed/model_2023_2024.parquet). Charts 05-13 use only the
aggregate numbers in data/logs/ from the revised analysis (scripts 12-20). Output: results/images/*.png.
"""
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import LOGS, PROCESSED, PROJECT  # noqa: E402

OUT = PROJECT / "results" / "images"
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


def descriptive():
    m = pd.read_parquet(PROCESSED / "model_2023_2024.parquet",
                        columns=["specialty", "treated", "pay_group", "x_brand_share_22", "y_brand_share", "x_log1p_drug_cost_per_clm",
                                 "x_log_clms", "x_risk_score", "x22_opioid_rate", "y_share_uninformative"])
    keep = ["Orthopedic Surgery", "Cardiology", "Ophthalmology", "Optometry", "Obstetrics & Gynecology", "Nurse Practitioner",
            "Dentist", "Internal Medicine", "Emergency Medicine", "Student in an Organized Health Care Education/Training Program"]
    short = {"Obstetrics & Gynecology": "OB/GYN", "Student in an Organized Health Care Education/Training Program": "Students / trainees"}
    rate = m[m["specialty"].isin(keep)].groupby("specialty")["treated"].mean().mul(100).sort_values(ascending=False)
    hbar("01_who_gets_paid.png", [short.get(s, s) for s in rate.index], rate.tolist(),
         "Share of prescribers paid in 2023, by specialty", "Selected large specialties; all 2024 Part D prescribers",
         "Prescribers who received any payment (%)", lambda v: f"{v:.0f}%", xlim=(0, 100))

    paid = m[m["treated"].eq(1)]
    order = ["$1-25", "$25-100", "$100-1k", ">$1k"]
    share = paid["pay_group"].astype(str).value_counts(normalize=True).mul(100).reindex(order)
    hbar("02_payment_amounts.png", ["\$1 to \$25", "\$25 to \$100", "\$100 to \$1,000", "Over \$1,000"], share.tolist(),
         "Total 2023 payment per paid prescriber", "Typical (median) prescriber: \$210 a year; 77% received only food and drinks",
         "Paid prescribers (%)", lambda v: f"{v:.0f}%", xlim=(0, 60))

    corr = {"Brand-name share in 2022": "x_brand_share_22", "Drug cost per prescription": "x_log1p_drug_cost_per_clm",
            "Practice size (claims)": "x_log_clms", "Patients' health risk": "x_risk_score", "Opioid prescribing rate": "x22_opioid_rate"}
    inf = m[~m["y_share_uninformative"].astype(bool)]
    r = {k: float(inf[c].corr(inf["y_brand_share"])) for k, c in corr.items()}
    hbar("03_what_goes_with_brand_use.png", list(r), list(r.values()),
         "How strongly each trait is linked to 2024 brand-name share",
         "Correlation: 0 = no link, 1 = perfect link, negative = opposite direction",
         "Correlation with 2024 brand-name share", lambda v: f"{v:+.2f}", xlim=(-0.45, 1.0))

    d = inf.dropna(subset=["x_brand_share_22", "y_brand_share"])
    d = d.assign(g=pd.qcut(d["x_brand_share_22"], 5, labels=False))
    g = d.groupby("g")[["x_brand_share_22", "y_brand_share"]].mean().mul(100)
    labels = [f"Group {i + 1}: {a:.0f}% in 2022" for i, a in enumerate(g["x_brand_share_22"])]
    hbar("04_habits_last.png", labels, g["y_brand_share"].tolist(),
         "Average 2024 brand-name share, by 2022 brand-name share",
         "Prescribers split into five equal groups by their 2022 share", "Average brand-name share in 2024 (%)",
         lambda v: f"{v:.1f}%", xlim=(0, max(g["y_brand_share"]) * 1.25))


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
