"""Step 19: plain-language report figures (what drives brand-name prescribing, who gets paid, results).

Writes reports/final_figures/F*.png and figure_data.json (aggregates only), then a .done marker.
Every number is read from the modeling table, the propensity scores, the per-doctor effects and the logs.
"""
import importlib
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, PercentFormatter  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

from config import LOGS, PROCESSED, PROJECT  # noqa: E402

eda = importlib.import_module("08_eda")
prop = importlib.import_module("12_propensity")
OUT = PROJECT / "reports" / "final_figures"
DONE = OUT / ".done"

NAVY, TEAL, ORANGE, GREY, LIGHT, INK, MUTED = "#1C2B45", "#0F6E78", "#E8743B", "#A3ABB4", "#E9EEF2", "#1C2B45", "#5B6573"
PAID, UNPAID = TEAL, GREY
plt.rcParams.update({
    "font.family": ["Calibri", "Segoe UI", "DejaVu Sans"], "font.size": 12, "axes.titlesize": 15,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": "#C9D0D6", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": LIGHT, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
})
PLAIN = {
    "x_log_clms": "Practice size", "x_log_benes": "Number of patients", "x_log1p_drug_cost_per_clm": "Cost per prescription",
    "x_bene_age": "Patients' age", "x_risk_score": "Patients' health risk", "x_brand_share_22": "Brand-name use in 2022",
    "x22_share_female": "Share of female patients", "x22_share_dual": "Share of low-income patients",
    "x22_share_under65": "Share of patients under 65", "x22_opioid_rate": "Opioid prescribing",
    "new_in_2024": "New doctor in 2024", "specialty": "Specialty", "region": "Region", "ruca_group": "Rural or urban",
    "x_benes_suppressed": "Patient count hidden", "x22_share_female_missing": "Female share hidden",
    "x22_share_dual_missing": "Low-income share hidden", "x22_share_under65_missing": "Under-65 share hidden",
    "x22_opioid_rate_missing": "Opioid rate hidden",
    "log total claims": "Practice size", "log beneficiaries": "Number of patients", "log cost per claim": "Cost per prescription",
    "patient mean age": "Patients' age", "patient risk score": "Patients' health risk", "brand share 2022": "Brand-name use in 2022",
    "share female patients": "Share of female patients", "share dual-eligible": "Share of low-income patients",
    "share under 65": "Share of patients under 65", "opioid prescribing rate": "Opioid prescribing",
    "rural/small town": "Rural or small town",
}
SPEC = {"Student in an Organized Health Care Education/Training Program": "Student / trainee", "Student / trainee": "Student / trainee",
        "Obstetrics & Gynecology": "OB/GYN"}
stats = {}


def plain(s):
    s = PLAIN.get(s, s)
    if s.startswith("specialty: "):
        s = SPEC.get(s[11:], s[11:])
    if s.startswith("region: "):
        s = f"{s[8:]} (region)"
    return SPEC.get(s, s)


def save(fig, name, note=None):
    if note:
        fig.text(0.01, -0.01, note, fontsize=10, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("  saved", name, flush=True)


def title(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontsize=16, fontweight="bold", color=INK)


def binned(d, x, y, q=10):
    d = d[[x, y, "treated"]].dropna().copy()
    d["bin"] = pd.qcut(d[x], q, labels=False, duplicates="drop")
    g = d.groupby(["treated", "bin"]).agg(x=(x, "median"), y=(y, "mean"), sd=(y, "std"), n=(y, "size")).reset_index()
    g["ci"] = 1.96 * g["sd"] / np.sqrt(g["n"])
    return g


def two_lines(ax, g, scale=100):
    for flag, col, lab in ((False, UNPAID, "Not paid in 2023"), (True, PAID, "Paid in 2023")):
        s = g[g["treated"] == flag]
        ax.fill_between(s["x"], (s["y"] - s["ci"]) * scale, (s["y"] + s["ci"]) * scale, color=col, alpha=0.18, lw=0)
        ax.plot(s["x"], s["y"] * scale, color=col, lw=2.6, marker="o", ms=5, label=lab)


def range_bars(ax, labels, est, lo, hi, colors, xlabel, pad):
    """horizontal dot + line for each estimate (the line is the likely range)."""
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color="#C9D0D6", lw=1.2)
    for yi, e, l, h, c in zip(y, est, lo, hi, colors):
        if not np.isnan(l):
            ax.plot([l, h], [yi, yi], color=c, lw=3, solid_capstyle="round", alpha=0.6)
        ax.plot(e, yi, "o", color=c, ms=10, mec="white", mew=1.5, zorder=3)
        ax.text((e if np.isnan(h) else h) + pad, yi, f"{e:+.2f}", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    DONE.unlink(missing_ok=True)
    L = lambda n: json.loads((LOGS / n).read_text())  # noqa: E731
    P, B, IH, DR, CF, LOW = L("propensity.json"), L("balance.json"), L("ihdp_benchmark.json"), L("causal_dr.json"), \
        L("causal_forest.json"), L("low_payment_check.json")
    m = pd.read_parquet(PROCESSED / "model_2023_2024.parquet")
    ps = pd.read_parquet(PROCESSED / "propensity_2023_2024.parquet")
    cate = pd.read_parquet(PROCESSED / "cate_incident.parquet")
    inf = m[~m["y_share_uninformative"]].copy()
    stats.update(n_cohort=len(m), n_informative=len(inf), pct_paid=round(100 * m["treated"].mean(), 1))
    pct_axis = PercentFormatter(100, decimals=0)

    # ---------------- A. What goes with brand-name prescribing ----------------
    print("A", flush=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5))
    panels = [("x_log_clms", "Practice size (prescriptions in 2022)", lambda v: f"{np.exp(v):,.0f}"),
              ("x_risk_score", "Patients' health risk (1 = average)", None),
              ("x_bene_age", "Patients' average age", None),
              ("x22_share_dual", "Share of low-income patients", "pct")]
    corr = {}
    for ax, (col, lab, fmt) in zip(axes.flat, panels):
        two_lines(ax, binned(inf, col, "y_brand_share"))
        ax.set_xlabel(lab)
        ax.yaxis.set_major_formatter(pct_axis)
        if fmt == "pct":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        elif fmt:
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _, fn=fmt: fn(v)))  # bind now: fmt changes in the loop
        corr[col] = round(float(inf[[col, "y_brand_share"]].corr().iloc[0, 1]), 3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Brand-name share, 2024")
    axes[0, 0].legend(loc="upper left")
    title(fig, "Bigger practices, sicker and older patients go with more brand-name prescribing")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "F01_what_goes_with_brand_use", "Doctors split into 10 equal groups by each trait. Line = average brand-name share; shading = likely range.")
    stats["feature_corr"] = corr

    d = inf.dropna(subset=["x_brand_share_22"])
    g = binned(d, "x_brand_share_22", "y_brand_share", q=20)
    r_p = float(d[["x_brand_share_22", "y_brand_share"]].corr().iloc[0, 1])
    stats["persistence_r"] = round(r_p, 3)
    g["x"] = g["x"] * 100
    fig, ax = plt.subplots(figsize=(8.5, 6.3))
    ax.plot([0, 50], [0, 50], ls="--", color=GREY, lw=1.3)
    ax.text(31, 36, "same as in 2022", color=MUTED, fontsize=11, rotation=37)
    two_lines(ax, g)
    ax.set(xlim=(0, 50), ylim=(0, 50))
    ax.xaxis.set_major_formatter(pct_axis)
    ax.yaxis.set_major_formatter(pct_axis)
    ax.set_xlabel("Brand-name share in 2022 (before any payment)")
    ax.set_ylabel("Brand-name share in 2024")
    ax.legend(loc="upper left")
    ax.set_title("Doctors who used brand names a lot in 2022 still did in 2024")
    save(fig, "F02_habits_last", "Doctors split into 20 equal groups by their 2022 brand-name share.")

    top = inf["specialty"].value_counts().head(15).index
    s = inf[inf["specialty"].isin(top)].groupby(["specialty", "treated"])["y_brand_share"].mean().unstack() * 100
    s.columns = ["unpaid", "paid"]
    s = s.sort_values("unpaid")
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    y = np.arange(len(s))
    ax.barh(y + 0.2, s["unpaid"], 0.38, color=UNPAID, label="Not paid")
    ax.barh(y - 0.2, s["paid"], 0.38, color=PAID, label="Paid")
    ax.set_yticks(y, [SPEC.get(i, i) for i in s.index])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(pct_axis)
    ax.set_xlabel("Brand-name share, 2024")
    ax.legend(loc="lower right")
    n_hi = int((s["paid"] > s["unpaid"]).sum())
    ax.set_title(f"Brand-name use differs a lot by specialty; paid doctors are higher in {n_hi} of {len(s)}")
    save(fig, "F03_brand_use_by_specialty", "15 largest specialties. Simple averages, before any adjustment.")
    stats["spec_brand"] = s.round(2).reset_index().to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for ax, col, order, lab in ((axes[0], "region", ["Northeast", "Midwest", "South", "West"], "Region"),
                                (axes[1], "ruca_group", ["metro", "micropolitan", "small_town", "rural"], "Area type")):
        t = inf[inf[col].isin(order)].groupby([col, "treated"])["y_brand_share"].mean().unstack().reindex(order) * 100
        x = np.arange(len(order))
        ax.bar(x - 0.2, t[False], 0.38, color=UNPAID, label="Not paid")
        ax.bar(x + 0.2, t[True], 0.38, color=PAID, label="Paid")
        for xi, (u, p) in enumerate(zip(t[False], t[True])):
            ax.text(xi - 0.2, u + 0.2, f"{u:.1f}%", ha="center", fontsize=10, color=MUTED)
            ax.text(xi + 0.2, p + 0.2, f"{p:.1f}%", ha="center", fontsize=10, color=INK)
        ax.set_xticks(x, ["City" if o == "metro" else o.replace("_", " ").capitalize() for o in order])
        ax.set_xlabel(lab)
        ax.yaxis.set_major_formatter(pct_axis)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Brand-name share, 2024")
    axes[0].legend(loc="upper right")
    title(fig, "Where a doctor works makes little difference")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F04_brand_use_by_location", "Simple averages, before any adjustment.")

    feats = eda.NUM
    cr = inf[feats + ["y_brand_share"]].corr()["y_brand_share"].drop("y_brand_share").sort_values()
    stats["corr_target"] = cr.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh([plain(i) for i in cr.index], cr.values, color=[ORANGE if abs(v) == cr.abs().max() else (TEAL if v > 0 else GREY) for v in cr.values], height=0.62)
    for i, v in enumerate(cr.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10.5, color=INK)
    ax.axvline(0, color="#C9D0D6")
    ax.set_xlim(-0.45, 0.95)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("How closely each trait moves with 2024 brand-name share (correlation, -1 to +1)")
    ax.set_title("Past brand-name use and cost per prescription move most with brand-name share")
    save(fig, "F05_traits_linked_to_brand_use", "Positive = higher trait, higher brand-name share. Measured in 2022.")

    print("  prediction model", flush=True)
    X = prop.design(inf)[eda.NUM + eda.FLAGS + eda.CAT].copy()
    for cc in eda.CAT:
        X[cc] = X[cc].astype("category")
    yv = 100 * inf["y_brand_share"].to_numpy()
    idx = np.random.default_rng(0).permutation(len(X))
    tr, te = idx[:300_000], idx[300_000:360_000]
    gbr = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
                                        categorical_features="from_dtype", random_state=0).fit(X.iloc[tr], yv[tr])
    r2 = gbr.score(X.iloc[te], yv[te])
    pi = permutation_importance(gbr, X.iloc[te], yv[te], n_repeats=3, random_state=0, n_jobs=1)
    imp = pd.Series(pi.importances_mean, index=[plain(cc) for cc in X.columns]).sort_values().tail(10)
    stats.update(outcome_r2=round(float(r2), 3), outcome_importance=imp.round(3).to_dict())
    fig, ax = plt.subplots(figsize=(9.5, 6))
    ax.barh(imp.index, imp.values, color=[ORANGE if v == imp.max() else TEAL for v in imp.values], height=0.62)
    for i, v in enumerate(imp.values):
        ax.text(v, i, f"  {v:.2f}", va="center", fontsize=10.5, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("How much worse the prediction gets without this trait")
    ax.set_title("What best predicts brand-name prescribing: what the doctor did before")
    save(fig, "F06_best_predictors", f"A prediction model using 2022 traits only explains {r2:.0%} of the differences between doctors.")

    # ---------------- B. Who gets paid ----------------
    print("B", flush=True)
    paid = m.loc[m["treated"], "pay_usd"]
    stats.update(pay_median=round(float(paid.median())), food_only=round(100 * float(m.loc[m["treated"], "pay_food_only"].mean()), 1))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    ax.hist(paid.clip(1, 1e6), bins=np.logspace(0, 6, 61), color=TEAL)
    ax.set_xscale("log")
    ax.axvline(paid.median(), color=ORANGE, lw=2.2)
    ax.text(paid.median() * 1.15, ax.get_ylim()[1] * 0.92, f"half got less than ${paid.median():,.0f}", color=ORANGE, fontsize=11)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
    ax.set_xlabel("Total paid to each doctor in 2023")
    ax.set_ylabel("Number of doctors")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    usd = m.loc[m["treated"], [cc for cc in m.columns if cc.startswith("usd_")]].sum().sort_values() / 1e6
    usd.index = [i.replace("usd_", "").capitalize() for i in usd.index]
    top3 = usd.nlargest(3).index
    ax.barh(usd.index, usd.values, color=[TEAL if i in top3 else GREY for i in usd.index], height=0.6)
    for i, v in enumerate(usd.values):
        ax.text(v, i, f"  ${v:,.0f}M", va="center", fontsize=10.5, color=INK)
    ax.set_xlim(0, usd.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Total dollars by type of payment")
    stats["pay_types"] = usd.round(1).to_dict()
    title(fig, f"Most payments are small, like meals ({stats['food_only']:.0f}% got food only); a few large ones carry the money")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F07_how_much_doctors_are_paid")

    sp = m.groupby("specialty").agg(n=("NPI", "size"), paid=("treated", "mean")).sort_values("n", ascending=False).head(20).sort_values("paid")
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    ax.barh([SPEC.get(i, i) for i in sp.index], sp["paid"] * 100,
            color=[ORANGE if v in (sp["paid"].max(), sp["paid"].min()) else TEAL for v in sp["paid"]], height=0.62)
    for i, v in enumerate(sp["paid"] * 100):
        ax.text(v, i, f"  {v:.0f}%", va="center", fontsize=10.5, color=INK)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(pct_axis)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Share of doctors paid in 2023")
    ax.set_title(f"How often doctors get paid depends on specialty: {sp['paid'].min():.0%} to {sp['paid'].max():.0%}")
    save(fig, "F08_who_gets_paid", "20 largest specialties.")

    inc = ps["in_incident"].to_numpy()
    t, e = ps.loc[inc, "treated"].to_numpy(), ps.loc[inc, "ps_incident"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    b = np.linspace(0, 1, 41)
    ax.hist(e[~t], bins=b, density=True, color=UNPAID, alpha=0.7, label="Never paid")
    ax.hist(e[t], bins=b, density=True, color=PAID, alpha=0.7, label="Paid for the first time")
    mid = 100 * float(((e > 0.1) & (e < 0.9)).mean())
    ax.set_xlabel("Estimated chance of being paid")
    ax.set_ylabel("Share of doctors")
    ax.set_yticks([])
    ax.legend(loc="upper right")
    ax.set_title("The two groups overlap: there is a fair match for almost everyone", fontsize=12.5)
    ax = axes[1]
    cal = pd.DataFrame({"t": t, "e": e, "q": pd.qcut(e, 10, labels=False)}).groupby("q").agg(pred=("e", "mean"), obs=("t", "mean"))
    ax.plot([0, 0.55], [0, 0.55], ls="--", color=GREY)
    ax.text(0.36, 0.42, "perfect", color=MUTED, rotation=40, fontsize=10.5)
    ax.plot(cal["pred"], cal["obs"], "o-", color=TEAL, ms=8, lw=2.2)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Predicted chance of being paid")
    ax.set_ylabel("Share actually paid")
    ax.set_title("The predicted chances are accurate", fontsize=12.5)
    stats.update(overlap_mid=round(mid, 1), ece=P["incident"]["metrics"][P["incident"]["primary"]]["ece"],
                 auc=P["incident"]["metrics"][P["incident"]["primary"]]["auc"])
    title(fig, "Making a fair comparison: paid and unpaid doctors can be matched up")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F09_fair_comparison", f"Doctors paid for the first time in 2023 vs doctors never paid. {mid:.0f}% have a predicted chance between 10% and 90%.")

    Xd = prop.design(m).loc[inc].reset_index(drop=True)
    mi = m.loc[inc].reset_index(drop=True)
    w, keep = ps.loc[inc, "w_ate_incident"].to_numpy(), ps.loc[inc, "keep_incident"].to_numpy()

    def gap(x, tt, ww):
        m1, m0 = np.average(x[tt], weights=ww[tt]), np.average(x[~tt], weights=ww[~tt])
        sd = np.sqrt((x[tt].var() + x[~tt].var()) / 2)
        return (m1 - m0) / sd if sd else 0.0
    covs = {plain(cc): Xd[cc].to_numpy(float) for cc in eda.NUM + ["new_in_2024"]}
    for s_ in mi["specialty"].value_counts().head(6).index:
        covs[SPEC.get(s_, s_)] = (mi["specialty"] == s_).to_numpy(float)
    rows = sorted(((k, gap(x, t, np.ones(len(t))), gap(x[keep], t[keep], w[keep])) for k, x in covs.items()), key=lambda r: abs(r[1]))
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    y = np.arange(len(rows))
    ax.axvspan(-0.1, 0.1, color=LIGHT)
    ax.text(0.105, len(rows) - 0.6, "close enough", color=MUTED, fontsize=10)
    ax.axvline(0, color="#C9D0D6")
    for yi, (k, bf, af) in zip(y, rows):
        ax.plot([bf, af], [yi, yi], color="#D5DBE0", lw=2)
    ax.plot([r[1] for r in rows], y, "o", color=GREY, ms=9, mec="white", label="Before balancing")
    ax.plot([r[2] for r in rows], y, "o", color=TEAL, ms=9, mec="white", label="After balancing")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference between paid and unpaid doctors (0 = no difference)")
    ax.legend(loc="lower right")
    ax.set_title("After balancing, paid and unpaid doctors look alike on every trait")
    save(fig, "F10_groups_look_alike", f"Differences in standard units; all {B['incident']['n_covariates']} traits checked, 17 shown.")

    # ---------------- C. Results ----------------
    print("C", flush=True)
    ih = pd.DataFrame(IH["summary"]).set_index("estimator").loc[["naive", "IPW", "DR-learner", "causal forest"]]
    names = ["Simple comparison", "Weighting only", "Main method (DR-learner)", "Check method (causal forest)"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    for ax, col, lab in ((axes[0], "ate_error", "Error in the overall answer"), (axes[1], "pehe_out", "Error in each person's answer")):
        best = ih[col].idxmin()
        vals = ih[col].to_numpy()[::-1]
        ax.barh(names[::-1], vals, color=[ORANGE if n == best else TEAL for n in ih.index[::-1]], height=0.58)
        for i, v in enumerate(vals):
            ax.text(v, i, f"  {v:.2f}", va="center", fontsize=10.5, color=INK)
        ax.set_xlim(0, ih[col].max() * 1.3)
        ax.grid(axis="y", visible=False)
        ax.set_title(lab, fontsize=12.5)
    axes[1].set_yticks([])
    title(fig, "Test on practice data where the right answer is known: our main method makes the smallest error per person")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "F11_method_test", "IHDP benchmark: 747 children, 10 versions. Lower is better. Orange = best.")
    stats["ihdp"] = ih.round(3).reset_index().to_dict(orient="records")

    R = DR["incident"]
    x_new = cate.merge(m[["NPI", "new_in_2024"]], on="NPI")

    def ci(v):
        mu, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
        return mu, mu - 1.96 * se, mu + 1.96 * se
    base, new = ci(x_new.loc[x_new["keep"] & ~x_new["new_in_2024"], "phi"]), ci(x_new.loc[x_new["keep"] & x_new["new_in_2024"], "phi"])
    est = [("Simple comparison (not fair)", R["naive_mid"], np.nan, np.nan, GREY),
           ("Main answer (fair comparison)", R["ate_mid"]["est"], R["ate_mid"]["ci_lo"], R["ate_mid"]["ci_hi"], ORANGE),
           ("Main answer, lowest guess for hidden counts", R["ate_lo"]["est"], R["ate_lo"]["ci_lo"], R["ate_lo"]["ci_hi"], TEAL),
           ("Main answer, highest guess for hidden counts", R["ate_hi"]["est"], R["ate_hi"]["ci_lo"], R["ate_hi"]["ci_hi"], TEAL),
           ("Effect on the doctors who were paid", R["att_mid"]["est"], R["att_mid"]["ci_lo"], R["att_mid"]["ci_hi"], TEAL),
           ("Second method (causal forest)", CF["ate"], np.nan, np.nan, TEAL),
           ("Doctors with 2022 data", base[0], base[1], base[2], TEAL),
           ("Doctors new in 2024 (no earlier data)", new[0], new[1], new[2], GREY)]
    stats["effects"] = [{"label": a, "est": round(b_, 3), "lo": None if np.isnan(c_) else round(c_, 3),
                         "hi": None if np.isnan(d_) else round(d_, 3)} for a, b_, c_, d_, _ in est]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.set_xlim(-0.5, 1.5)
    range_bars(ax, [r[0] for r in est], [r[1] for r in est], [r[2] for r in est], [r[3] for r in est], [r[4] for r in est],
               "Increase in brand-name share (percentage points). Line = likely range.", 0.04)
    share = 100 * (1 - R["ate_mid"]["est"] / R["naive_mid"])
    ax.set_title(f"A first payment raises brand-name prescribing by about {R['ate_mid']['est']:.2f} points")
    save(fig, "F12_main_result", f"The simple comparison ({R['naive_mid']:.2f}) is unfair: {share:.0f}% of it is due to who gets paid. {R['n_trimmed_sample']:,} doctors.")
    stats["share_removed"] = round(share, 1)

    tau = cate["cate_dr"].to_numpy()
    calq = pd.DataFrame(R["cate"]["calibration_by_quintile"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    ax = axes[0]
    lo_, hi_ = np.quantile(tau, [0.01, 0.99])
    ax.hist(np.clip(tau, lo_, hi_), bins=60, color=TEAL)
    ax.axvline(0, color=GREY)
    ax.axvline(tau.mean(), color=ORANGE, lw=2.2)
    ax.text(tau.mean() + 0.05, ax.get_ylim()[1] * 0.9, f"average {tau.mean():+.2f}", color=ORANGE, fontsize=11)
    ax.set_xlabel("Estimated change for each doctor (points)")
    ax.set_ylabel("Number of doctors")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
    ax.set_title("Most doctors change a little; some change more", fontsize=12.5)
    ax = axes[1]
    xq = np.arange(len(calq))
    ax.bar(xq, calq["effect_pts"], color=TEAL, width=0.55, label="Actual")
    ax.errorbar(xq, calq["effect_pts"], yerr=1.96 * calq["se"], fmt="none", ecolor=INK, capsize=4)
    ax.plot(xq, calq["mean_predicted"], "o--", color=ORANGE, ms=8, label="Predicted")
    ax.axhline(0, color="#C9D0D6")
    ax.set_xticks(xq, ["Lowest", "Low", "Middle", "High", "Highest"])
    ax.set_xlabel("Doctors grouped by predicted response")
    ax.set_ylabel("Change in brand-name share (points)")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    ax.set_title("Predicted responders really do respond more", fontsize=12.5)
    title(fig, "Some doctors respond to payments more than others, and the pattern is real")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F13_some_respond_more")

    spg = pd.DataFrame(R["subgroups"]["specialty"]).head(15).sort_values("effect_pts")
    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.set_xlim(-1, 2.9)
    cols_ = [ORANGE if (r.ci_lo > 0 and r.effect_pts > 0.6) else (GREY if r.ci_lo <= 0 else TEAL) for r in spg.itertuples()]
    range_bars(ax, [SPEC.get(g_, g_) for g_ in spg["group"]][::-1], spg["effect_pts"].to_numpy()[::-1],
               spg["ci_lo"].to_numpy()[::-1], spg["ci_hi"].to_numpy()[::-1], cols_[::-1],
               "Increase in brand-name share (points). Line = likely range.", 0.05)
    ax.set_title("Which specialties respond most: ophthalmology, internal medicine, psychiatry")
    save(fig, "F14_response_by_specialty", "Orange = clear, large increase. Grey = no clear change (range crosses zero). 15 largest specialties.")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, key, order, labs, xl in ((axes[0], "volume_tertile", ["low", "mid", "high"], ["Small", "Medium", "Large"], "Practice size"),
                                     (axes[1], "baseline_brand_share_tertile", ["low", "mid", "high", "new in 2024"],
                                      ["Low", "Medium", "High", "New doctors"], "Brand-name use in 2022")):
        g_ = pd.DataFrame(R["subgroups"][key]).set_index("group").reindex(order)
        xx = np.arange(len(order))
        best = g_["effect_pts"].idxmax()
        ax.bar(xx, g_["effect_pts"], color=[ORANGE if i == best else (GREY if i == "new in 2024" else TEAL) for i in order], width=0.55)
        ax.errorbar(xx, g_["effect_pts"], yerr=[g_["effect_pts"] - g_["ci_lo"], g_["ci_hi"] - g_["effect_pts"]], fmt="none", ecolor=INK, capsize=4)
        for xi, v in zip(xx, g_["effect_pts"]):
            ax.text(xi + 0.31, v, f"{v:+.2f}", va="center", fontsize=10.5, color=INK)
        ax.axhline(0, color="#C9D0D6")
        ax.set_xticks(xx, labs)
        ax.set_xlabel(xl)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Increase in brand-name share (points)")
    title(fig, "Smaller practices and medium brand-name users respond most")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "F15_response_by_size_and_habit", "Black lines = likely range. New doctors have no 2022 data, so their number is unreliable.")

    blp = pd.DataFrame(R["blp"]).sort_values("coef_pts")
    blp["name"] = [plain(x) for x in blp["modifier"]]
    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    cols_ = [(ORANGE if r.coef_pts > 0 else TEAL) if r.p < 0.05 else "#D5DBE0" for r in blp.itertuples()]
    ax.barh(blp["name"], blp["coef_pts"], color=cols_, height=0.62)
    for i, v in enumerate(blp["coef_pts"]):
        ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=10, color=INK)
    ax.axvline(0, color="#C9D0D6")
    ax.set_xlim(-0.7, 0.7)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("How much this trait changes the payment's effect (points)")
    ax.set_title("What makes the effect bigger (orange) or smaller (teal)")
    save(fig, "F16_what_changes_the_effect", "Light grey = no clear influence. Specialties compared with nurse practitioners; regions with the Midwest.")

    low = pd.DataFrame(LOW["estimates"])
    order = ["usd_1_25", "usd_25_100", "usd_100_1k", "usd_gt_1k"]
    mid_ = low[low["bounds"] == "mid"].set_index("group").loc[order]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    xx = np.arange(4)
    ax.bar(xx, mid_["effect_pts"], color=[TEAL, TEAL, TEAL, ORANGE], width=0.55)
    ax.errorbar(xx, mid_["effect_pts"], yerr=[mid_["effect_pts"] - mid_["ci_lo"], mid_["ci_hi"] - mid_["effect_pts"]], fmt="none", ecolor=INK, capsize=4)
    for xi, v in zip(xx, mid_["effect_pts"]):
        ax.text(xi + 0.31, v, f"{v:+.2f}", va="center", fontsize=11, color=INK)
    ax.set_xticks(xx, ["$1-25", "$25-100", "$100-1,000", "Over $1,000"])
    ax.set_xlabel("Total paid in 2023 (first-time paid doctors)")
    ax.set_ylabel("Increase in brand-name share (points)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Bigger payments, bigger increase in brand-name prescribing")
    save(fig, "F17_bigger_payments_bigger_effect", "Compared with doctors never paid. Black lines = likely range.")

    stats.update(propensity={s_: {k: P[s_][k] for k in ("n", "pct_paid", "pct_ps_0.1_0.9", "max_w_ate", "ess_ate_pct")}
                             | {"auc": P[s_]["metrics"][P[s_]["primary"]]["auc"],
                                "max_smd_raw": B[s_]["summary"]["unweighted"]["max_abs_smd"],
                                "max_smd_ipw": B[s_]["summary"]["IPW (trimmed)"]["max_abs_smd"]} for s_ in ("all", "all_hist", "incident")},
                 dr={k: R[k] for k in ("n", "n_trimmed_sample", "naive_mid", "ate_mid", "ate_lo", "ate_hi", "att_mid")},
                 dr_all={k: DR["all"][k] for k in ("ate_mid", "att_mid", "naive_mid")}, forest_ate=CF["ate"],
                 with_baseline=[round(v, 3) for v in base], new_2024=[round(v, 3) for v in new], q5q1=R["cate"]["q5_minus_q1"],
                 specialty_effects=spg.round(3).to_dict(orient="records"), blp=blp.round(3).to_dict(orient="records"),
                 volume=R["subgroups"]["volume_tertile"], baseline=R["subgroups"]["baseline_brand_share_tertile"],
                 dose=mid_.round(3).reset_index().to_dict(orient="records"), runtime_s=round(time.time() - t0))
    (OUT / "figure_data.json").write_text(json.dumps(stats, indent=1, default=str))
    DONE.write_text("ok")
    print(f"done in {time.time() - t0:,.0f}s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:  # noqa: BLE001
        DONE.write_text(f"failed: {ex!r}")
        raise
