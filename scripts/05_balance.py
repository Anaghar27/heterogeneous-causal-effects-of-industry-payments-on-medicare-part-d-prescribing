"""Step 05: covariate balance after weighting, overlap by specialty, and Layer A explainability.

Reads the scores and weights from 03_propensity.py and measures balance on the
same trimmed 2022 cohort used for the treatment effect estimates.

Layer A (diagnostic only): SHAP on the propensity model says what drives WHO GETS PAID, i.e. the
shape of the confounding. It says nothing about who responds to payment (that is Layer B, step 10).

Outputs: data/logs/baseline_balance.json and figures in reports/figures/model/baseline/.
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.config import LOGS
from shared.report_versions import archive_outputs

SCHEMES = {"unweighted": None, "IPW (trimmed)": "w_ate", "ATT": "w_att", "overlap": "w_ato"}
SHAP_N = 50_000


def wsmd(x, t, w):
    """weighted standardized mean difference; pooled SD from the unweighted groups (fixed denominator)."""
    m1, m0 = np.average(x[t], weights=w[t]), np.average(x[~t], weights=w[~t])
    sd = np.sqrt((x[t].var() + x[~t].var()) / 2)
    return 0.0 if sd == 0 else (m1 - m0) / sd


def covariates(m, X, num):
    """every feature as a numeric column: numeric + flags + one indicator per category level."""
    cols = {style.LABEL.get(c, c): X[c].to_numpy(float) for c in num}
    for c in baseline.CAT:
        for lvl in sorted(m[c].astype(str).unique()):
            cols[f"{c}: {style.LABEL.get(lvl, lvl)}"] = (m[c].astype(str) == lvl).to_numpy(float)
    return pd.DataFrame(cols)


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def main():
    spec = baseline.SPEC
    m = pd.read_parquet(baseline.MODEL)
    X = baseline.features(m)
    num = baseline.NUM + baseline.FLAGS
    X[baseline.NUM] = X[baseline.NUM].fillna(X[baseline.NUM].median()).fillna(0)
    report_path, figures = LOGS / "baseline_balance.json", baseline.FIG

    keep = m[f"keep_{spec}"].to_numpy()
    t = m.loc[keep, "treated"].to_numpy()
    C = covariates(m, X, num)
    res, summ = {}, {}
    for label, wcol in SCHEMES.items():
        w = np.ones(keep.sum()) if wcol is None else m.loc[keep, f"{wcol}_{spec}"].to_numpy()
        s = np.array([wsmd(C[c].to_numpy()[keep], t, w) for c in C.columns])
        res[label] = s
        summ[label] = {"max_abs_smd": round(float(np.abs(s).max()), 4),
                       "n_above_0.1": int((np.abs(s) >= 0.1).sum()),
                       "n_above_0.05": int((np.abs(s) >= 0.05).sum()),
                       "worst": C.columns[int(np.abs(s).argmax())],
                       "n": int(keep.sum()),
                       "ess_paid": round(ess(w[t])), "ess_unpaid": round(ess(w[~t]))}
    bal = pd.DataFrame(res, index=C.columns)
    print(f"\n== {spec} ({len(C.columns)} covariates)")
    print(pd.DataFrame(summ).T.to_string())

    # Report overlap by specialty before trimming.
    sp = pd.DataFrame({"specialty": m["specialty"], "p": m[f"ps_{spec}"], "t": m["treated"], "keep": keep})
    overlap = sp.groupby("specialty").agg(
        n=("p", "size"), pct_paid=("t", "mean"),
        pct_in_0_1_0_9=("p", lambda s: ((s > 0.1) & (s < 0.9)).mean()),
        pct_trimmed=("keep", lambda s: 1 - s.mean()),
    )
    overlap[["pct_paid", "pct_in_0_1_0_9", "pct_trimmed"]] *= 100
    out = {
        spec: {
            "n_covariates": len(C.columns), "summary": summ,
            "pass_all_below_0.1": {k: v["n_above_0.1"] == 0 for k, v in summ.items()},
            "overlap_by_specialty": overlap.sort_values("n", ascending=False).round(2).reset_index().to_dict(orient="records"),
        },
    }
    archive_outputs("05_balance", report_path, *figures.glob("p0[345]_*.png"))
    plots(bal, overlap, figures)
    out["layer_a_shap"] = shap_layer_a(m, X, num, figures)
    report_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


def plots(bal, ov, figures):
    figures.mkdir(parents=True, exist_ok=True)
    top = bal.reindex(bal["unweighted"].abs().sort_values(ascending=False).index).head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    y = np.arange(len(top))
    ax.axvspan(-0.1, 0.1, color=style.GRID, alpha=0.6, linewidth=0)
    ax.axvline(0, color=style.AXIS, linewidth=0.8)
    for col, colr in (("unweighted", style.UNPAID), ("IPW (trimmed)", style.PAID), ("overlap", style.AQUA)):
        ax.scatter(top[col], y, s=38, color=colr, edgecolor=style.SURFACE, linewidth=1.4, zorder=3, label=col)
    ax.set_yticks(y, top.index, fontsize=7.5, color=style.INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("standardized mean difference (paid - unpaid)")
    ax.legend(loc="lower right", fontsize=8)
    mx = bal["IPW (trimmed)"].abs().max()
    ax.set_title("Weighting balances every covariate" if mx < 0.1 else "Some covariates remain imbalanced", pad=18)
    style.subtitle(ax, f"25 most imbalanced of {len(bal)} covariates; max |SMD| after IPW {mx:.3f}; band = 0.1")
    fig.savefig(figures / "p03_love_plot.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    o = ov.sort_values("n", ascending=False).head(20).sort_values("pct_in_0_1_0_9")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([style.LABEL.get(i, i) for i in o.index], o["pct_in_0_1_0_9"] / 100, color=style.PAID, height=0.6)
    for i, v in enumerate(o["pct_in_0_1_0_9"]):
        ax.text(v / 100, i, f" {v:.0f}%", va="center", color=style.INK2, fontsize=8)
    style.pct_axis(ax, "x")
    ax.set_xlim(0, 1.08)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8, colors=style.INK2)
    ax.set_title("Overlap by specialty", pad=18)
    style.subtitle(ax, "share of prescribers with propensity between 0.1 and 0.9; 20 largest specialties")
    fig.savefig(figures / "p04_overlap_by_specialty.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def shap_layer_a(m, X, num, figures):
    """SHAP on a boosting propensity model (main spec): what drives who gets paid. Diagnostic only."""
    try:
        import shap
    except ImportError:
        return {"error": "shap not installed"}
    # categories are one-hot encoded: TreeExplainer does not attribute native categorical (bitset) splits
    # correctly, so specialty would look unimportant. Per-level SHAP values are summed back to the variable.
    dummies = pd.get_dummies(X[baseline.CAT].astype(str), prefix_sep="=", dtype=float)
    Z = pd.concat([X[num].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    group = [c if c in num else c.split("=")[0] for c in Z.columns]
    t = m["treated"].to_numpy()
    rng = np.random.default_rng(0)
    fit_i = rng.choice(len(Z), min(len(Z), 300_000), replace=False)
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
                                        random_state=0).fit(Z.iloc[fit_i], t[fit_i])
    ex_i = rng.choice(len(Z), min(len(Z), SHAP_N), replace=False)
    try:
        sv = shap.TreeExplainer(gb).shap_values(Z.iloc[ex_i])
    except Exception as e:  # noqa: BLE001
        return {"error": f"TreeExplainer failed: {e}"}
    sv = sv[1] if isinstance(sv, list) else sv
    grouped = pd.DataFrame(sv, columns=Z.columns).T.groupby(group).sum().T  # SHAP is additive within a variable
    imp = grouped.abs().mean(axis=0)
    imp.index = [style.LABEL.get(c, c) for c in imp.index]
    imp = imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.index, imp.values, color=style.PAID, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8, colors=style.INK2)
    ax.set_xlabel("mean |SHAP value| (log-odds of being paid)")
    ax.set_title("Layer A: what drives who gets paid", pad=18)
    style.subtitle(ax, f"SHAP on a boosting propensity model, {len(ex_i):,} prescribers")
    fig.savefig(figures / "p05_propensity_shap.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return {"mean_abs_shap": imp.sort_values(ascending=False).round(4).to_dict()}


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
