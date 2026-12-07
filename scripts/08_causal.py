"""Step 08: estimate payment contrasts using the cohort defined in 2022.

Usage:
  python scripts/08_causal.py dr       # 2024 Part D presence and brand share among observed prescribers
  python scripts/08_causal.py forest   # exploratory forest among observed prescribers

Revised results use baseline_causal_<part>.json and model/baseline figures.
"""
import argparse
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from shared import baseline_effects
from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.config import LOGS
from shared.report_versions import archive_outputs

warnings.filterwarnings("ignore")
FOREST_N = 200_000
SEED = 0


def hgb_reg():
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=200,
                                         l2_regularization=1.0, categorical_features="from_dtype", early_stopping=True,
                                         validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)


def cross_fit_mu(X, t, y, fold):
    """out-of-fold outcome models for each arm (T-learner nuisance), on the propensity folds."""
    mu0, mu1 = np.empty(len(y)), np.empty(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        for arm, mu in ((0, mu0), (1, mu1)):
            sel = tr & (t == arm)
            mu[te] = hgb_reg().fit(X[sel], y[sel]).predict(X[te])
    return mu0, mu1


def est(x):
    m, se = float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))
    return {"est": round(m, 4), "se": round(se, 4), "ci_lo": round(m - 1.96 * se, 4), "ci_hi": round(m + 1.96 * se, 4)}


def part_baseline_dr():
    m = pd.read_parquet(baseline.MODEL)
    out = baseline_effects.estimate(m, cross_fit_mu)
    report = LOGS / "baseline_causal_dr.json"
    archive_outputs("08_baseline_dr", report, *baseline.FIG.glob("c0[13]_*.png"))
    plot_baseline_effects(out)
    report.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["brand_share_among_observed_pp"], indent=2), flush=True)


def part_forest():
    from econml.dml import CausalForestDML
    t0 = time.time()
    m = pd.read_parquet(baseline.MODEL)
    m = m.loc[m[f"keep_{baseline.SPEC}"] & m["observed_2024"]]
    num_columns = baseline.NUM + baseline.FLAGS
    report_path = LOGS / "baseline_causal_forest.json"
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(m), min(FOREST_N, len(m)), replace=False)
    m = m.iloc[idx].reset_index(drop=True)
    Xd = baseline.features(m)
    num = Xd[num_columns].astype(float)
    num = num.fillna(num.median()).fillna(0)
    dummies = pd.get_dummies(m[baseline.CAT].astype(str), prefix_sep="=", dtype=float)
    Xf = pd.concat([num, dummies], axis=1)
    t = m["treated"].to_numpy().astype(int)
    y = 100 * m["y_brand_share"].to_numpy()
    cf = CausalForestDML(
        model_y=HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, min_samples_leaf=200, random_state=SEED),
        model_t=HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, min_samples_leaf=200, random_state=SEED),
        discrete_treatment=True, n_estimators=400, min_samples_leaf=100, max_samples=0.3, cv=3,
        n_jobs=-1, random_state=SEED)
    cf.fit(y, t, X=Xf.to_numpy())
    print(f"  forest fit {time.time() - t0:,.0f}s", flush=True)
    tau = cf.effect(Xf.to_numpy())
    ate = cf.ate_inference(Xf.to_numpy())
    imp = pd.Series(cf.feature_importances_, index=Xf.columns)
    group = [c if c in num.columns else c.split("=")[0] for c in Xf.columns]
    imp_g = imp.groupby(group).sum().sort_values(ascending=False)
    imp_g.index = [style.LABEL.get(c, c) for c in imp_g.index]
    sp = pd.DataFrame({"tau": tau, "g": m["specialty"].to_numpy()}).groupby("g")["tau"].agg(["mean", "size"])
    sp = sp[sp["size"] >= 1000].sort_values("size", ascending=False).head(20)
    ci = ate.conf_int_mean()
    out = {"n": int(len(m)), "ate": round(float(ate.mean_point), 4), "ate_ci": [round(float(ci[0]), 4), round(float(ci[1]), 4)],
           "cate_sd": round(float(tau.std()), 4),
           "cate_quantiles": {f"p{int(100 * p)}": round(float(np.quantile(tau, p)), 4) for p in (0.05, 0.25, 0.5, 0.75, 0.95)},
           "importance": imp_g.round(4).to_dict(),
           "specialty_mean_cate": sp.round(4).reset_index().rename(columns={"g": "specialty"}).to_dict(orient="records"),
           "runtime_s": round(time.time() - t0)}
    out["target"] = "Exploratory brand-share contrast among prescribers observed in the 2024 file after overlap trimming."
    archive_outputs("08_causal_forest", report_path)
    report_path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("specialty_mean_cate",)}, indent=1))


def plot_baseline_effects(out):
    baseline.FIG.mkdir(parents=True, exist_ok=True)
    brand = out["brand_share_among_observed_pp"]
    midpoint = brand["midpoint"]
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.hlines(1, midpoint["ci_lo"], midpoint["ci_hi"], color=style.PAID, linewidth=2)
    ax.scatter(midpoint["est"], 1, color=style.PAID, zorder=3)
    ax.hlines(0, brand["suppression_lower"]["est"], brand["suppression_upper"]["est"],
              color=style.INK2, linewidth=2)
    ax.axvline(0, color=style.AXIS, linewidth=0.8)
    ax.set_yticks([0, 1], ["Suppression range", "Midpoint with 95% CI"])
    ax.set_ylim(-0.55, 1.55)
    ax.set_xlabel("Difference in 2024 brand-name claim share (percentage points)")
    ax.set_title("Brand-name share among prescribers observed under each payment scenario")
    fig.savefig(baseline.FIG / "c01_brand_share.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    rows = out["subgroup_midpoint_exploratory"]["specialty"][:20]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, row in enumerate(reversed(rows)):
        ax.hlines(i, row["ci_lo"], row["ci_hi"], color=style.INK2, linewidth=1.5)
        ax.scatter(row["est"], i, color=style.PAID, zorder=3)
    ax.set_yticks(range(len(rows)), [style.LABEL.get(row["group"], row["group"]) for row in reversed(rows)])
    ax.axvline(0, color=style.AXIS, linewidth=0.8)
    ax.set_xlabel("Midpoint brand-share difference (percentage points), 95% CI")
    ax.set_title("Exploratory estimates by 2022 specialty")
    fig.savefig(baseline.FIG / "c03_effect_by_specialty.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("dr", "forest"))
    args = parser.parse_args()
    done = LOGS / f"baseline_causal_{args.part}.done"
    done.unlink(missing_ok=True)
    try:
        if args.part == "forest":
            part_forest()
        else:
            part_baseline_dr()
        done.write_text("ok")
    except Exception as e:  # noqa: BLE001
        done.write_text(f"failed: {e!r}")
        raise
