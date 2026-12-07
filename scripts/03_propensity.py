"""Step 03: cross-fitted propensity scores on the cohort defined in 2022.

Logistic regression and gradient boosting are fit with 5-fold cross-fitting, so every
prescriber's score comes from a model that never saw them (needed later for doubly robust estimators).
Each model is also isotonic-calibrated on a slice of its training fold.

Outputs: data/processed/baseline_model_2023_2024.parquet, data/logs/baseline_propensity.json,
and model/baseline figures.
"""
import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.config import LOGS
from shared.report_versions import archive_outputs

K_FOLDS = 5
CAL_FRACTION = 0.15  # share of each training fold held back to fit the isotonic calibrator
EPS = 1e-6
SEED = 0


def logistic(num, cat=baseline.CAT):
    numeric = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    pre = ColumnTransformer([("num", numeric, num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cat)])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=1.0))


def boosting():
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
                                          min_samples_leaf=200, categorical_features="from_dtype",
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
                                          random_state=SEED)


def ece(y, p, bins=20):
    """expected calibration error: mean |observed rate - predicted| over equal-count bins."""
    q = np.nan_to_num(pd.qcut(p, bins, labels=False, duplicates="drop"))
    g = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g["n"] * (g["y"] - g["p"]).abs()).sum() / g["n"].sum())


def crossfit(X, t, num, flags):
    """out-of-fold raw and isotonic-calibrated scores for logistic and boosting."""
    cols = num + flags + baseline.CAT
    Xl = X[cols]
    Xg = Xl.copy()
    for c in baseline.CAT:
        Xg[c] = Xg[c].astype("category")
    out = {k: np.full(len(t), np.nan) for k in ("lr", "lr_cal", "gb", "gb_cal")}
    fold = np.full(len(t), -1)
    rng = np.random.default_rng(SEED)
    skf = StratifiedKFold(K_FOLDS, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(Xl, t)):
        fold[te] = k
        cal_mask = rng.random(len(tr)) < CAL_FRACTION
        fit_i, cal_i = tr[~cal_mask], tr[cal_mask]
        for name, model, Xm in (("lr", logistic(num + flags), Xl), ("gb", boosting(), Xg)):
            t0 = time.time()
            model.fit(Xm.iloc[fit_i], t[fit_i])
            iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS)
            iso.fit(model.predict_proba(Xm.iloc[cal_i])[:, 1], t[cal_i])
            raw = model.predict_proba(Xm.iloc[te])[:, 1]
            out[name][te] = raw
            out[f"{name}_cal"][te] = iso.predict(raw)
            print(f"    fold {k + 1}/{K_FOLDS} {name}: {time.time() - t0:,.0f}s", flush=True)
    return {k: np.clip(v, EPS, 1 - EPS) for k, v in out.items()}, fold


def crump_alpha(p):
    """Crump et al. (2009) optimal trimming threshold for the ATE: keep alpha <= e(x) <= 1 - alpha."""
    g = 1 / (p * (1 - p))
    if g.max() <= 2 * g.mean():
        return 0.0
    for a in np.linspace(0.001, 0.2, 400):
        thr = 1 / (a * (1 - a))
        if thr <= 2 * g[g <= thr].mean():
            return float(a)
    return 0.1


def weights(t, p):
    pbar = t.mean()
    return {
        "w_ate": np.where(t, pbar / p, (1 - pbar) / (1 - p)),  # stabilized inverse probability weights
        "w_att": np.where(t, 1.0, p / (1 - p)),  # treated keep weight 1; controls reweighted to look treated
        "w_ato": np.where(t, 1 - p, p),  # overlap weights: emphasize the comparable middle, bounded in [0, 1]
    }


def ess(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def main():
    t_start = time.time()
    spec = baseline.SPEC
    table_path, report_path, figures = baseline.MODEL, LOGS / "baseline_propensity.json", baseline.FIG
    m = baseline.build()
    X = baseline.features(m)
    t = m["treated"].to_numpy()
    print(f"\n== {spec}: {len(m):,} prescribers, {t.mean():.1%} paid", flush=True)
    scores, fold = crossfit(X, t, baseline.NUM, baseline.FLAGS)

    metrics = {}
    for name, p in scores.items():
        metrics[name] = {"auc": round(roc_auc_score(t, p), 4), "brier": round(brier_score_loss(t, p), 5),
                         "log_loss": round(log_loss(t, p), 5), "ece": round(ece(t, p), 5)}
    # The Brier score rewards both discrimination and calibration.
    primary = min(metrics, key=lambda k: metrics[k]["brier"])
    p = scores[primary]
    alpha = max(crump_alpha(p), baseline.MIN_PROPENSITY)
    keep = (p >= alpha) & (p <= 1 - alpha)
    if np.unique(t[keep]).size != 2:
        raise ValueError("The propensity overlap rule left no comparison between paid and unpaid prescribers.")
    w = weights(t, p)
    summary = {
        "n": len(m), "pct_paid": round(100 * float(t.mean()), 2), "metrics": metrics, "primary": primary,
        "crump_alpha": round(alpha, 4), "pct_trimmed_crump": round(100 * float((~keep).mean()), 2),
        "pct_trimmed_crump_paid": round(100 * float((~keep & t).sum() / t.sum()), 2),
        "pct_ps_0.1_0.9": round(100 * float(((p > 0.1) & (p < 0.9)).mean()), 2),
        "pct_ps_lt_0.05": round(100 * float((p < 0.05).mean()), 2),
        "pct_ps_gt_0.95": round(100 * float((p > 0.95).mean()), 2),
        "max_w_ate": round(float(w["w_ate"].max()), 2),
        "ess_ate_pct": round(100 * ess(w["w_ate"]) / len(t), 1),
        "ess_ate_trimmed_pct": round(100 * ess(w["w_ate"][keep]) / keep.sum(), 1),
        "ess_ato_pct": round(100 * ess(w["w_ato"]) / len(t), 1),
    }
    print(json.dumps(summary, indent=1), flush=True)

    m[f"in_{spec}"] = True
    for name, values in scores.items():
        m[f"ps_{spec}_{name}"] = values
    m[f"ps_{spec}"] = p
    m[f"fold_{spec}"] = fold
    m[f"keep_{spec}"] = keep
    for name, values in w.items():
        m[f"{name}_{spec}"] = values
    report = {
        spec: summary,
        "followup_before_trimming": baseline.followup_summary(m),
        "followup_after_trimming": baseline.followup_summary(m.loc[keep]),
    }

    archive_outputs("03_propensity", report_path, *figures.glob("p0[12]_*.png"))
    with TemporaryDirectory(dir=table_path.parent) as temporary:
        staged = Path(temporary) / table_path.name
        m.to_parquet(staged, index=False, compression="zstd")
        staged.replace(table_path)
    report["runtime_min"] = round((time.time() - t_start) / 60, 1)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plots(t, scores, p, summary, figures)
    print(f"\ndone in {report['runtime_min']} min")


def plots(t, scores, primary_scores, summary, figures):
    figures.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color=style.AXIS, linewidth=1)
    for name, col in (("lr", style.UNPAID), ("gb", style.PAID), ("gb_cal", style.AQUA)):
        q = np.nan_to_num(pd.qcut(scores[name], 20, labels=False, duplicates="drop"))
        g = pd.DataFrame({"y": t, "p": scores[name], "q": q}).groupby("q").mean()
        mt = summary["metrics"][name]
        ax.plot(g["p"], g["y"], color=col, marker="o", markersize=5, markeredgecolor=style.SURFACE, markeredgewidth=1.2,
                label=f"{name.replace('_cal', ' + isotonic')}  AUC {mt['auc']:.3f}, ECE {mt['ece']:.3f}")
    ax.set_xlabel("predicted probability of being paid (out-of-fold)")
    ax.set_ylabel("observed share paid")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("Calibration of the propensity models", pad=18)
    style.subtitle(ax, "main specification; 20 equal-size bins; grey line = perfect calibration")
    fig.savefig(figures / "p01_calibration.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    b = np.linspace(0, 1, 51)
    for flag, col, lab in ((False, style.UNPAID, "unpaid"), (True, style.PAID, "paid")):
        ax.hist(primary_scores[t == flag], bins=b, histtype="step", color=col, linewidth=2, density=True, label=lab)
    auc = summary["metrics"][summary["primary"]]["auc"]
    ax.axvspan(0, 0.1, color=style.GRID, alpha=0.6, linewidth=0)
    ax.axvspan(0.9, 1, color=style.GRID, alpha=0.6, linewidth=0)
    ax.set_title(f"{baseline.SPEC}: AUC {auc:.3f}, {summary['pct_ps_0.1_0.9']}% in 0.1-0.9", fontsize=10)
    ax.set_xlabel("propensity score")
    ax.set_ylabel("density")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "p02_overlap_by_spec.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
