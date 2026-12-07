"""Step 07: validate the estimators on Twins, a second benchmark where every unit's true effect is known.

Twins (Almond et al. 2005; setup of Louizos et al. 2017 and Yoon et al. 2018), files from the CEVAE repository:
  units      same-sex twin pairs in the US, 1989-1991, both twins under 2,000 g
  treatment  being the heavier twin;  outcome  death in the first year (0/1)
  truth      each pair gives both potential outcomes: y0 = lighter twin, y1 = heavier twin, ITE = y1 - y0
  confounding  one twin per pair is "observed", chosen with probability sigmoid(w'x + e), w ~ U(-0.1, 0.1),
               e ~ N(0, 0.1), on standardized covariates: who is treated then depends on x, as in real data

Same four estimators and settings as the IHDP benchmark (scripts/06_ihdp_benchmark.py). 10 replications, 80/20 split.
Raw data: data/external/twins/ (git-ignored). Outputs: data/logs/twins_benchmark.json,
reports/figures/model/b02_twins_benchmark.png, and a .done marker.
"""
import importlib
import json
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from econml.dml import CausalForestDML  # noqa: E402
from econml.dr import DRLearner  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from shared import plot_style as style
from shared.config import LOGS, PROJECT  # noqa: E402

warnings.filterwarnings("ignore")
ihdp = importlib.import_module("06_ihdp_benchmark")  # shared nuisance models and IPW
RAW = PROJECT / "data" / "external" / "twins"
FIG = PROJECT / "reports" / "figures" / "model"
DONE = LOGS / "twins_benchmark.done"
N_REP = 10
ORDER = ["naive", "IPW", "DR-learner", "causal forest"]


def load():
    X = pd.read_csv(RAW / "twin_pairs_X_3years_samesex.csv")
    T = pd.read_csv(RAW / "twin_pairs_T_3years_samesex.csv")
    Y = pd.read_csv(RAW / "twin_pairs_Y_3years_samesex.csv")
    keep = (T["dbirwt_0"] < 2000) & (T["dbirwt_1"] < 2000)
    drop = [c for c in X.columns if c.startswith("Unnamed") or c.startswith("infant_id") or c.startswith("bord_")]
    X = X.loc[keep].drop(columns=drop)
    X = X.fillna(X.median(numeric_only=True))
    y0, y1 = Y.loc[keep, "mort_0"].to_numpy(float), Y.loc[keep, "mort_1"].to_numpy(float)
    Xs = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy()
    return X.to_numpy(float), Xs, y0, y1


def run_rep(i, X, Xs, y0, y1):
    rng = np.random.default_rng(i)
    w = rng.uniform(-0.1, 0.1, Xs.shape[1])
    p = 1 / (1 + np.exp(-(Xs @ w + rng.normal(0, 0.1, len(Xs)))))
    t = (rng.random(len(Xs)) < p).astype(int)
    y = np.where(t == 1, y1, y0)
    ite = y1 - y0
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=i)
    true_ate = ite.mean()
    rows = []

    def add(name, ate, c_tr, c_te):
        rows.append({"rep": i, "estimator": name, "ate_true": true_ate, "ate_est": ate, "ate_error": abs(ate - true_ate),
                     "pehe_in": float(np.sqrt(np.mean((c_tr - ite[tr]) ** 2))),
                     "pehe_out": float(np.sqrt(np.mean((c_te - ite[te]) ** 2)))})

    naive = y[tr][t[tr] == 1].mean() - y[tr][t[tr] == 0].mean()
    add("naive", naive, np.full(len(tr), naive), np.full(len(te), naive))
    ipw = ihdp.ipw_ate(X[tr], t[tr], y[tr])
    add("IPW", ipw, np.full(len(tr), ipw), np.full(len(te), ipw))
    dr = DRLearner(model_propensity=LogisticRegression(max_iter=2000), model_regression=ihdp.gbr(),
                   model_final=GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                         min_samples_leaf=20, random_state=0),
                   min_propensity=0.05, cv=3, random_state=0)
    dr.fit(y[tr], t[tr], X=X[tr])
    add("DR-learner", float(dr.ate(X[tr])), dr.effect(X[tr]), dr.effect(X[te]))
    cf = CausalForestDML(model_y=ihdp.gbr(), model_t=ihdp.gbc(), discrete_treatment=True, n_estimators=500,
                         min_samples_leaf=5, cv=3, random_state=0)
    cf.fit(y[tr], t[tr], X=X[tr])
    add("causal forest", float(cf.ate(X[tr])), cf.effect(X[tr]), cf.effect(X[te]))
    return rows


def plot(summ, n_units):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, se, lab in ((a1, "ate_error", "ate_error_se", "Error in the average effect (lower is better)"),
                             (a2, "pehe_out", "pehe_out_se", "Error in individual effects, sqrt PEHE (lower is better)")):
        v, e = summ[col].to_numpy()[::-1], summ[se].to_numpy()[::-1]
        ax.barh(summ.index[::-1], v, xerr=e, color=style.PAID, height=0.55, error_kw={"ecolor": style.INK2, "capsize": 3})
        for k in range(len(v)):
            ax.text(v[k] + e[k], k, f"  {v[k]:.3f}", va="center", color=style.INK2, fontsize=9)
        ax.set_xlim(0, (v + e).max() * 1.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(lab)
    a1.set_title(f"Twins benchmark: error vs the known true effect ({N_REP} replications, {n_units:,} twin pairs)",
                 loc="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(FIG / "b02_twins_benchmark.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    DONE.unlink(missing_ok=True)
    t0 = time.time()
    X, Xs, y0, y1 = load()
    print(f"{len(X):,} twin pairs, {X.shape[1]} covariates; true ATE {np.mean(y1 - y0):+.4f}", flush=True)
    rows = []
    for i in range(1, N_REP + 1):
        rows += run_rep(i, X, Xs, y0, y1)
        print(f"replication {i}/{N_REP} done ({time.time() - t0:,.0f}s)", flush=True)
    r = pd.DataFrame(rows)
    summ = r.groupby("estimator").agg(ate_error=("ate_error", "mean"), ate_error_se=("ate_error", "sem"),
                                      pehe_in=("pehe_in", "mean"), pehe_out=("pehe_out", "mean"),
                                      pehe_out_se=("pehe_out", "sem")).loc[ORDER]
    print(summ.round(4).to_string(), flush=True)
    plot(summ, len(X))
    out = {"replications": N_REP, "units": int(len(X)), "covariates": int(X.shape[1]), "split": "80/20",
           "true_ate": round(float(np.mean(y1 - y0)), 5), "summary": summ.round(5).reset_index().to_dict(orient="records"),
           "per_rep": r.round(5).to_dict(orient="records"), "runtime_s": round(time.time() - t0)}
    (LOGS / "twins_benchmark.json").write_text(json.dumps(out, indent=2))
    DONE.write_text("ok")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        DONE.write_text(f"failed: {e!r}")
        raise
    sys.exit(0)
