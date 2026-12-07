"""Layer B: explain the estimated payment contrast with SHAP and a short tree.

Fit the adjustment models, learn conditional effects, and evaluate predictions
in three disjoint samples. Each payment scenario's brand share targets the
prescribers who would appear in the 2024 Part D file under that scenario.
"""
import importlib
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.tree import DecisionTreeRegressor, plot_tree

from shared import causal_cohort as baseline
from shared import plot_style as style
from shared.config import LOGS, PROJECT
from shared.report_versions import archive_outputs

causal = importlib.import_module("08_causal")
propensity = importlib.import_module("03_propensity")

SEED = 42
OVERLAP_FLOOR = 0.10
PRESENCE_FLOOR = 0.05
SHAP_N = 3_000
FEATURE_LABELS = {
    **style.LABEL,
    "x_log_clms": "2022 claim count",
    "x_log_benes": "2022 beneficiary count",
    "x_log1p_drug_cost_per_clm": "2022 cost per claim ($)",
    "x_brand_share_22": "2022 brand share (%)",
    "x22_share_female": "Female patients (%)",
    "x22_share_dual": "Dual-eligible patients (%)",
    "x22_share_under65": "Patients under 65 (%)",
    "x22_share_female_missing": "2022 female patient share unavailable",
    "x22_share_dual_missing": "2022 dual-eligible share unavailable",
    "x22_share_under65_missing": "2022 under-65 share unavailable",
    "x22_opioid_rate_missing": "2022 opioid claim rate unavailable",
    "x_benes_suppressed": "2022 beneficiary count suppressed",
    "x_bene_age_missing": "2022 patient age unavailable",
    "x_risk_score_missing": "2022 patient risk score unavailable",
    "x_brand_imputed_22": "2022 brand share imputed",
}


def adjusted_scores(treated, observed, share, payment, presence, rates):
    """Construct a one-step conditional ratio score in each arm, then difference them."""
    assigned = np.column_stack((~treated, treated))
    probabilities = np.column_stack((1 - payment, payment))
    residual = np.where(observed[:, None], share[:, None] - rates, 0.0)
    scores = rates + assigned * residual / (probabilities * presence)
    return scores[:, 1] - scores[:, 0]


def adjustment_predictions(X, treated, observed, share, training, predicted):
    print("Fitting payment, follow-up, and brand-share models on the adjustment split ...", flush=True)
    X_predict = X.iloc[predicted]
    payment = propensity.boosting().fit(X.iloc[training], treated[training]).predict_proba(X_predict)[:, 1]
    presence, rates = np.empty((len(predicted), 2)), np.empty((len(predicted), 2))
    for arm in (0, 1):
        rows = training[treated[training] == arm]
        present_rows = rows[observed[rows]]
        presence[:, arm] = causal.hgb_reg().fit(X.iloc[rows], observed[rows].astype(float)).predict(X_predict)
        rates[:, arm] = causal.hgb_reg().fit(X.iloc[present_rows], share[present_rows]).predict(X_predict)
    return payment, presence, np.clip(rates, 0, 100)


def effect_features(X):
    """Encode categories for SHAP and put tree split thresholds in familiar units."""
    numeric = X[baseline.NUM + baseline.FLAGS].astype(float)
    for column in ("x_log_clms", "x_log_benes"):
        numeric[column] = np.exp(numeric[column])
    numeric["x_log1p_drug_cost_per_clm"] = np.expm1(numeric["x_log1p_drug_cost_per_clm"])
    for column in ("x_brand_share_22", "x22_share_female", "x22_share_dual", "x22_share_under65"):
        numeric[column] *= 100
    categories = pd.get_dummies(X[baseline.CAT].astype(str), prefix_sep="=", dtype=float)
    return pd.concat([numeric, categories], axis=1)


def explain_shap(model, evaluation):
    sample = evaluation.sample(n=min(len(evaluation), SHAP_N), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    # Sum the level contributions first, then take the mean absolute contribution.
    groups = [column.split("=", 1)[0] for column in sample.columns]
    grouped = pd.DataFrame(values, columns=groups).T.groupby(level=0).sum().T
    importance = grouped.abs().mean().sort_values(ascending=False)
    return {"n": len(sample), "mean_abs_points": {FEATURE_LABELS.get(key, key): round(float(value), 4)
                                                  for key, value in importance.items()}}


def evaluate_ranking(train_predictions, evaluation_predictions, evaluation_scores):
    cuts = np.unique(np.quantile(train_predictions, [0.2, 0.4, 0.6, 0.8]))
    cuts = cuts[(cuts > train_predictions.min()) & (cuts < train_predictions.max())]
    bins = np.searchsorted(cuts, evaluation_predictions, side="right")
    groups = []
    available = []
    for band in np.unique(bins):
        rows = bins == band
        if rows.sum() < 2:
            continue
        scores = evaluation_scores[rows]
        available.append(scores)
        groups.append({"band": int(band + 1), "n": len(scores),
                       "mean_prediction_pp": round(float(evaluation_predictions[rows].mean()), 4),
                       **causal.est(scores)})
    contrast = None
    if len(available) >= 2:
        low, high = available[0], available[-1]
        estimate = high.mean() - low.mean()
        se = np.sqrt(high.var(ddof=1) / len(high) + low.var(ddof=1) / len(low))
        contrast = {"est": round(float(estimate), 4), "ci_lo": round(float(estimate - 1.96 * se), 4),
                    "ci_hi": round(float(estimate + 1.96 * se), 4)}
    return {"groups": groups, "highest_minus_lowest_pp": contrast}


def display_feature(column):
    base, separator, level = column.partition("=")
    return f"{FEATURE_LABELS.get(base, base)} = {level}" if separator else FEATURE_LABELS.get(base, base)


def tree_paths(tree, columns, node=0, conditions=()):
    left = tree.children_left[node]
    if left == -1:
        return {node: " and ".join(conditions) or "All prescribers in the overlap sample"}
    column = columns[tree.feature[node]]
    name = display_feature(column)
    cut = tree.threshold[node]
    if "=" in column:
        feature, level = column.split("=", 1)
        low = f"{feature} outside {level}"
        high = f"{feature} is {level}"
    elif column in baseline.FLAGS:
        low, high = f"{name} = no", f"{name} = yes"
    else:
        low, high = f"{name} ≤ {cut:,.2f}", f"{name} > {cut:,.2f}"
    return {**tree_paths(tree, columns, left, (*conditions, low)),
            **tree_paths(tree, columns, tree.children_right[node], (*conditions, high))}


def evaluate_tree(tree, evaluation, scores):
    memberships = tree.apply(evaluation)
    results = []
    for node, path in tree_paths(tree.tree_, evaluation.columns).items():
        rows = memberships == node
        estimate = causal.est(scores[rows]) if rows.sum() >= 2 else None
        results.append({"rule": path, "n": int(rows.sum()), "estimated_pp": estimate,
                        "tree_prediction_pp": round(float(tree.tree_.value[node, 0, 0]), 4)})
    return sorted(results, key=lambda row: row["tree_prediction_pp"], reverse=True)


def estimate(m):
    X = baseline.features(m)
    treated = m["treated"].to_numpy(bool)
    observed = m["observed_2024"].to_numpy(bool)
    share = 100 * m[baseline.OUTCOMES["mid"]].to_numpy()
    shuffled = np.random.default_rng(SEED).permutation(len(m))
    training, learning, evaluation = np.split(shuffled, [len(m) // 2, 4 * len(m) // 5])
    predicted = np.concatenate([learning, evaluation])
    payment, presence, rates = adjustment_predictions(X, treated, observed, share, training, predicted)
    keep = (payment >= OVERLAP_FLOOR) & (payment <= 1 - OVERLAP_FLOOR)
    learn = keep & (np.arange(len(predicted)) < len(learning))
    test = keep & ~learn
    if min(learn.sum(), test.sum()) < 2:
        raise ValueError("The learning and evaluation splits need prescribers with adequate payment overlap.")
    scores = adjusted_scores(treated[predicted][keep], observed[predicted][keep], share[predicted][keep],
                             payment[keep], np.clip(presence[keep], PRESENCE_FLOOR, 1), rates[keep])
    # The prediction indices put learning rows before evaluation rows.
    train_scores, test_scores = np.split(scores, [learn.sum()])

    train_X = effect_features(X.iloc[predicted[learn]])
    test_X = effect_features(X.iloc[predicted[test]]).reindex(columns=train_X.columns, fill_value=0)
    medians = train_X.median().fillna(0)
    train_X, test_X = train_X.fillna(medians), test_X.fillna(medians)
    print("Learning conditional effects and fitting the two-level tree ...", flush=True)
    model = causal.hgb_reg().fit(train_X, train_scores)
    train_predictions, test_predictions = model.predict(train_X), model.predict(test_X)
    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=0.10, random_state=SEED).fit(train_X, train_predictions)

    print("Explaining the fitted model with SHAP on a held-out sample ...", flush=True)
    return {
        "cohort_n": len(m),
        "splits": {"adjustment_training": len(training), "effect_learning": len(learning),
                   "heldout_evaluation": len(evaluation), "effect_learning_retained": int(learn.sum()),
                   "heldout_evaluation_retained": int(test.sum())},
        "propensity_overlap": [OVERLAP_FLOOR, 1 - OVERLAP_FLOOR],
        "presence_floor": PRESENCE_FLOOR,
        "arm_presence_predictions_below_floor": int((presence[keep] < PRESENCE_FLOOR).sum()),
        "heldout_ranking": evaluate_ranking(train_predictions, test_predictions, test_scores),
        "shap": explain_shap(model, test_X),
        "policy_tree": evaluate_tree(tree, test_X, test_scores),
    }, tree, train_X.columns


def format_estimate(values):
    if values is None:
        return "Insufficient held-out data"
    return f"{values['est']:+.3f} ({values['ci_lo']:+.3f} to {values['ci_hi']:+.3f})"


def report_text(result):
    split = result["splits"]
    gap = result["heldout_ranking"]["highest_minus_lowest_pp"]
    lines = [
        "# Layer B explainability",
        "",
        "This analysis describes how the estimated brand-share contrast varies with 2022 characteristics. "
        "The outcome is the midpoint brand-name share among prescribers who would appear in the 2024 Part D file "
        "under each payment scenario.",
        "",
        f"The adjustment models used {split['adjustment_training']:,} prescribers. The effect model and tree used "
        f"{split['effect_learning_retained']:,} different prescribers, and the held-out evaluation used "
        f"{split['heldout_evaluation_retained']:,}. "
        "Learning and evaluation used prescribers with estimated payment probabilities between 10% and 90%.",
        "",
        "## Which features drive the model's predictions?",
        "",
        f"The chart summarizes mean absolute SHAP contributions for {result['shap']['n']:,} held-out prescribers. "
        "These contributions explain the model's predictions.",
        "",
        "![SHAP contributions to the modeled brand-share contrast](figures/model/baseline/c06_effect_shap.png)",
        "",
        "## Short policy tree",
        "",
        "The tree summarizes the fitted predictions in groups defined by baseline characteristics. "
        "The estimates below use adjusted outcome scores in the held-out sample.",
        "",
        "![Two-level tree of predicted responses](figures/model/baseline/c07_policy_tree.png)",
        "",
        "| Group | Held-out prescribers | Tree prediction (points) | Held-out estimate (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for leaf in result["policy_tree"]:
        lines.append(f"| {leaf['rule']} | {leaf['n']:,} | {leaf['tree_prediction_pp']:+.3f} | "
                     f"{format_estimate(leaf['estimated_pp'])} |")
    highest_leaf = result["policy_tree"][0]["estimated_pp"]
    if highest_leaf and highest_leaf["ci_lo"] <= 0 <= highest_leaf["ci_hi"]:
        lines += ["", "The highest-predicted tree group has a held-out interval that includes zero."]
    lines += ["", "## Held-out check of the model ranking", "",
              "| Predicted effect band | Held-out prescribers | Mean prediction (points) | Held-out estimate (95% CI) |",
              "|---|---:|---:|---:|"]
    for row in result["heldout_ranking"]["groups"]:
        lines.append(f"| {row['band']} | {row['n']:,} | {row['mean_prediction_pp']:+.3f} | {format_estimate(row)} |")
    lines += ["", f"**Highest minus lowest band (points):** {format_estimate(gap)}.", "",
              "The ranking check uses a held-out split of the same observational cohort. "
              "These exploratory results use the midpoint outcome and share its uncertainty from claim suppression "
              "and unmeasured confounding.", "",
              "The separation of adjustment and effect fitting follows the sample-splitting approach in "
              "[Kennedy's work on heterogeneous effects](https://arxiv.org/abs/2004.14497).", ""]
    return "\n".join(lines)


def save_figures(result, tree, columns, shap_path, tree_path):
    importance = pd.Series(result["shap"]["mean_abs_points"]).head(12).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(importance.index, importance.values, color=style.PAID)
    ax.set_xlabel("Mean absolute SHAP contribution (percentage points)")
    ax.set_title("What drives the estimated brand-share contrast?")
    ax.grid(axis="y", visible=False)
    fig.savefig(shap_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    plot_tree(tree, feature_names=[display_feature(column) for column in columns],
              filled=True, rounded=True, precision=2, impurity=False, fontsize=9, ax=ax)
    ax.set_title("Short policy tree of modeled responses\nNode values show predicted differences in percentage points")
    fig.savefig(tree_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    start = time.monotonic()
    m = pd.read_parquet(baseline.MODEL, columns=baseline.NUM + baseline.FLAGS + baseline.CAT + [
        "treated", "observed_2024", baseline.OUTCOMES["mid"],
    ])
    result, tree, columns = estimate(m)
    log = LOGS / "baseline_explainability.json"
    report = PROJECT / "reports" / "baseline_explainability.md"
    shap_figure = baseline.FIG / "c06_effect_shap.png"
    tree_figure = baseline.FIG / "c07_policy_tree.png"
    archive_outputs("10_explain_effects", log, report, shap_figure, tree_figure)
    baseline.FIG.mkdir(parents=True, exist_ok=True)
    save_figures(result, tree, columns, shap_figure, tree_figure)
    report.write_text(report_text(result), encoding="utf-8")
    log.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"Saved {report.relative_to(PROJECT)} in {time.monotonic() - start:.0f}s.", flush=True)


if __name__ == "__main__":
    main()
