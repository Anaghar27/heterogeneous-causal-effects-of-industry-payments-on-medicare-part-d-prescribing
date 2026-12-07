"""AIPW contrasts for 2024 Part D presence and observed brand share."""
import numpy as np
import pandas as pd

from . import causal_cohort as baseline


def arm_scores(y, treated, propensity, mu0, mu1):
    """Augmented scores for the two exposure-specific means, unpaid then paid."""
    return np.column_stack((
        mu0 + (1 - treated) * (y - mu0) / (1 - propensity),
        mu1 + treated * (y - mu1) / propensity,
    ))


def observed_share(numerator_scores, presence_scores):
    """Divide the mean observed-share contribution by the probability of observation."""
    presence = presence_scores.mean(axis=0)
    if np.any(presence <= 0):
        raise ValueError("Cannot estimate brand share when adjusted follow-up presence is nonpositive.")
    share = numerator_scores.mean(axis=0) / presence
    influence = (numerator_scores - presence_scores * share) / presence
    return share, influence


def contrast(control, treated):
    """Compare two means and account for covariance in their influence scores."""
    control_mean, control_scores = control
    treated_mean, treated_scores = treated
    effect = treated_mean - control_mean
    scores = treated_scores - control_scores
    se = scores.std(ddof=1) / np.sqrt(len(scores))
    return {"unpaid": round(float(control_mean), 4), "paid": round(float(treated_mean), 4), **normal_interval(effect, se)}


def normal_interval(effect, se):
    return {
        "est": round(float(effect), 4), "se": round(float(se), 4),
        "ci_lo": round(float(effect - 1.96 * se), 4), "ci_hi": round(float(effect + 1.96 * se), 4),
    }


def subgroup_effects(groups, treated, observed, midpoint_scores, presence_scores):
    """Estimate subgroup contrasts for groups defined by baseline characteristics."""
    results = []
    for group in groups.unique():
        selected = groups.eq(group).to_numpy()
        measured = selected & observed
        if min((measured & treated).sum(), (measured & ~treated).sum()) < 100:
            continue
        means, scores = observed_share(midpoint_scores[selected], presence_scores[selected])
        results.append({"group": str(group), "n": int(selected.sum()),
                        **contrast((means[0], scores[:, 0]), (means[1], scores[:, 1]))})
    return sorted(results, key=lambda row: row["n"], reverse=True)


def fit_arm_scores(m, outcome_models):
    """Fit on the stored folds, returning arm-specific scores on the overlap sample."""
    spec = baseline.SPEC
    X = baseline.features(m)
    treated = m["treated"].to_numpy(bool)
    observed = m["observed_2024"].to_numpy(bool)
    e = m[f"ps_{spec}"].to_numpy()
    fold = m[f"fold_{spec}"].to_numpy()
    keep = m[f"keep_{spec}"].to_numpy(bool)
    if min((observed & keep & treated).sum(), (observed & keep & ~treated).sum()) < 2:
        raise ValueError("The overlap sample needs observed 2024 outcomes in both payment groups.")

    presence = observed.astype(float)
    mu0, mu1 = outcome_models(X, treated, presence, fold)
    presence_scores = arm_scores(presence, treated, e, mu0, mu1)[keep]

    brand_scores = {}
    for endpoint, column in baseline.OUTCOMES.items():
        # A prescriber outside the 2024 file contributes zero to the sum, and zero
        # to the denominator. Their individual brand share remains undefined.
        contribution = np.where(observed, 100 * m[column].to_numpy(), 0)
        mu0, mu1 = outcome_models(X, treated, contribution, fold)
        brand_scores[endpoint] = arm_scores(contribution, treated, e, mu0, mu1)[keep]
    return presence_scores, brand_scores


def estimate(m, outcome_models):
    """Estimate follow-up and brand-share contrasts on the overlap sample."""
    presence_scores, brand_scores = fit_arm_scores(m, outcome_models)
    unpaid_presence, paid_presence = 100 * presence_scores.T
    followup = contrast((unpaid_presence.mean(), unpaid_presence), (paid_presence.mean(), paid_presence))

    shares = {}
    for endpoint, scores in brand_scores.items():
        means, influence = observed_share(scores, presence_scores)
        shares[endpoint] = [(means[arm], influence[:, arm]) for arm in (0, 1)]

    midpoint = contrast(*shares["mid"])
    lower = contrast(shares["hi"][0], shares["lo"][1])
    upper = contrast(shares["lo"][0], shares["hi"][1])
    m = m.loc[m[f"keep_{baseline.SPEC}"]]
    observed = m["observed_2024"].to_numpy(bool)
    treated = m["treated"].to_numpy(bool)
    midpoint_scores = brand_scores["mid"]
    crude = m.loc[m["observed_2024"]].groupby("treated")[baseline.OUTCOMES["mid"]].mean()
    volume = pd.cut(m["x_log_clms"], [-np.inf, np.log(50), np.log(500), np.inf],
                    labels=["Fewer than 50", "50–499", "500 or more"], right=False)

    return {
        "target": "Prescribers in the 2022 baseline cohort with adequate propensity overlap.",
        "n": len(m),
        "followup_counts": baseline.followup_summary(m),
        "observed_in_partd_2024_pp": followup,
        "brand_share_among_observed_pp": {
            "unadjusted_midpoint": round(float(100 * (crude.loc[True] - crude.loc[False])), 4),
            "midpoint": midpoint,
            "suppression_lower": lower,
            "suppression_upper": upper,
            "suppression_ci_95": [lower["ci_lo"], upper["ci_hi"]],
        },
        "subgroup_midpoint_exploratory": {
            "specialty": subgroup_effects(m["specialty"], treated, observed, midpoint_scores, presence_scores),
            "baseline_claim_volume": subgroup_effects(volume, treated, observed, midpoint_scores, presence_scores),
        },
    }
