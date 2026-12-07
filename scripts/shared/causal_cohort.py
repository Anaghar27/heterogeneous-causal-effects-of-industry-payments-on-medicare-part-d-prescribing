"""The revised cohort for the 2023 General Payments analysis."""
import numpy as np
import pandas as pd

from .config import PROCESSED, PROJECT, partd_raw

SPEC = "baseline"
MODEL = PROCESSED / "baseline_model_2023_2024.parquet"
FIG = PROJECT / "reports" / "figures" / "model" / SPEC
MIN_PROPENSITY = 0.05
NUM = ["x_log_clms", "x_log_benes", "x_log1p_drug_cost_per_clm", "x_bene_age", "x_risk_score", "x_brand_share_22",
       "x22_share_female", "x22_share_dual", "x22_share_under65", "x22_opioid_rate"]
FLAGS = ["x_benes_suppressed", "x22_share_female_missing", "x22_share_dual_missing",
         "x22_share_under65_missing", "x22_opioid_rate_missing", "x_bene_age_missing", "x_risk_score_missing",
         "x_brand_imputed_22"]
CAT = ["specialty", "region", "ruca_group"]
OUTCOMES = {"lo": "y_brand_share_lo", "mid": "y_brand_share", "hi": "y_brand_share_hi"}

MIN_SPEC_N = 500
WIDE_BOUND = 0.10
REGION = {
    "Northeast": "CT ME MA NH RI VT NJ NY PA",
    "Midwest": "IL IN MI OH WI IA KS MN MO NE ND SD",
    "South": "DE DC FL GA MD NC SC VA WV AL KY MS TN AR LA OK TX",
    "West": "AZ CO ID MT NV NM UT WY AK CA HI OR WA",
}
STATE_REGION = {s: r for r, ss in REGION.items() for s in ss.split()}
EXTRA_2022 = ["Prscrbr_NPI", "Tot_Benes", "Bene_Feml_Cnt", "Bene_Dual_Cnt", "Bene_Age_LT_65_Cnt", "Opioid_Prscrbr_Rate"]


def ruca_group(x):
    r = pd.to_numeric(x, errors="coerce")
    return pd.cut(r, [0, 3.99, 6.99, 9.99, 10.99], labels=["metro", "micropolitan", "small_town", "rural"]) \
        .astype(str).replace("nan", "unknown")


def extra_2022():
    e = pd.read_csv(partd_raw(2022), usecols=EXTRA_2022, dtype={"Prscrbr_NPI": str})
    e = e.rename(columns={"Prscrbr_NPI": "NPI"})
    out = pd.DataFrame({"NPI": e["NPI"].str.strip()})
    for c, name in [("Bene_Feml_Cnt", "female"), ("Bene_Dual_Cnt", "dual"), ("Bene_Age_LT_65_Cnt", "under65")]:
        out[f"x22_share_{name}"] = e[c] / e["Tot_Benes"]
    out["x22_opioid_rate"] = e["Opioid_Prscrbr_Rate"]
    return out


def build():
    """Select 2022 individual prescribers before attaching treatment or follow-up."""
    baseline = pd.read_parquet(PROCESSED / "partd_by_provider_2022.parquet", columns=[
        "NPI", "Prscrbr_Ent_Cd", "Prscrbr_Type", "Prscrbr_State_Abrvtn", "Prscrbr_RUCA",
        "Tot_Clms", "Tot_Benes_imp", "Tot_Drug_Cst", "Bene_Avg_Age", "Bene_Avg_Risk_Scre",
        "brand_share_mid", "benes_suppressed", "brnd_imputed",
    ])
    history = pd.read_parquet(PROCESSED / "payments_by_npi_2022.parquet", columns=["NPI"])
    baseline = baseline.loc[baseline["Prscrbr_Ent_Cd"].eq("I") & ~baseline["NPI"].isin(history["NPI"])].copy()
    if baseline.empty or not baseline["NPI"].is_unique or not baseline["Tot_Clms"].gt(0).all():
        raise ValueError("The 2022 cohort must have unique prescribers and positive baseline claim counts.")

    specialty = baseline["Prscrbr_Type"].fillna("Unknown")
    counts = specialty.value_counts()
    m = pd.DataFrame({
        "NPI": baseline["NPI"],
        "specialty": specialty.where(specialty.map(counts).ge(MIN_SPEC_N), "Other"),
        "region": baseline["Prscrbr_State_Abrvtn"].map(STATE_REGION).fillna("territory_or_other"),
        "ruca_group": ruca_group(baseline["Prscrbr_RUCA"]),
        "x_log_clms": np.log(baseline["Tot_Clms"]),
        "x_log_benes": np.log(baseline["Tot_Benes_imp"].where(baseline["Tot_Benes_imp"].gt(0))),
        "x_log1p_drug_cost_per_clm": np.log1p(baseline["Tot_Drug_Cst"] / baseline["Tot_Clms"]),
        "x_bene_age": baseline["Bene_Avg_Age"],
        "x_risk_score": baseline["Bene_Avg_Risk_Scre"],
        "x_brand_share_22": baseline["brand_share_mid"],
        "x_benes_suppressed": baseline["benes_suppressed"],
        "x_brand_imputed_22": baseline["brnd_imputed"],
    })
    m = m.merge(extra_2022(), on="NPI", how="left", validate="one_to_one")
    m[NUM] = m[NUM].replace([np.inf, -np.inf], np.nan)
    for column in NUM:
        if f"{column}_missing" in FLAGS:
            m[f"{column}_missing"] = m[column].isna()

    payments = pd.read_parquet(PROCESSED / "payments_by_npi_2023.parquet", columns=["NPI", "total_payment_usd"])
    m = m.merge(payments, on="NPI", how="left", validate="one_to_one")
    m["treated"] = m.pop("total_payment_usd").fillna(0).gt(0)

    outcome_names = {f"brand_share_{endpoint}": column for endpoint, column in OUTCOMES.items()}
    followup = pd.read_parquet(PROCESSED / "partd_by_provider_2024.parquet", columns=["NPI", *outcome_names])
    m = m.merge(followup.rename(columns=outcome_names), on="NPI", how="left", validate="one_to_one", indicator=True)
    m["observed_2024"] = m.pop("_merge").eq("both")
    lo, midpoint, hi = (m.loc[m["observed_2024"], column] for column in OUTCOMES.values())
    if not (lo.ge(0) & lo.le(midpoint) & midpoint.le(hi) & hi.le(1)).all():
        raise ValueError("The 2024 Part D file contains invalid observed brand-share bounds.")
    m["wide_bounds_2024"] = m[OUTCOMES["hi"]].sub(m[OUTCOMES["lo"]]).gt(WIDE_BOUND)
    return m


def features(m):
    """Select only 2022 measurements and baseline missingness indicators."""
    X = m[NUM + FLAGS + CAT].copy()
    X[FLAGS] = X[FLAGS].astype(float)
    for column in CAT:
        X[column] = X[column].astype("category")
    return X


def followup_summary(m):
    counts = {}
    for treatment, label in ((False, "unpaid"), (True, "paid")):
        arm = m.loc[m["treated"].eq(treatment)]
        observed = int(arm["observed_2024"].sum())
        counts[label] = {
            "eligible": len(arm),
            "observed_2024": observed,
            "absent_2024": len(arm) - observed,
            "wide_bounds_2024": int(arm["wide_bounds_2024"].sum()),
        }
    return counts
