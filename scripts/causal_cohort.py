"""The revised cohort for the 2023 General Payments analysis."""
import importlib

import numpy as np
import pandas as pd

from config import PROCESSED, PROJECT

eda = importlib.import_module("08_eda")
clean = importlib.import_module("07_clean_features")

SPEC = "baseline"
MODEL = PROCESSED / "baseline_model_2023_2024.parquet"
FIG = PROJECT / "reports" / "figures" / "model" / SPEC
MIN_PROPENSITY = 0.05
NUM = eda.NUM
FLAGS = [c for c in eda.FLAGS if c != "new_in_2024"] + [
    "x_bene_age_missing", "x_risk_score_missing", "x_brand_imputed_22",
]
CAT = eda.CAT
OUTCOMES = {"lo": "y_brand_share_lo", "mid": "y_brand_share", "hi": "y_brand_share_hi"}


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
        "specialty": specialty.where(specialty.map(counts).ge(clean.MIN_SPEC_N), "Other"),
        "region": baseline["Prscrbr_State_Abrvtn"].map(clean.STATE_REGION).fillna("territory_or_other"),
        "ruca_group": clean.ruca_group(baseline["Prscrbr_RUCA"]),
        "x_log_clms": np.log(baseline["Tot_Clms"]),
        "x_log_benes": np.log(baseline["Tot_Benes_imp"].where(baseline["Tot_Benes_imp"].gt(0))),
        "x_log1p_drug_cost_per_clm": np.log1p(baseline["Tot_Drug_Cst"] / baseline["Tot_Clms"]),
        "x_bene_age": baseline["Bene_Avg_Age"],
        "x_risk_score": baseline["Bene_Avg_Risk_Scre"],
        "x_brand_share_22": baseline["brand_share_mid"],
        "x_benes_suppressed": baseline["benes_suppressed"],
        "x_brand_imputed_22": baseline["brnd_imputed"],
    })
    m = m.merge(clean.extra_2022(), on="NPI", how="left", validate="one_to_one")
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
    m["wide_bounds_2024"] = m[OUTCOMES["hi"]].sub(m[OUTCOMES["lo"]]).gt(clean.WIDE_BOUND)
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
