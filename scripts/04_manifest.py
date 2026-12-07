"""Step 04: record raw-file checksums and row counts at each step in data/README.md.

Run after step 03 and before deleting raw files. Each run verifies the files
present in Downloads and preserves the original hash if a file has changed.
"""
import hashlib
import json
import sys

import numpy
import pandas
import pyarrow
import pyarrow.parquet as pq

from shared import causal_cohort as baseline
from shared.config import (
    INTERIM, LOGS, PARTD_YEARS, PAYMENT_YEARS, PROCESSED, PROJECT, partd_raw, payments_raw,
)

SOURCES = {
    "payments": "https://openpaymentsdata.cms.gov (Datasets > General Payment Data, program year {y})",
    "partd": "https://data.cms.gov (Medicare Part D Prescribers - by Provider, data year {y})",
}


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(block):
            h.update(b)
    return h.hexdigest()


def mb(n):
    return f"{n / 1e6:,.1f} MB"


def main():
    checks_path = LOGS / "raw_checksums.json"
    saved_checks = json.loads(checks_path.read_text(encoding="utf-8")) if checks_path.exists() else {}
    raw = [("payments", y, payments_raw(y)) for y in PAYMENT_YEARS] + [("partd", y, partd_raw(y)) for y in PARTD_YEARS]
    checks = {path.name: saved_checks[path.name] for _, _, path in raw if path.name in saved_checks}
    for _, _, path in raw:
        if not path.is_file():
            continue  # Keep the last verified record for a removed file.

        print(f"hashing {path.name} ...", flush=True)
        current = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        recorded = checks.get(path.name)
        if recorded is not None:
            original = recorded.get("original", {"bytes": recorded["bytes"], "sha256": recorded["sha256"]})
            if current != original:
                print(f"  {path.name} differs from the original recorded file.", flush=True)
            if "original" in recorded or current != original:
                current["original"] = original
        checks[path.name] = current

    L = ["# Data", "",
         "The pipeline reads the downloaded CMS files from `~/Downloads`. The derived files are stored locally in",
         "git-ignored `data/interim/` and `data/processed/` directories. Regenerate them with the following commands.", "",
         "```", "pip install -r requirements.txt",
         *[f"python scripts/01_reduce_payments.py {y}" for y in PAYMENT_YEARS],
         "python scripts/02_reduce_partd.py all", "python scripts/03_propensity.py",
         "python scripts/04_manifest.py", "```", "",
         f"Built with Python {sys.version.split()[0]}, pandas {pandas.__version__}, pyarrow {pyarrow.__version__}, "
         f"numpy {numpy.__version__}.", "",
         "## Raw inputs", "",
         "The SHA-256 column shows the most recently verified checksum for each file. "
         "The original checksum is also shown when a change has been recorded.", "",
         "| File | Size | SHA-256 | Original SHA-256 | Source |", "|---|---|---|---|---|"]
    for kind, y, p in raw:
        c = checks.get(p.name, {})
        original = c.get("original")
        original_hash = f"`{original['sha256']}`" if original else "—"
        L.append(f"| `{p.name}` | {mb(c.get('bytes', 0))} | `{c.get('sha256', 'n/a')}` | "
                 f"{original_hash} | {SOURCES[kind].format(y=y)} |")

    L += ["", "## Step 01: Open Payments General Payments -> one row per NPI", "",
          "Kept physicians and non-physician practitioners; dropped teaching hospitals and rows without a valid 10-digit NPI.",
          "`payment_count` = number of payment records; `total_payment_usd` = sum of `Total_Amount_of_Payment_USDollars`.", "",
          "| Year | Raw rows | Dropped: teaching hospital | Dropped: no/invalid NPI | Rows kept | USD kept | NPIs out | Slim rows file | NPI file |",
          "|---|---|---|---|---|---|---|---|---|"]
    outputs = []
    for y in PAYMENT_YEARS:
        s = json.loads((LOGS / f"payments_{y}.json").read_text())
        L.append(f"| {y} | {s['rows_raw']:,} | {s['dropped_non_clinician']:,} | {s['dropped_bad_npi']:,} | {s['rows_kept']:,} | "
                 f"${s['usd_kept']:,.0f} | {s['npis_out']:,} | `interim/{s['slim_rows_file']}` ({mb(s['slim_bytes'])}) | "
                 f"`processed/{s['agg_file']}` ({mb(s['agg_bytes'])}) |")
        outputs.extend((INTERIM / s["slim_rows_file"], PROCESSED / s["agg_file"]))

    L += ["", "## Step 02: Part D Prescribers by Provider -> one row per NPI", "",
          "Blank brand cells are CMS suppression (`*` = 1-10 claims, `#` = counter-suppressed), never zero. Using",
          "Tot = Brand + Generic + Other (verified exactly on fully reported rows), each blank brand cell gets",
          "`Brnd_Tot_Clms_lo/_hi` bounds and a midpoint `Brnd_Tot_Clms_mid`; `brnd_imputed` flags these rows.",
          "Blank `Tot_Benes` means 1-10; `Tot_Benes_imp` = 5.5 with flag `benes_suppressed`.", "",
          "| Year | Rows (= NPIs) | Brand suppressed | Mean bound width (claims) | Tot_Benes suppressed | Output |",
          "|---|---|---|---|---|---|"]
    for y in PARTD_YEARS:
        s = json.loads((LOGS / f"partd_{y}.json").read_text())
        L.append(f"| {y} | {s['rows_out']:,} | {100 * s['brnd_imputed_share']:.1f}% | "
                 f"{s['brnd_clms_bound_width_imputed']['mean']:.1f} | {100 * s['benes_suppressed_share']:.1f}% | "
                 f"`processed/{s['out_file']}` ({mb(s['out_bytes'])}) |")
        outputs.append(PROCESSED / s["out_file"])

    propensity = json.loads((LOGS / "baseline_propensity.json").read_text(encoding="utf-8"))
    L += ["", "## Step 03: Study cohort and follow-up", "",
          "The modeling table starts with 2022 individual Part D prescribers who had no recorded 2022 General Payment.",
          "A positive 2023 payment defines exposure. 2024 prescribing outcomes are missing for prescribers absent from",
          "the 2024 file. All model features come from 2022.", "",
          "| Sample | Eligible or retained | Paid in 2023 | Present in 2024 | Absent in 2024 |",
          "|---|---|---|---|---|"]
    for label, key in (("Before trimming", "followup_before_trimming"), ("After trimming", "followup_after_trimming")):
        counts = propensity[key]
        size = sum(arm["eligible"] for arm in counts.values())
        observed = sum(arm["observed_2024"] for arm in counts.values())
        L.append(f"| {label} | {size:,} | {counts['paid']['eligible']:,} | {observed:,} | {size - observed:,} |")

    outputs.append(baseline.MODEL)
    L += ["", "## Files", "", "| File | Rows | Columns |", "|---|---|---|"]
    for path in sorted(outputs):
        md = pq.read_metadata(path)
        L.append(f"| `{path.relative_to(PROJECT / 'data').as_posix()}` | {md.num_rows:,} | {md.num_columns} |")
    checks_path.write_text(json.dumps(checks, indent=2), encoding="utf-8")
    (PROJECT / "data" / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
