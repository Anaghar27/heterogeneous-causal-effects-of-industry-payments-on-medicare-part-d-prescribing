"""Build reports/report/pipeline_report.pdf from the revised Medicare analysis."""
import datetime as dt
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from config import LOGS, PROJECT
from report_versions import archive_outputs

OUT = PROJECT / "reports" / "report"
FIG_REVISED = PROJECT / "reports" / "figures" / "model" / "baseline"
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c3c2b7"

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=16, leading=20,
                    textColor=INK, spaceBefore=6, spaceAfter=8)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12, leading=15,
                    textColor=INK, spaceBefore=10, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=INK,
                   alignment=TA_LEFT, spaceAfter=6)
SMALL = ParagraphStyle("S", parent=P, fontSize=8, leading=10.5, textColor=INK2)
CELL = ParagraphStyle("C", parent=P, fontSize=7.5, leading=9.5, spaceAfter=0)
CELLB = ParagraphStyle("CB", parent=CELL, fontName="Helvetica-Bold")
TITLE = ParagraphStyle("T", parent=H1, fontSize=22, leading=27, spaceAfter=6)


def load(name):
    return json.loads((LOGS / name).read_text(encoding="utf-8"))


def p(text):
    return Paragraph(text, P)


def bullets(items):
    return ListFlowable([ListItem(Paragraph(t, P), leftIndent=10) for t in items], bulletType="bullet",
                        start="-", leftIndent=12, bulletFontSize=9)


def table(df, widths):
    data = [[Paragraph(str(c), CELLB) for c in df.columns]]
    for row in df.itertuples(index=False):
        data.append([Paragraph(fmt(v), CELL) for v in row])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor(RULE)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor(RULE)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f7f5")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))
    return KeepTogether([t, Spacer(1, 8)])


def fmt(v):
    return f"{v:,}" if isinstance(v, int) else str(v)


def fig(path, caption, width=6.5):
    w, h = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width * inch, height=width * inch * h / w)
    return KeepTogether([img, Paragraph(caption, SMALL), Spacer(1, 10)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor(INK2))
    canvas.drawString(0.8 * inch, 0.5 * inch, "Industry payments and Part D brand prescribing")
    canvas.drawRightString(7.7 * inch, 0.5 * inch, f"page {doc.page}")
    canvas.restoreState()


def point_range(lo, hi):
    return f"{lo:+.2f} to {hi:+.2f}"


def contrast_ci(result):
    return f"{result['est']:+.2f} ({point_range(result['ci_lo'], result['ci_hi'])})"


def suppression_range(brand):
    return point_range(brand["suppression_lower"]["est"], brand["suppression_upper"]["est"])


def revised_summary(results):
    dr = results["baseline_causal_dr"]
    ps = results["baseline_propensity"]["baseline"]
    brand = dr["brand_share_among_observed_pp"]
    findings = [
        f"The study follows <b>{ps['n']:,} prescribers</b> who appeared in 2022 Medicare Part D and had no recorded "
        f"2022 General Payment. It compares 2024 prescribing by 2023 payment status using only 2022 adjustment variables. "
        f"The comparison retains <b>{dr['n']:,}</b> prescribers with comparable payment probabilities.",
        f"The adjusted difference in 2024 brand-name claim share was <b>{contrast_ci(brand['midpoint'])} percentage "
        f"points</b> using midpoint values for hidden claims (95% confidence interval in parentheses). The estimated "
        f"range allowing for hidden claims was <b>{suppression_range(brand)} points</b>.",
        f"The adjusted difference in appearing in the 2024 Part D file was <b>"
        f"{contrast_ci(dr['observed_in_partd_2024_pp'])} points</b>. Brand share is estimated among prescribers who would "
        "appear under each payment scenario, and the composition of those groups can differ.",
    ]
    if sensitivity := results.get("baseline_sensitivity"):
        strength = sensitivity["equal_strength_to_include_zero"]
        findings.append(f"In the sensitivity analysis, an omitted factor with <b>{strength:.2%}</b> strength on both "
                        "the outcome and payment-weight scales could bring the midpoint to zero under worst-case alignment.")
    if explain := results.get("baseline_explainability"):
        ranking = explain["heldout_ranking"]["highest_minus_lowest_pp"]
        findings.append(f"On a held-out sample, the highest and lowest predicted bands differed by "
                        f"<b>{contrast_ci(ranking)} points</b>. Differences in the size of the estimates remain exploratory.")
    if practice := results.get("baseline_practice_size"):
        gap = practice["practice_size_gap_pp"]
        findings.append(f"The midpoint estimate was <b>{gap['midpoint']['est']:+.2f} points</b> higher for prescribers with "
                        f"fewer than 50 claims than for those with 500 or more claims in 2022. Allowing for hidden claims "
                        f"put the gap between <b>{point_range(*gap['suppression_range'])} points</b>.")
    return findings


def primary_results(dr, propensity, balance):
    ps = propensity["baseline"]
    brand = dr["brand_share_among_observed_pp"]
    present = dr["observed_in_partd_2024_pp"]
    followup = []
    for label, counts in dr["followup_counts"].items():
        followup.append([label.title(), propensity["followup_before_trimming"][label]["eligible"], counts["eligible"],
                         counts["observed_2024"], counts["absent_2024"],
                         f"{counts['observed_2024'] / counts['eligible']:.1%}"])
    outcomes = []
    for name, values in (("2024 Part D presence", present), ("Brand-name claim share, midpoint", brand["midpoint"])):
        outcomes.append([name, f"{values['unpaid']:.2f}%", f"{values['paid']:.2f}%", contrast_ci(values)])
    model = {"lr": "logistic regression", "lr_cal": "calibrated logistic regression",
             "gb": "gradient boosting", "gb_cal": "calibrated gradient boosting"}[ps["primary"]]
    metric = ps["metrics"][ps["primary"]]
    s = [PageBreak(), Paragraph("1. Revised cohort and main results", H1),
         p("The study links CMS Open Payments to Medicare Part D using the prescriber's National Provider Identifier. "
           "It starts with individual prescribers in the 2022 Part D file who had no recorded General Payment that year. "
           "Exposure is any positive 2023 General Payment. Adjustment uses 2022 prescribing, prescriber and patient characteristics."),
         p(f"The selected payment model used {model} and had an AUC of {metric['auc']:.3f} on held-out folds. "
           f"The overlap rule trims payment probabilities below {ps['crump_alpha']:.2%} and above {1 - ps['crump_alpha']:.2%}. "
           f"It removed {ps['pct_trimmed_crump']:.2f}% of the cohort."),
         table(pd.DataFrame(followup, columns=["2023 payment", "Eligible in 2022", "Retained", "In 2024 file", "Absent in 2024", "% in 2024"]),
               widths=[1.05 * inch, 1.1 * inch, 1.0 * inch, 1.1 * inch, 1.15 * inch, 1.0 * inch])]
    if balance:
        summary = balance["baseline"]["summary"]
        s.append(p(f"In the retained cohort, the largest standardized difference across the measured covariates fell from "
                   f"{summary['unweighted']['max_abs_smd']:.3f} before weighting to "
                   f"{summary['IPW (trimmed)']['max_abs_smd']:.3f} after weighting."))
    s.extend([
        Paragraph("Adjusted differences", H2),
        p("Doubly robust estimates combine the payment model and outcome models fit on separate folds from the records "
          "they predict. Brand share under each payment scenario divides the expected contribution from observed prescribers "
          "by the probability of appearing under that scenario. Prescribers absent in 2024 contribute to the presence estimate "
          "and have undefined individual brand share. Observed prescribers with wide claim bounds remain in the analysis."),
        table(pd.DataFrame(outcomes, columns=["2024 outcome", "Unpaid", "Paid", "Paid minus unpaid, points (95% CI)"]),
              widths=[2.1 * inch, 0.8 * inch, 0.8 * inch, 2.7 * inch]),
        fig(FIG_REVISED / "c01_brand_share.png", "The midpoint interval reflects sampling uncertainty. The wider range "
            "allows hidden claim counts to vary in opposite directions in the paid and unpaid groups.", 5.6),
        p(f"The suppression range is <b>{suppression_range(brand)} points</b>. The 95% interval around its estimated "
          f"endpoints is <b>{point_range(*brand['suppression_ci_95'])} points</b>. The direction of the midpoint estimate "
          "is uncertain once hidden claims are allowed to vary."),
    ])
    return s


def robustness_results(sensitivity, forest):
    s = [PageBreak(), Paragraph("2. Sensitivity and model checks", H1)]
    if sensitivity:
        strength = sensitivity["equal_strength_to_include_zero"]
        benchmarks = [[row["omitted_features"], point_range(*row["bounds_pp"])] for row in sensitivity["benchmarks"]]
        s.extend([
            Paragraph("Unmeasured confounding", H2),
            p(f"An omitted factor could bring the midpoint to zero at <b>{strength:.2%}</b> equal strength on the outcome "
              "and payment-weight scales under the most adverse alignment. Outcome strength measures how much residual "
              "variation the factor could explain. Payment-weight strength measures how much the factor could change the "
              "inverse weights used to make the paid and unpaid groups comparable."),
            fig(FIG_REVISED / "c05_unmeasured_confounding.png", "Worst-case bias ranges for the midpoint estimate. These "
                "ranges isolate unmeasured confounding. Sampling uncertainty and hidden claims are assessed separately.", 4.9),
            p("Refitting the models without each baseline feature gives two reference points for how strong an omitted factor could be."),
            table(pd.DataFrame(benchmarks, columns=["Omitted feature used as a benchmark", "Midpoint bias range (points)"]),
                  widths=[3.3 * inch, 3.1 * inch]),
        ])
    if forest:
        s.extend([
            Paragraph("Exploratory causal forest", H2),
            p(f"The forest estimated an average midpoint difference of <b>{forest['ate']:+.2f} points</b> "
              f"(95% CI {point_range(*forest['ate_ci'])}) in {forest['n']:,} overlap-eligible prescribers observed in 2024. "
              "Its target is the observed 2024 sample. The primary analysis estimates a brand-share difference using "
              "the estimated probability of appearing under each payment scenario."),
        ])
    return s


def heterogeneity_results(explain):
    splits = explain["splits"]
    ranking = explain["heldout_ranking"]
    bands = [[row["band"], row["n"], f"{row['mean_prediction_pp']:+.2f}", contrast_ci(row)] for row in ranking["groups"]]
    top_leaf = max(explain["policy_tree"], key=lambda row: row["tree_prediction_pp"])
    overlap = explain["propensity_overlap"]
    return [
        PageBreak(), Paragraph("3. What held up on unseen data", H1),
        p(f"Adjustment models used {splits['adjustment_training']:,} prescribers. The effect model and tree trained on "
          f"{splits['effect_learning_retained']:,} different prescribers, and their predictions were evaluated on "
          f"another {splits['heldout_evaluation_retained']:,}. Effect training and evaluation used estimated "
          f"payment probabilities between {overlap[0]:.0%} and {overlap[1]:.0%}."),
        table(pd.DataFrame(bands, columns=["Predicted band", "Held-out N", "Predicted (points)", "Held-out estimate (95% CI)"]),
              widths=[1.2 * inch, 1.05 * inch, 1.5 * inch, 2.65 * inch]),
        p(f"The highest predicted band exceeded the lowest by <b>{contrast_ci(ranking['highest_minus_lowest_pp'])} points</b> "
          "on held-out data. The observed estimates were closer together than the model predicted."),
        fig(FIG_REVISED / "c06_effect_shap.png", f"SHAP contributions for {explain['shap']['n']:,} held-out prescribers show "
            "which 2022 features drove the model's predictions.", 4.6),
        fig(FIG_REVISED / "c07_policy_tree.png", "The two-level tree summarizes the fitted model and shows the held-out "
            "estimates for its groups.", 4.8),
        p(f"The highest-predicted tree group was defined by {top_leaf['rule']}. Its predicted difference was "
          f"{top_leaf['tree_prediction_pp']:+.2f} points, with a held-out estimate of "
          f"<b>{contrast_ci(top_leaf['estimated_pp'])} points</b>. The held-out interval includes zero."),
    ]


def practice_results(practice):
    gap = practice["practice_size_gap_pp"]
    rows = [[label, contrast_ci(row["brand_share_pp"]["midpoint"]), point_range(*row["brand_share_pp"]["suppression_range"])]
            for label, row in practice["groups"].items()]
    rows.append(["Lower minus higher volume", contrast_ci(gap["midpoint"]), point_range(*gap["suppression_range"])])
    followup = []
    for label, group in practice["groups"].items():
        for arm, row in group["counts"].items():
            followup.append([label, arm.title(), row["eligible"], f"{row['observed_pct']:.1f}%",
                             f"{row['wide_among_observed_pct']:.1f}%"])
    return [
        PageBreak(), Paragraph("4. Practice-size comparison", H1),
        p("Practice size is each prescriber's claim volume in 2022. The comparison uses the same models and overlap rule "
          "as the primary analysis and focuses on the two ends of the volume distribution."),
        table(pd.DataFrame(rows, columns=["2022 claims per prescriber", "Midpoint (95% CI), points", "Suppression range, points"]),
              widths=[2.0 * inch, 2.15 * inch, 2.25 * inch]),
        fig(FIG_REVISED / "c08_practice_size.png", "The suppression range for the gap combines the lower endpoint from "
            "one volume group with the upper endpoint from the other.", 5.6),
        p(f"The 95% interval around the estimated suppression bounds for the gap is "
          f"<b>{point_range(*gap['suppression_ci_95'])} points</b>. Hidden claims allow for a gap in either direction."),
        Paragraph("Follow-up and data quality", H2),
        table(pd.DataFrame(followup, columns=["2022 claims", "2023 payment", "Retained", "In 2024 file", "Wide bounds among observed"]),
              widths=[1.25 * inch, 1.1 * inch, 1.0 * inch, 1.0 * inch, 2.05 * inch]),
        p("Wide bounds span more than 10 percentage points. Lower-volume prescribers appeared less often in the 2024 file "
          "and had wider bounds more often when observed."),
        p(f"The adjusted paid-minus-unpaid difference in 2024 presence was "
          f"{practice['groups']['Fewer than 50']['followup_pp']['est']:+.2f} points for lower-volume prescribers and "
          f"{practice['groups']['500 or more']['followup_pp']['est']:+.2f} points for higher-volume prescribers. "
          "Differences in which prescribers appear can contribute to the estimated brand-share gap."),
    ]


def main():
    required = {"baseline_propensity": "12_propensity.py", "baseline_causal_dr": "15_causal.py dr"}
    for name, command in required.items():
        if not (LOGS / f"{name}.json").is_file():
            raise SystemExit(f"Missing {name}.json. Run python scripts/{command} before building the report.")

    result_names = (*required, "baseline_balance", "baseline_causal_forest", "baseline_sensitivity",
                    "baseline_explainability", "baseline_practice_size")
    results = {name: load(f"{name}.json") for name in result_names if (LOGS / f"{name}.json").is_file()}
    dr = results["baseline_causal_dr"]
    report_type = "Revised analysis and robustness checks"
    title = "Industry Payments and Brand-Name Prescribing in Medicare Part D"
    s = [Spacer(1, 30), Paragraph(title, TITLE),
         Paragraph(f"{report_type} | {dt.date.today():%B %d, %Y}", SMALL),
         Spacer(1, 18), Paragraph("Summary", H2), bullets(revised_summary(results)),
         p("The midpoint estimate is small and positive. Uncertainty from hidden claims, unmeasured confounding "
           "and differences in follow-up limits what the data can say about the direction of the effect.")]
    s.extend(primary_results(dr, results["baseline_propensity"], results.get("baseline_balance")))
    sensitivity = results.get("baseline_sensitivity")
    forest = results.get("baseline_causal_forest")
    if sensitivity or forest:
        s.extend(robustness_results(sensitivity, forest))
    if explain := results.get("baseline_explainability"):
        s.extend(heterogeneity_results(explain))
    if practice := results.get("baseline_practice_size"):
        s.extend(practice_results(practice))
    s.extend([
        Paragraph("Interpretation and scope", H2),
        p("The findings apply to the overlap subset of 2022 prescribers with no recorded 2022 General Payment. "
          "Subgroup estimates are exploratory. Differences in 2024 follow-up can change the composition of the groups "
          "whose brand-name claim shares are compared."),
    ])

    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "pipeline_report.pdf"
    with TemporaryDirectory(dir=OUT) as staging:
        candidate = Path(staging) / out.name
        doc = SimpleDocTemplate(str(candidate), pagesize=letter, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
                                topMargin=0.75 * inch, bottomMargin=0.8 * inch, title=title, subject=report_type)
        doc.build(s, onFirstPage=footer, onLaterPages=footer)
        archive_outputs("11_build_report", out)
        candidate.replace(out)
    print(out)


if __name__ == "__main__":
    main()
