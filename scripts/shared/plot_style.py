"""Shared Matplotlib style and labels for the analysis figures."""
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# reference palette (light), validated: slots 1-4 pass adjacent CVD checks
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
PAID, UNPAID, AQUA = "#2a78d6", "#eb6834", "#1baf7a"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titlesize": 12, "axes.titleweight": "semibold", "legend.frameon": False, "lines.linewidth": 2, "axes.axisbelow": True,
})

LABEL = {
    "x_log_clms": "log total claims", "x_log_benes": "log beneficiaries", "x_log1p_drug_cost_per_clm": "log cost per claim",
    "x_bene_age": "patient mean age", "x_risk_score": "patient risk score", "x_brand_share_22": "brand share 2022",
    "x22_share_female": "share female patients", "x22_share_dual": "share dual-eligible",
    "x22_share_under65": "share under 65", "x22_opioid_rate": "opioid prescribing rate",
    "Student in an Organized Health Care Education/Training Program": "Student / trainee",
}

def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK2, fontsize=9, va="bottom")


def pct_axis(ax, axis="y"):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)
