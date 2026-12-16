# -*- coding: utf-8 -*-
"""Fig. 2  Data construction and privacy boundary.

Private source -> cleaning -> aggregation -> anonymization -> released tables ->
cluster analysis; external branches (external district and public single-series benchmarks).
"""
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from _style import set_style, new_fig, save_fig, check_text_fit, INK

set_style()
fig, ax = new_fig(7.2, 3.7)
ax.set_xlim(0, 100)
ax.set_ylim(0, 58)
ax.axis("off")

pairs = []


def card(x, y, w, h, title, sub, ec, fc, number=None, dashed=False, fs=7.8, ss=6.8):
    ax.add_patch(FancyBboxPatch(
        (x + 0.35, y - 0.35), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
        fc="#5A5A5A", ec="none", lw=0, alpha=0.16, zorder=1))
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.2",
        fc=fc, ec=ec, lw=1.3, ls=("--" if dashed else "-"), zorder=2)
    ax.add_patch(box)
    if number is not None:
        ax.add_patch(Circle((x + 2.0, y + h - 2.1), 1.25, facecolor=ec,
                            edgecolor="white", lw=0.6, zorder=5))
        ax.text(x + 2.0, y + h - 2.1, str(number), ha="center", va="center",
                fontsize=6.6, color="white", fontweight="bold", zorder=6)
        ax.plot([x + 3.8, x + w - 1.0], [y + h - 2.0, y + h - 2.0],
                color=ec, lw=1.15, alpha=0.7, zorder=4, solid_capstyle="round")
    t = ax.text(x + w / 2, y + h - (3.4 if number is not None else 1.8), title,
                ha="center", va="top", fontsize=fs, fontweight="bold", color=INK,
                zorder=5, linespacing=1.2)
    s = ax.text(x + w / 2, y + 1.2, sub, ha="center", va="bottom", fontsize=ss,
                color="#3D3D3D", zorder=5, linespacing=1.2)
    pairs.extend([(box, t), (box, s)])
    return box


def arrow(x0, y0, x1, y1, dashed=False):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10, lw=1.1,
        color="#4A4A4A", ls=(0, (3, 2.2)) if dashed else "-", zorder=1))


# main pipeline
card(0.5, 42, 17.0, 14.0, "Transaction\nsource",
     "809,920 cleaned orders\n2025-08-30 \u2192 2026-08-31\n56 stations, 7 groups",
     "#3B6EA5", "#EAF1F8", 1, fs=7.6, ss=6.7)
card(18.9, 42, 17.0, 14.0, "Quality\nchecks",
     "coverage, non-negative\nenergy, daily\u2194hourly\nenergy identity",
     "#5C7A99", "#EEF2F6", 2, fs=7.6, ss=6.7)
card(37.3, 42, 17.0, 14.0, "Aggregation",
     "station\u2013hour rows\nstation\u2013day rows",
     "#2F8F7E", "#E7F4F1", 3, fs=7.6, ss=6.9)
card(55.7, 42, 17.0, 14.0, "Anonymization",
     "synthetic station &\ncluster IDs; names, plates,\nuser IDs, locations removed",
     "#8A5A9A", "#F3ECF7", 4, fs=7.6, ss=6.7)
card(74.1, 42, 17.0, 14.0, "Released analysis\ntables",
     "243,856 station-hour rows\n17,860 station-day rows\n21,243,842 kWh total",
     "#2F7D45", "#E8F3EA", 5, fs=7.4, ss=6.7)

for x in [17.5, 35.9, 54.3, 72.7]:
    arrow(x, 49.0, x + 1.4, 49.0)

# privacy boundary
ax.add_patch(FancyBboxPatch((73.1, 40.6), 0.9, 16.8, boxstyle="square,pad=0",
                            fc="#B03A2E", ec="none", alpha=0.10, zorder=0))
ax.plot([73.55, 73.55], [41.4, 57.2], color="#B03A2E", lw=1.0, ls=(0, (4, 3)), zorder=6)
ax.text(73.55, 57.6, "privacy boundary", fontsize=7.4, color="#B03A2E",
        ha="center", va="bottom", fontweight="bold")

# analysis stage
card(62.0, 20.0, 37.5, 14.0, "Cluster-level analysis\n(released tables only)",
     "weekly co-movement \u00b7 coincidence index \u00b7 TOU response\nforecast-risk comparison \u00b7 conformal calibration \u00b7 scenarios",
     "#2F7D45", "#E8F3EA", fs=7.6, ss=6.7)
arrow(82.5, 42.0, 82.5, 34.2)

# external branches
card(0.5, 23.0, 30.0, 14.0, "External validation \u00b7\nexternal district aggregate",
     "anonymized district/site aggregates\n(district-hour rows)",
     "#C27A2C", "#FBF1E6", fs=7.5, ss=6.7)
card(0.5, 6.5, 30.0, 14.0, "External validation \u00b7\npublic single series",
     "10 public hourly benchmark series\nordinary single-series forecasting checks only",
     "#B56A2A", "#FCF1E8", fs=7.5, ss=6.7)

ax.plot([30.7, 61.6], [30.0, 30.0], color="#4A4A4A", lw=1.0, ls=(0, (2.5, 2)), zorder=1)
ax.add_patch(FancyArrowPatch((61.4, 30.0), (61.8, 30.0), arrowstyle="-|>",
                             mutation_scale=10, lw=1.0, color="#4A4A4A", zorder=1))
ax.text(46.0, 32.2, "external checks feed the boundary claims", fontsize=6.7,
        ha="center", va="center", color="#555555")

ax.text(50.0, 2.0,
        "No raw orders, license plates, station names, customer IDs or coordinates enter the released data.  Analysis window: 2025-09-01 \u2192 2026-08-31 (365 days).",
        fontsize=6.8, ha="center", va="center", color="#666666", style="italic")

check_text_fit(fig, pairs)
save_fig(fig, "fig02_data_pipeline")
print("fig02 ok")
