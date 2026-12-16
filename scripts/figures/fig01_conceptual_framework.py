# -*- coding: utf-8 -*-
"""Fig. 1  Conceptual policy-to-risk framework.

TOU schedule change -> price-state response -> station-hour alignment ->
cluster max-of-sums peak -> forecast undercoverage -> capacity-risk indicator
-> load-shifting sensitivity. Observed evidence = solid; sensitivity = dashed.
"""
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from _style import set_style, new_fig, save_fig, check_text_fit, INK

set_style()

fig, ax = new_fig(7.2, 3.2)
ax.set_xlim(0, 100)
ax.set_ylim(0, 52)
ax.axis("off")

# (x, y, w, h, title, subtitle, dashed, edge color, fill color)
NODES = [
    (0.8, 31, 14.3, 17, "TOU schedule\nchange",
     "observed seasonal\ntariff transition", False, "#3B6EA5", "#EAF1F8"),
    (16.3, 31, 14.3, 17, "Price-state\nresponse",
     "elasticity \u22121.94\n(SE 0.039,\nt = \u221249.5)", False, "#2A8C8C", "#E6F3F1"),
    (31.8, 31, 14.3, 17, "Station-hour\nalignment",
     "peak hour 11:00\nin all 7 clusters", False, "#2F8F46", "#E7F3E9"),
    (47.3, 31, 14.3, 17, "Cluster max-of-\nsums peak",
     "coincident index\n0.698\u20130.916", False, "#A77B1F", "#F7F0DE"),
    (62.8, 31, 14.3, 17, "Forecast\nundercoverage",
     "53.0%\u201372.2% peak\nunderestimation", False, "#C0503A", "#F9E8E2"),
    (78.3, 31, 14.3, 17, "Capacity-risk\nindicator",
     "peak gaps up to\n574 kWh (P90)", False, "#8E4A7B", "#F3E8EF"),
    (74.5, 4.5, 24.5, 15, "Load-shifting sensitivity\nscenarios",
     "\u221212.5% to \u221216.7% mean\npeak (20% shift, 2-h offset)", True, "#6B5A9A", "#EFEAF6"),
]

pairs = []
for i, (x, y, w, h, title, sub, dashed, ec, fc) in enumerate(NODES, start=1):
    ax.add_patch(FancyBboxPatch(
        (x + 0.35, y - 0.35), w, h, boxstyle="round,pad=0.55,rounding_size=1.4",
        fc="#5A5A5A", ec="none", lw=0, alpha=0.16, zorder=1))
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.55,rounding_size=1.4",
        fc=fc, ec=ec, lw=1.35, ls=("--" if dashed else "-"), zorder=2)
    ax.add_patch(box)
    ax.add_patch(Circle((x + 2.0, y + h - 2.2), 1.35, facecolor=ec,
                        edgecolor="white", lw=0.6, zorder=5))
    ax.text(x + 2.0, y + h - 2.2, str(i), ha="center", va="center",
            fontsize=6.8, color="white", fontweight="bold", zorder=6)
    ax.plot([x + 4.0, x + w - 1.2], [y + h - 2.1, y + h - 2.1],
            color=ec, lw=1.2, alpha=0.7, zorder=4, solid_capstyle="round")
    t = ax.text(x + w / 2, y + h - 3.6, title, ha="center", va="top",
                fontsize=7.6, fontweight="bold", color=INK, zorder=5,
                linespacing=1.22)
    s = ax.text(x + w / 2, y + 1.5, sub, ha="center", va="bottom",
                fontsize=6.7, color="#3D3D3D", zorder=5, linespacing=1.22)
    pairs.extend([(box, t), (box, s)])

# observed pipeline arrows
for x0, x1 in [(15.2, 16.3), (30.7, 31.8), (46.2, 47.3), (61.7, 62.8), (77.2, 78.3)]:
    ax.add_patch(FancyArrowPatch((x0, 39.5), (x1, 39.5), arrowstyle="-|>",
                                 mutation_scale=10, lw=1.15, color="#4A4A4A", zorder=1))
# policy question -> scenario (dashed to match the scenario card)
ax.add_patch(FancyArrowPatch((85.45, 31.2), (85.45, 19.9), arrowstyle="-|>",
                             mutation_scale=10, lw=1.15, color="#4A4A4A",
                             ls=(0, (4, 2.5)), zorder=1))
ax.text(86.6, 25.2, "policy\nquestion", ha="left", va="center", fontsize=6.9,
        color="#555555", linespacing=1.25)

# legend and note
ax.add_patch(FancyBboxPatch((1.0, 7.3), 1.7, 1.7, boxstyle="round,pad=0.15",
                            fc="#EAF1F8", ec="#3B6EA5", lw=1.1, zorder=3))
ax.text(3.3, 8.15, "observed evidence", fontsize=7.4, va="center", color=INK)
ax.add_patch(FancyBboxPatch((24.0, 7.3), 1.7, 1.7, boxstyle="round,pad=0.15",
                            fc="#EFEAF6", ec="#6B5A9A", lw=1.1, ls="--", zorder=3))
ax.text(26.3, 8.15, "energy-conserving scenario", fontsize=7.4, va="center", color=INK)
ax.text(1.0, 4.5,
        "Observed evidence is linked to the capacity target; the dashed card is a policy sensitivity, not an observed intervention.",
        fontsize=6.6, color="#666666", style="italic")

check_text_fit(fig, pairs)
save_fig(fig, "fig01_conceptual_framework")
print("fig01 ok")
