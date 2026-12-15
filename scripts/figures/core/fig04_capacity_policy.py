# -*- coding: utf-8 -*-
"""Core Fig. 4  Capacity risk and load-shifting sensitivity.

(a) Weekly seasonal-naive underestimation and P90 positive gap by cluster;
(b) mean peak reduction across shift fractions and offsets (energy-conserving
scenario).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

from _data import REPRO, counterfactual_summary
from _theme import (set_core_style, save_core, soft_grid, panel_label,
                    CLUSTER_ORDER, CLUSTER_COLORS, NAVY, TEAL, CORAL,
                    MUTED, INK, FULLW)

set_core_style()

cap = pd.read_csv(REPRO / "capacity_weekly_naive_summary.csv")
cap = cap[cap["group"] == "all"].set_index("cluster_id").loc[CLUSTER_ORDER]
cf = counterfactual_summary()
scenario_order = [(0.1, 1), (0.1, 2), (0.2, 1), (0.2, 2), (0.3, 1), (0.3, 2)]
mat = np.array([
    [cf[(cf["cluster_id"] == c) & (np.isclose(cf["fraction_shifted"], f)) &
        (cf["offset_hours"] == h)]["mean_peak_reduction_percent"].iloc[0]
     for f, h in scenario_order]
    for c in CLUSTER_ORDER
])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULLW, 3.95),
                               gridspec_kw={"width_ratios": [1.0, 1.05]},
                               constrained_layout=True)
x = np.arange(len(CLUSTER_ORDER))
cols = [CLUSTER_COLORS[c] for c in CLUSTER_ORDER]

# ---- (a) benchmark miss rate and P90 gap ----
miss = cap["underestimation_rate"].to_numpy() * 100
gap = cap["p90_positive_gap_kwh"].to_numpy()
ax1.bar(x, miss, width=0.66, color=cols, edgecolor="white", lw=0.8, zorder=3)
for xi, v in zip(x, miss):
    ax1.text(xi, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6, color=INK)
ax1.set_xticks(x)
ax1.set_xticklabels(CLUSTER_ORDER)
ax1.set_ylim(0, 65)
ax1.set_ylabel("Test days underestimated (%)")
ax1.set_title("Weekly benchmark: miss rate and gap", pad=6)
soft_grid(ax1, "y", alpha=0.22)
ax1b = ax1.twinx()
ax1b.scatter(x, gap, s=36, color=CORAL, edgecolor="white", lw=0.7, zorder=5,
             label="P90 gap (right)")
ax1b.set_ylim(0, 700)
ax1b.set_ylabel("P90 positive gap (kWh)", color=CORAL)
ax1b.tick_params(axis="y", colors=CORAL)
panel_label(ax1, "a", x=-0.14, y=1.07)

# ---- (b) load-shifting heatmap ----
cmap = LinearSegmentedColormap.from_list(
    "shift", ["#F7F4EC", "#BFD9D3", "#73AFA6", "#1B7F79", "#0B3C49"])
im = ax2.pcolormesh(np.arange(7) - 0.5, np.arange(8) - 0.5, mat,
                    cmap=cmap, vmin=0, vmax=25, shading="flat",
                    edgecolors="white", linewidth=0.45)
cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.02)
cbar.solids.set_rasterized(False)
cbar.set_label("Mean peak reduction (%)", fontsize=7.3)
cbar.ax.tick_params(labelsize=6.8)
for i in range(7):
    for j in range(6):
        v = mat[i, j]
        ax2.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6.7,
                 color="white" if v > 16 else "#263238", zorder=4)
ax2.set_yticks(np.arange(7))
ax2.set_yticklabels(CLUSTER_ORDER)
ax2.set_xticks(np.arange(6))
ax2.set_xticklabels(["1 h", "2 h", "1 h", "2 h", "1 h", "2 h"])
ax2.set_ylim(6.5, -1.25)
ax2.set_xlim(-0.5, 5.5)
ax2.set_xlabel("Shift fraction and offset")
ax2.set_title("Load shifting from observed peak hour", pad=7)
for center, frac in zip([0.5, 2.5, 4.5], ["10% shifted", "20% shifted", "30% shifted"]):
    ax2.text(center, -0.95, frac, ha="center", va="bottom", fontsize=6.8,
             color=MUTED)
ax2.add_patch(Rectangle((2.5, -0.5), 1.0, 7.0, fill=False, ec=CORAL, lw=1.4,
                        ls=(0, (3, 2)), zorder=8, clip_on=False))
panel_label(ax2, "b", x=-0.075, y=1.10)

save_core(fig, "fig04_capacity_policy")
