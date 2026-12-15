# -*- coding: utf-8 -*-
"""Core Fig. 1  Aggregation and the max-of-sums target.

(a) Weekly PC1 shares by cluster; (b) the sum-of-station-peaks overstatement of
the cluster max-of-sums peak. Station-level R2 distributions are in
Supplementary Fig. S12.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _data import REPRO
from _theme import (set_core_style, save_core, soft_grid, panel_label,
                    CLUSTER_ORDER, CLUSTER_COLORS, TEAL, CORAL, MUTED, INK,
                    FULLW)

set_core_style()

pc1 = pd.read_csv(REPRO / "common_factor_pc1.csv").set_index("cluster").loc[CLUSTER_ORDER]
premium = pd.read_csv(REPRO / "aggregation_premium.csv")
premium = premium.sort_values("excess_pct", ascending=True)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULLW, 3.55),
                               gridspec_kw={"width_ratios": [1.0, 1.35]},
                               constrained_layout=True)

# ---- (a) weekly PC1 ----
vals = pc1["pc1_share"].to_numpy() * 100
x = np.arange(len(CLUSTER_ORDER))
cols = [CLUSTER_COLORS[c] for c in CLUSTER_ORDER]
ax1.bar(x, vals, width=0.68, color=cols, edgecolor="white", lw=0.8, zorder=3)
for xi, v in zip(x, vals):
    ax1.text(xi, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, color=INK)
mean_pc1 = float(vals.mean())
ax1.axhline(mean_pc1, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax1.text(-0.38, 101.5, f"mean {mean_pc1:.1f}%", ha="left", va="top",
         fontsize=6.8, color=MUTED)
ax1.set_xticks(x)
ax1.set_xticklabels(CLUSTER_ORDER)
ax1.set_ylim(0, 105)
ax1.set_ylabel("Weekly PC1 variance share (%)")
ax1.set_title("Weekly PC1 share", pad=6)
soft_grid(ax1, "y")
panel_label(ax1, "a", x=-0.15, y=1.07)

# ---- (b) aggregation premium ----
yp = np.arange(len(premium))
for yi, (_, r) in zip(yp, premium.iterrows()):
    a = r["mean_cluster_peak_kwh"]
    b = r["mean_station_peak_sum_kwh"]
    ax2.plot([a, b], [yi, yi], color="#B9C2CC", lw=2.2, zorder=2, solid_capstyle="round")
    ax2.scatter(a, yi, s=52, color=TEAL, edgecolor="white", lw=0.8, zorder=4)
    ax2.scatter(b, yi, s=52, color=CORAL, edgecolor="white", lw=0.8, zorder=4)
    ax2.text(b + 28, yi, f"+{r['excess_pct']:.1f}%", va="center", ha="left",
             fontsize=7.3, color=CORAL, fontweight="bold", zorder=5)
ax2.set_yticks(yp)
ax2.set_yticklabels(premium["cluster_id"])
ax2.set_xlim(780, 2310)
ax2.set_ylim(-0.65, len(premium) - 0.35)
ax2.set_xlabel("Mean peak-hour load (kWh)")
ax2.set_title("Sum-of-peaks overstatement", pad=6)
ax2.grid(axis="x", color="#AEB7C2", lw=0.55, ls=(0, (3, 3)), alpha=0.28, zorder=0)
ax2.set_axisbelow(True)
ax2.scatter([], [], s=44, color=TEAL, edgecolor="white", lw=0.8,
            label="cluster peak (max-of-sums)")
ax2.scatter([], [], s=44, color=CORAL, edgecolor="white", lw=0.8,
            label="sum of station peaks")
ax2.legend(frameon=False, loc="lower left", fontsize=7.0, handletextpad=0.6,
           borderaxespad=0.2)
ax2.text(2270, len(premium) - 0.48, "clusters sorted by overstatement",
         ha="right", va="bottom", fontsize=6.6, color=MUTED)
panel_label(ax2, "b", x=-0.09, y=1.07)

save_core(fig, "fig01_aggregation")
