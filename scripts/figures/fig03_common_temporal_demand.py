# -*- coding: utf-8 -*-
"""Fig. 3  Common temporal demand in the primary data.

(a) PC1 variance share per cluster (analysis window 2025-09-01..2026-08-31).
(b) Distribution of station-level R2 against the common factor, per cluster.
Reads the reproducibility outputs of 02_common_factor.py.
"""
import numpy as np
import pandas as pd

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    CLUSTER_COLORS, CLUSTER_ORDER, REF, INK, FULLW)
from _data import REPRO

set_style()
pc = pd.read_csv(REPRO / "common_factor_pc1.csv").set_index("cluster").loc[CLUSTER_ORDER]
r2_lo = pd.read_csv(REPRO / "common_factor_station_r2.csv")

fig, (ax1, ax2) = new_fig(FULLW, 2.7, 1, 2, width_ratios=[1, 1.35])

# ---- (a) PC1 share ----
x = np.arange(len(CLUSTER_ORDER))
ax1.bar(x, pc["pc1_share"] * 100, width=0.62,
        color=[CLUSTER_COLORS[c] for c in CLUSTER_ORDER],
        edgecolor=INK, lw=0.6, zorder=3)
for xi, v in zip(x, pc["pc1_share"] * 100):
    ax1.text(xi, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.6, color=INK,
             zorder=5, bbox=dict(fc="white", ec="none", pad=0.6))
mean_share = pc["pc1_share"].mean() * 100
ax1.axhline(mean_share, color=REF, lw=1.0, ls=(0, (4, 3)), zorder=2)
ax1.plot([-0.5, -0.05], [97, 97], color=REF, lw=1.0, ls=(0, (4, 3)), clip_on=False)
ax1.text(0.05, 97, f"mean {mean_share:.1f}%", fontsize=7.4, color=REF,
         ha="left", va="center")
ax1.set_xticks(x)
ax1.set_xticklabels(CLUSTER_ORDER)
ax1.set_ylim(0, 102)
ax1.set_ylabel("Weekly PC1 variance share (%)")
light_grid(ax1)
panel_label(ax1, "a")

# ---- (b) station R2 ----
for i, c in enumerate(CLUSTER_ORDER):
    r2 = r2_lo.loc[r2_lo.cluster == c, "station_r2"].to_numpy()
    jitter = np.random.default_rng(100 + i).uniform(-0.14, 0.14, len(r2))
    ax2.scatter(i + jitter, r2, s=16, c=CLUSTER_COLORS[c], alpha=0.55,
                edgecolors="none", zorder=3)
    ax2.plot([i - 0.22, i + 0.22], [np.median(r2)] * 2, color=INK, lw=1.6, zorder=4)
ax2.set_xticks(range(len(CLUSTER_ORDER)))
ax2.set_xticklabels(CLUSTER_ORDER)
ax2.set_ylim(0, 1.02)
ax2.set_ylabel("Station-level R\u00b2 vs common factor")
light_grid(ax2)
panel_label(ax2, "b")

fig.suptitle("Weekly common-component share and station-level coverage", fontsize=10,
             fontweight="bold", color=INK, x=0.5)
save_fig(fig, "fig03_common_temporal_demand")
print("fig03 ok")
