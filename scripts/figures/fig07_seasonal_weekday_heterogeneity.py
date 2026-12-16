# -*- coding: utf-8 -*-
"""Fig. 7  Seasonal and weekday/weekend heterogeneity of the coincident index.

(a) Annotated heatmap: mean daily coincident index by cluster x season
    (warmer = more synchronized peak risk).
(b) Weekday vs weekend mean index per cluster.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from _style import (set_style, new_fig, panel_label, save_fig,
                    CLUSTER_COLORS, CLUSTER_ORDER, SEASON_ORDER, INK, FULLW)
from _data import daily_peak_metrics

set_style()
dm = daily_peak_metrics()

fig, axes = new_fig(FULLW, 2.9, 1, 2, width_ratios=[1.5, 1])
ax, ax2 = axes

# ---- (a) season x cluster heatmap ----
season_means = dm.groupby(["cluster_id", "season"])["coincident_index"].mean().unstack()
season_means = season_means.loc[CLUSTER_ORDER, SEASON_ORDER]
cmap = LinearSegmentedColormap.from_list(
    "risk", ["#1B0C41", "#6A1F7A", "#C43C5A", "#F08A3C", "#F6E27A"])
im = ax.pcolormesh(np.arange(5) - 0.5, np.arange(8) - 0.5, season_means.values,
                   cmap=cmap, vmin=0.65, vmax=0.95, shading="flat",
                   edgecolors="white", linewidth=0.35)
ax.set_xticks(range(4))
ax.set_xlim(-0.5, 3.5)
ax.set_ylim(6.5, -0.5)
ax.set_xticklabels(["Winter", "Spring", "Summer", "Autumn"])
ax.set_yticks(range(7))
ax.set_yticklabels(CLUSTER_ORDER)
for i in range(7):
    for j in range(4):
        v = season_means.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.6,
                color="#FFFFFF" if v < 0.84 else "#151515")
ax.set_xlabel("Season")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("Mean coincident index", fontsize=8)
cbar.solids.set_rasterized(False)
cbar.ax.tick_params(labelsize=7.5)
panel_label(ax, "a")

# ---- (b) weekday vs weekend ----
wd = dm.groupby(["cluster_id", "day_type"])["coincident_index"].mean().unstack()
wd = wd.loc[CLUSTER_ORDER, ["weekday", "weekend"]]
x = np.arange(len(CLUSTER_ORDER))
w = 0.36
b1 = ax2.bar(x - w / 2, wd["weekday"], w, color="#3B6EA5", edgecolor=INK, lw=0.6,
             label="weekday", zorder=3)
b2 = ax2.bar(x + w / 2, wd["weekend"], w, color="#F2B35D", edgecolor=INK, lw=0.6,
             label="weekend", zorder=3)
ax2.set_xticks(x)
ax2.set_xticklabels(CLUSTER_ORDER)
ax2.set_ylim(0.6, 0.99)
ax2.set_ylabel("Mean coincident index")
ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
ax2.grid(axis="y", color="#9AA3AE", lw=0.6, ls=(0, (3, 3)), alpha=0.22)
ax2.set_axisbelow(True)
panel_label(ax2, "b")

save_fig(fig, "fig07_seasonal_weekday_heterogeneity")
print("fig07 ok")
