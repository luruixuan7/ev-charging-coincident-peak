# -*- coding: utf-8 -*-
"""Supplementary Fig. S1  Optional 3D view of seasonal coincidence.

This is a visual supplement to Fig. 7(a), not a replacement for the 2D
annotated heatmap. Bars are seasonal means of the daily coincident index for
the seven clusters; the vertical axis starts at zero.
"""
import numpy as np
import matplotlib.pyplot as plt

from _style import set_style, save_fig, CLUSTER_ORDER, SEASON_ORDER, FULLW
from _data import daily_peak_metrics

set_style()
dm = daily_peak_metrics()
season_mean = (
    dm.groupby(["cluster_id", "season"])["coincident_index"].mean()
    .unstack()
    .loc[CLUSTER_ORDER, SEASON_ORDER]
)

SEASON_COLORS = {
    "winter": "#3B6EA5",
    "spring": "#5A9E57",
    "summer": "#D45B4A",
    "autumn": "#D8A23A",
}

fig = plt.figure(figsize=(FULLW, 3.35), constrained_layout=True)
ax = fig.add_subplot(111, projection="3d")

for i, cluster in enumerate(CLUSTER_ORDER):
    for j, season in enumerate(SEASON_ORDER):
        z = season_mean.loc[cluster, season]
        ax.bar3d(j - 0.27, i - 0.27, 0.0, 0.54, 0.54, z,
                 color=SEASON_COLORS[season], shade=True,
                 edgecolor="white", linewidth=0.25, alpha=0.96)

ax.set_xticks(np.arange(len(SEASON_ORDER)))
ax.set_xticklabels([s.capitalize() for s in SEASON_ORDER])
ax.set_yticks(np.arange(len(CLUSTER_ORDER)))
ax.set_yticklabels(CLUSTER_ORDER)
ax.set_zlim(0, 1)
ax.set_zlabel("Mean coincident index", labelpad=6)
ax.view_init(elev=27, azim=-58)
ax.set_title("Seasonal and cluster coincidence (3D view)", pad=2)
ax.grid(True)
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor((1, 1, 1, 0.85))

save_fig(fig, "figS1_3d_seasonal_coincidence")
print("figS1 ok")
