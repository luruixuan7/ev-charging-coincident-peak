# -*- coding: utf-8 -*-
"""Fig. 10  Cluster-by-method heatmap of peak underestimation rates.

Rows = clusters; columns = weekly seasonal-naive capacity benchmark (Table 8),
Direct Q90 and Peak-targeted CQR (leave-one-cluster protocol).  Shows the
risk is spread across clusters: the weekly benchmark misses on about half the
test days in every cluster, and the calibrated procedures reduce it to near
the 10% target.
"""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from _style import set_style, new_fig, save_fig, CLUSTER_ORDER, INK, TEXTW
from _data import capacity_daily, calibration_leave_one_cluster

set_style()

cap = ((capacity_daily().groupby("cluster_id")["underestimated"].mean() * 100)
       .reindex(CLUSTER_ORDER).values)
# leave-one-cluster calibration evaluation from the new pipeline
lo = calibration_leave_one_cluster().set_index("held_out_cluster").reindex(CLUSTER_ORDER)
direct = lo["direct_q90_under_pct"].to_numpy()
cqr = lo["pt_cqr_under_pct"].to_numpy()

mat = np.column_stack([cap, direct, cqr])
cols = ["Weekly seasonal-naive\n(capacity benchmark)", "Direct Q90\n(leave-one-cluster)",
        "Peak-targeted CQR\n(leave-one-cluster)"]

cmap = LinearSegmentedColormap.from_list("risk", ["#F3F0E6", "#E7C79F", "#C9705A", "#8F3B2F"])
fig, ax = new_fig(TEXTW + 1.2, 3.0)
im = ax.pcolormesh(np.arange(4) - 0.5, np.arange(8) - 0.5, mat,
                   cmap=cmap, vmin=0, vmax=70, shading="flat",
                   edgecolors="white", linewidth=0.35)
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(6.5, -1.5)
ax.set_xticks(range(3))
ax.set_xticklabels(cols, fontsize=7.6, linespacing=1.25)
ax.set_yticks(range(7))
ax.set_yticklabels(CLUSTER_ORDER)
for i in range(7):
    for j in range(3):
        v = mat[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.8,
                color="#111111" if v < 42 else "white")
ax.text(0, -1.0, "about half of test days in every cluster",
        fontsize=7.0, color="#8F3B2F", ha="center", va="center")
cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cbar.set_label("Peak underestimation rate (%)", fontsize=8)
cbar.solids.set_rasterized(False)
cbar.ax.tick_params(labelsize=7.5)
save_fig(fig, "fig10_cluster_method_heatmap")
print("fig10 ok")
