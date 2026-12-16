# -*- coding: utf-8 -*-
"""Fig. 13  Capacity-risk benchmark (weekly seasonal-naive).

(a) Days on which the previous-week same-day forecast understates the cluster
    daily peak, by cluster.
(b) Mean and P90 positive peak gap (kWh) -- the shortfall when the benchmark
    misses -- against the actual P90 peak level.
"""
import numpy as np
import pandas as pd

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    CLUSTER_COLORS, CLUSTER_ORDER, INK, RISK, REF, FULLW)
from _data import capacity_daily

set_style()
cd = capacity_daily()
g = cd.groupby("cluster_id").agg(
    n=("date", "size"),
    ur=("underestimated", "mean"),
    mean_gap=("gap_kwh", "mean"),
    mean_pos=("gap_kwh", lambda s: s[s > 0].mean()),
    p90_pos=("gap_kwh", lambda s: s[s > 0].quantile(0.9)),
    act_p90=("actual_peak_kwh", lambda s: s.quantile(0.9)),
    fct_p90=("pred_peak_kwh", lambda s: s.quantile(0.9)),
).reindex(CLUSTER_ORDER)

fig, (ax1, ax2) = new_fig(FULLW, 2.8, 1, 2)

# ---- (a) underestimation rate ----
x = np.arange(len(CLUSTER_ORDER))
ur = g["ur"] * 100
bars = ax1.bar(x, ur, width=0.62, color=[CLUSTER_COLORS[c] for c in CLUSTER_ORDER],
               alpha=0.75, edgecolor=INK, lw=0.6, zorder=3)
for xi, v in zip(x, ur):
    ax1.text(xi, v + 1.4, f"{v:.1f}%", ha="center", fontsize=7.6,
             color="#8A3B2F" if v >= 40 else INK,
             fontweight="bold" if v >= 40 else "normal")
ax1.set_xticks(x)
ax1.set_xticklabels(CLUSTER_ORDER)
ax1.set_ylim(0, 64)
ax1.set_ylabel("Test days underestimated (%)")
light_grid(ax1)
panel_label(ax1, "a")

# ---- (b) positive gap magnitudes ----
w = 0.34
b1 = ax2.bar(x - w / 2, g["mean_pos"], w, color="#C98A3D", edgecolor=INK, lw=0.6,
             label="mean positive gap", zorder=3)
b2 = ax2.bar(x + w / 2, g["p90_pos"], w, color=RISK, edgecolor=INK, lw=0.6,
             label="P90 positive gap", zorder=3)
for xi, (v1, v2) in enumerate(zip(g["mean_pos"], g["p90_pos"])):
    ax2.text(xi - w / 2, v1 + 14, f"{v1:.0f}", ha="center", fontsize=6.6, color="#8A6A3D")
    off2 = 40 if abs(v2 - v1) < 25 else 14
    ax2.text(xi + w / 2, v2 + off2, f"{v2:.0f}", ha="center", fontsize=6.6, color="#8A3B2F")
ax2.set_xticks(x)
ax2.set_xticklabels(CLUSTER_ORDER)
ax2.set_ylabel("Peak gap on missed days (kWh)")
ax2.set_ylim(0, 760)
ax2.legend(frameon=False, loc="upper right", fontsize=7.6)
ax2.text(0.015, 0.97, "gap = actual peak \u2212 benchmark peak,\nconditional on a miss",
         transform=ax2.transAxes, fontsize=7.0, color="#666666", va="top", linespacing=1.25)
light_grid(ax2)
panel_label(ax2, "b")

save_fig(fig, "fig13_capacity_benchmark")
print("fig13 ok")
