# -*- coding: utf-8 -*-
"""Fig. 6  Distribution of the daily coincident index across clusters.

Violins (sorted ascending by annual mean) with jittered daily points, the
5,000-resample bootstrap CI of the mean, and the heterogeneous C03 outlined.
"""
import numpy as np

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    CLUSTER_COLORS, INK, TEXTW, FULLW)
from _data import daily_peak_metrics, bootstrap_ci

set_style()
dm = daily_peak_metrics()
bs = bootstrap_ci()
bs_all = bs[bs["group"] == "all"].set_index("cluster_id")

order = dm.groupby("cluster_id")["coincident_index"].mean().sort_values().index.tolist()

fig, ax = new_fig(FULLW, 3.1)

rng = np.random.default_rng(7)
for i, c in enumerate(order):
    vals = dm.loc[dm["cluster_id"] == c, "coincident_index"].dropna().values
    color = CLUSTER_COLORS[c]
    highlight = (c == "C03")
    vp = ax.violinplot([vals], positions=[i], widths=0.72, showextrema=False)
    for body in vp["bodies"]:
        body.set_facecolor(color)
        body.set_alpha(0.30)
        body.set_edgecolor(INK if highlight else color)
        body.set_linewidth(1.6 if highlight else 0.8)
    jitter = rng.uniform(-0.14, 0.14, len(vals))
    ax.scatter(i + jitter, vals, s=5, c=color, alpha=0.22, edgecolors="none", zorder=2)
    # bootstrap CI of the annual mean
    lo, hi = bs_all.loc[c, "coincident_ci_low"], bs_all.loc[c, "coincident_ci_high"]
    ax.plot([i - 0.12, i + 0.12], [lo, lo], color=INK, lw=1.3, zorder=5)
    ax.plot([i - 0.12, i + 0.12], [hi, hi], color=INK, lw=1.3, zorder=5)
    ax.plot([i, i], [lo, hi], color=INK, lw=1.3, zorder=5)
    mean_v = np.mean(vals)
    ax.scatter([i], [mean_v], s=26, color=INK, zorder=6)
    ax.text(i, 1.015, f"{mean_v:.3f}", ha="center", fontsize=7.6, color=INK)

ax.text(len(order) - 0.42, 1.03, "annual mean (points)\nwith bootstrap 95% CI (bars)",
        fontsize=7.4, color="#666666", ha="right", va="bottom", linespacing=1.3)
ax.set_xticks(range(len(order)))
ax.set_xticklabels(order)
ax.set_xlabel("Cluster (sorted by annual mean coincident index)")
ax.set_ylabel("Daily coincident index  CI(c,d) = P(c,d) / S(c,d)")
ax.set_ylim(0.45, 1.06)
light_grid(ax)
panel_label(ax, "", x=0)

save_fig(fig, "fig06_coincidence_distribution")
print("fig06 ok")
