# -*- coding: utf-8 -*-
"""Fig. 11  Actual vs forecast daily peak distributions (weekly seasonal-naive).

Step ECDFs over the 339 test days; station-days without recorded orders are
treated as zero energy.  The gap between the solid (actual) and dashed
(forecast) curves at the top quantifies the systematic peak underestimation;
shading marks actual > forecast.
"""
import numpy as np

from _style import (set_style, new_fig, save_fig, CLUSTER_COLORS,
                    CLUSTER_ORDER, INK, RISK, FULLW)
from _data import capacity_daily

set_style()
cd = capacity_daily()

fig, axes = new_fig(FULLW, 4.6, 3, 3)
axes = np.asarray(axes).ravel()
for p in axes[7:]:
    fig.delaxes(p)

for i, c in enumerate(CLUSTER_ORDER):
    ax = axes[i]
    sub = cd[cd["cluster_id"] == c].dropna(subset=["actual_peak_kwh", "pred_peak_kwh"])
    act = np.sort(sub["actual_peak_kwh"].values)
    pred = np.sort(sub["pred_peak_kwh"].values)
    n = len(act)
    q = np.linspace(0, 1, n)
    color = CLUSTER_COLORS[c]
    ax.plot(act, q, color=color, lw=1.8, zorder=3, drawstyle="steps-post",
            label="actual peak")
    ax.plot(pred, q, color=INK, lw=1.2, ls=(0, (5, 2)), zorder=2, drawstyle="steps-post",
            label="forecast peak")
    ax.fill_betweenx(q, pred, act, where=act > pred, color=RISK, alpha=0.12, zorder=1)
    ax.axvline(act[int(0.9 * n)], color=color, lw=0.8, ls=":", zorder=2)
    ax.set_title(c, fontsize=8.4, color=INK, pad=1.0)
    ax.set_xlim(min(pred.min(), act.min()) * 0.94, max(pred.max(), act.max()) * 1.05)
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", ".5", "1"], fontsize=6.6)
    ax.grid(axis="y", color="#9AA3AE", lw=0.5, ls=(0, (3, 3)), alpha=0.22)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=6.0)

axes[3].set_ylabel("Cumulative probability", fontsize=8)
for i in range(7):
    axes[i].set_xlabel("Daily peak (kWh)", fontsize=6.8, labelpad=1.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="center", ncol=1, frameon=False,
           fontsize=8.0, bbox_to_anchor=(0.82, 0.12))

save_fig(fig, "fig11_forecast_vs_actual_peaks")
print("fig11 ok")
