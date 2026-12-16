# -*- coding: utf-8 -*-
"""Fig. 9  Cross-family peak underestimation (the forecasting-risk figure).

(a) Peak-underestimation rate of seven model families under the common annual
    protocol (cluster daily max-of-sums target).
(b) Leave-one-cluster comparison: Direct Q90 vs the peak-targeted CQR
    application, per held-out cluster.
"""
import numpy as np
import pandas as pd

from _style import (set_style, new_fig, panel_label, light_grid, vline, save_fig,
                    MODEL_FAMILY_COLORS, INK, REF, FULLW)
from _data import REPRO, calibration_leave_one_cluster

set_style()
mdl = pd.read_csv(REPRO / "model_peak_underestimation.csv")

# leave-one-cluster calibration evaluation from the new pipeline
lc = calibration_leave_one_cluster().rename(columns={
    "held_out_cluster": "cluster",
    "direct_q90_under_pct": "Direct Q90",
    "pt_cqr_under_pct": "Peak-targeted CQR"})

fig, (ax1, ax2) = new_fig(FULLW, 3.0, 1, 2, width_ratios=[1.1, 1])

# ---- (a) seven-model bar chart ----
d = mdl.sort_values("underestimation_percent", ascending=True)
y = np.arange(len(d))[::-1]
colors = [MODEL_FAMILY_COLORS[f] for f in d["family"]]
ax1.barh(y, d["underestimation_percent"], height=0.58, color=colors,
         edgecolor=INK, lw=0.55, alpha=0.96, zorder=3)
for yi, v in zip(y, d["underestimation_percent"]):
    ax1.text(v + 1.8, yi, f"{v:.1f}%", fontsize=7.6, va="center", color=INK, zorder=4)
ax1.set_yticks(y)
ax1.set_yticklabels(d["model"])
ax1.set_xlim(0, 100)
ax1.set_ylim(-1.0, len(d) - 0.3)
ax1.set_xlabel("Peak underestimation rate (%)")
ax1.axvspan(50, 100, color="#F4DCD6", alpha=0.45, zorder=0)
ax1.text(98.5, -0.85, "shaded: >50% of test days underestimated", fontsize=6.9,
         color="#8A3B2F", ha="right", va="bottom", linespacing=1.2)
light_grid(ax1, axis="x")
panel_label(ax1, "a")

# ---- (b) per-cluster dumbbells ----
x = np.arange(len(lc))
for xi, (_, r) in zip(x, lc.iterrows()):
    ax2.plot([xi, xi], [r["Direct Q90"], r["Peak-targeted CQR"]], color="#9AA3AE",
             lw=1.1, zorder=2)
    ax2.scatter([xi], [r["Direct Q90"]], s=52, color="#B03A2E", edgecolor=INK, lw=0.6,
                zorder=3, label="Direct Q90" if xi == 0 else None)
    ax2.scatter([xi], [r["Peak-targeted CQR"]], s=52, color="#1B7837", edgecolor=INK,
                lw=0.6, zorder=3, label="Peak-targeted CQR" if xi == 0 else None)
    ax2.text(xi, r["Direct Q90"] + 2.2, f"{r['Direct Q90']:.1f}", ha="center",
             fontsize=6.9, color="#8A3B2F",
             bbox=dict(fc="white", ec="none", pad=0.5), zorder=5)
    ax2.text(xi + 0.14, r["Peak-targeted CQR"], f"{r['Peak-targeted CQR']:.1f}",
             ha="left", va="center", fontsize=6.9, color="#1B7837",
             bbox=dict(fc="white", ec="none", pad=0.4), zorder=5)
ax2.set_xticks(x)
ax2.set_xticklabels(lc["cluster"])
ax2.set_xlabel("Held-out cluster")
ax2.set_ylabel("Upper-tail exceedance rate (%)")
ax2.set_ylim(-2, 120)
ax2.axhline(10, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax2.text(5.95, 15.0, "nominal 10% target", fontsize=7.0, color=REF, ha="right",
         va="bottom")
ax2.legend(frameon=False, loc="upper left", fontsize=7.6)
light_grid(ax2)
panel_label(ax2, "b")

save_fig(fig, "fig09_model_underestimation")
print("fig09 ok")
