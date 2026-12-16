# -*- coding: utf-8 -*-
"""Core Fig. 3  Peak-forecast risk and target-aligned calibration.

(a) Seven model families' peak-underestimation rates; (b) upper-tail
undercoverage of selected calibration methods under static and rolling
protocols. The 0.9-pinball scores are in Table 6.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _data import REPRO, sync_acqr_static, sync_acqr_rolling
from _theme import (set_core_style, save_core, soft_grid, panel_label,
                    MODEL_FAMILY_COLORS, NAVY, TEAL, GOLD, MUTED, INK, FULLW)

set_core_style()

mdl = pd.read_csv(REPRO / "model_peak_underestimation.csv")
st = sync_acqr_static().set_index("method")
ro = sync_acqr_rolling().set_index("method")
methods = [
    ("Direct Q90", "Direct Q90"),
    ("Peak-targeted CQR", "Peak-targeted CQR"),
    ("Bootstrap ensemble + residual calibration", "Bootstrap ensemble\n+ residual calibration"),
    ("ACI", "ACI"),
    ("OS-CQR", "OS-CQR\n(batch)"),
    ("OS-ACI", "OS-ACI"),
    ("SA-ACQR", "SA-ACQR"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULLW, 3.95),
                               gridspec_kw={"width_ratios": [1.0, 1.0]},
                               constrained_layout=True)

# ---- (a) model underestimation ----
d = mdl.sort_values("underestimation_percent", ascending=True)
y = np.arange(len(d))[::-1]
bar_colors = [MODEL_FAMILY_COLORS[f] for f in d["family"]]
ax1.barh(y, d["underestimation_percent"], height=0.56, color=bar_colors,
         edgecolor="white", lw=0.7, alpha=0.96, zorder=3)
for yi, v in zip(y, d["underestimation_percent"]):
    ax1.text(v + 1.5, yi, f"{v:.1f}%", va="center", ha="left", fontsize=7.3,
             color=INK, zorder=4)
ax1.axvspan(50, 100, color="#F6E6DF", alpha=0.46, lw=0, zorder=0)
ax1.set_yticks(y)
ax1.set_yticklabels(d["model"])
ax1.set_xlim(0, 100)
ax1.set_ylim(-0.75, len(d) - 0.25)
ax1.set_xlabel("Peak-underestimation rate (%)")
ax1.set_title("Peak forecasts are too low on most test days", pad=6)
ax1.text(98.2, -0.55, "shaded: >50% of test days underestimated",
         ha="right", va="bottom", fontsize=6.4, color="#C8553D")
soft_grid(ax1, "x", alpha=0.22)
panel_label(ax1, "a", x=-0.14, y=1.08)

# ---- (b) upper-tail calibration ----
def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)

yp = np.arange(len(methods))[::-1]
for yi, (m, _) in zip(yp, methods):
    vs = float(st.loc[m, "under_pct_mean"])
    vr = float(ro.loc[m, "under_pct_mean"])
    ns = int(st.loc[m, "n_cases"])
    nr = int(ro.loc[m, "n_cases"])
    ls, hs = wilson(round(vs / 100 * ns), ns)
    lr, hr = wilson(round(vr / 100 * nr), nr)
    ax2.errorbar([vs], [yi], xerr=[[vs - ls], [hs - vs]], fmt="none",
                 ecolor=GOLD, elinewidth=0.8, capsize=1.4, alpha=0.55, zorder=1)
    ax2.errorbar([vr], [yi], xerr=[[vr - lr], [hr - vr]], fmt="none",
                 ecolor=TEAL, elinewidth=0.8, capsize=1.4, alpha=0.55, zorder=1)
    ax2.plot([vs, vr], [yi, yi], color="#B9C2CC", lw=1.4, zorder=2)
    ax2.scatter(vs, yi, s=40, facecolor="white", edgecolor=GOLD, lw=1.3, zorder=3)
    ax2.scatter(vr, yi, s=40, facecolor=TEAL, edgecolor="white", lw=0.6, zorder=4)
ax2.axvline(10, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax2.text(10.4, len(methods) - 0.35, "10% target", fontsize=6.3, color=MUTED,
         ha="left", va="center")
ax2.set_yticks(yp)
ax2.set_yticklabels([lab for _, lab in methods])
ax2.set_ylim(-0.75, len(methods) - 0.25)
ax2.set_xlim(0, 39)
ax2.set_xlabel("Upper-tail exceedance rate (%)")
ax2.set_title("Upper-tail calibration", pad=6)
ax2.plot([], [], "o", markerfacecolor="white", markeredgecolor=GOLD, ms=5,
         label="static annual split")
ax2.plot([], [], "o", markerfacecolor=TEAL, markeredgecolor="white", ms=5,
         label="sparse rolling check")
ax2.legend(frameon=False, loc="lower right", fontsize=6.2, handletextpad=0.35)
soft_grid(ax2, "x", alpha=0.22)
panel_label(ax2, "b", x=-0.16, y=1.08)

save_core(fig, "fig03_forecast_calibration")
