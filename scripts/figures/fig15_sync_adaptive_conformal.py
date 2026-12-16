# -*- coding: utf-8 -*-
"""Fig. 15  The proposed synchronisation-aware adaptive one-sided conformal
procedure (SA-ACQR) versus established calibration methods.

(a) Upper-tail undercoverage (%): static annual split and rolling-origin check
    side by side, with the 10% requirement marked.
(b) Mean 0.9-pinball loss (kWh) under the same two protocols; lower is better.
All numbers are read from results/reproduced/sync_acqr_*_summary.csv.
"""
import numpy as np
from matplotlib.patches import Patch

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    INK, REF, CALIB, RISK, PRIMARY, FULLW)
from _data import sync_acqr_static, sync_acqr_rolling

set_style()
st = sync_acqr_static().set_index("method")
ro = sync_acqr_rolling().set_index("method")

methods = [
    ("Direct Q90", "Direct Q90"),
    ("Peak-targeted CQR", "Peak-targeted CQR"),
    ("EnbPI", "EnbPI"),
    ("ACI", "ACI"),
    ("OS-CQR", "One-sided CQR\n(batch)"),
    ("OS-ACI", "One-sided adaptive\n(base features)"),
    ("SA-ACQR", "SA-ACQR"),
]

fig, (ax1, ax2) = new_fig(FULLW, 4.05, 1, 2, width_ratios=[1.0, 1.0])
ypos = np.arange(len(methods))[::-1]
h = 0.36

for ax, key, xlabel, title, target in [
    (ax1, "under_pct_mean", "Peak underestimation rate (%)",
     "Upper-tail calibration (10% requirement)", True),
    (ax2, "pinball_kwh", "0.9-pinball loss (kWh per cluster-day)",
     "Proper score (lower is better)", False),
]:
    for i, (m, _) in enumerate(methods):
        ys = ypos[i]
        vs = float(st.loc[m, key])
        vr = float(ro.loc[m, key])
        ax.barh(ys + h / 2, vs, height=h, color="#D9B36C",
                edgecolor=INK, lw=0.5, zorder=3)
        ax.barh(ys - h / 2, vr, height=h, color="#2E6F8E",
                edgecolor=INK, lw=0.5, zorder=3)
        ax.text(vs + (0.6 if target else 1.0), ys + h / 2, f"{vs:.1f}",
                va="center", fontsize=6.4, color=INK)
        ax.text(vr + (0.6 if target else 1.0), ys - h / 2, f"{vr:.1f}",
                va="center", fontsize=6.4, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels([lab for _, lab in methods], fontsize=7.0)
    ax.set_ylim(-0.75, len(methods) - 0.25)
    ax.set_xlabel(xlabel, fontsize=7.6)
    ax.set_title(title, fontsize=8.2, pad=6)
    ax.set_xlim(0, 40 if target else 68)
    if target:
        ax.axvline(10, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=2)
        ax.text(10.6, len(methods) - 0.55, "10% target", fontsize=6.8, color=REF,
                va="center", ha="left")
    light_grid(ax, axis="x")

ax1.legend(handles=[Patch(facecolor="#D9B36C", edgecolor=INK, label="static annual split"),
                    Patch(facecolor="#2E6F8E", edgecolor=INK, label="rolling-origin check")],
           frameon=False, loc="lower right", fontsize=6.6, handlelength=1.2)
panel_label(ax1, "a")
panel_label(ax2, "b")

save_fig(fig, "fig15_sync_adaptive_conformal")
print("fig15 ok")
