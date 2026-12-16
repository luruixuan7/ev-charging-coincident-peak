# -*- coding: utf-8 -*-
"""Fig. 12  Calibration: established conformal procedures reach the chosen
10% peak-undercoverage target for a 90% coverage task.

(a) Rolling-origin check (140-train / 20-calibration days, 112 test days).
(b) Fair split-conformal comparison on the point-model forecasts.
(c) External district comparison: directionally consistent, weaker gains.
All numbers are read from the reproducibility outputs in results/reproduced.
"""
from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    INK, REF, CALIB, RISK, JIAXING, FULLW)
from _data import (calibration_rolling_summary, calibration_split_conformal,
                   jiaxing_peak_calibration)

set_style()

fig, axes = new_fig(FULLW, 3.0, 1, 3, width_ratios=[0.85, 1.15, 1.0])
ax1, ax2, ax3 = axes

# ---- (a) rolling-origin check ----
rs = calibration_rolling_summary()
roll_map = {r["method"]: r["under_pct"] for _, r in rs.iterrows()}
roll_vals = [roll_map["Rolling Direct Q90"], roll_map["Rolling Peak-targeted CQR"]]
y = [1, 0]
for yi, v, c in zip(y, roll_vals, [RISK, CALIB]):
    ax1.barh(yi, v, height=0.55, color=c, edgecolor=INK, lw=0.65, zorder=3)
    ax1.text(v + 1.6, yi, f"{v:.1f}%", fontsize=8.0, va="center", color=INK, zorder=4)
ax1.set_yticks(y)
ax1.set_yticklabels(["Direct Q90", "Peak-targeted CQR"], fontsize=8)
ax1.set_ylim(-0.8, 1.8)
ax1.set_xlim(0, max(40, max(roll_vals) * 1.25))
ax1.set_xlabel("Upper-tail exceedance rate (%)")
ax1.set_title("Rolling-origin check", fontsize=8.3, pad=6)
ax1.axvline(10, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax1.text(10.4, 1.52, "10% target", fontsize=7.2, color=REF, ha="left", va="center")
light_grid(ax1, axis="x")
panel_label(ax1, "a", x=-0.25, y=1.12)

# ---- (b) fair split-conformal comparisons ----
sp = calibration_split_conformal()
names = {"HistGradientBoosting": "HistGBDT", "DLinear": "DLinear", "PatchTST": "PatchTST"}
ypos = list(range(len(sp)))[::-1]
for yi, (_, r) in zip(ypos, sp.iterrows()):
    v = r["under_pct_mean"]
    c = CALIB if v <= 12 else RISK
    ax2.barh(yi, v, height=0.55, color=c, edgecolor=INK, lw=0.6, zorder=3)
    ax2.text(v + 0.8, yi, f"{v:.1f}%", fontsize=8, va="center", color=INK)
ax2.set_yticks(ypos)
ax2.set_yticklabels([names.get(m, m) for m in sp["base_model"]], fontsize=8)
ax2.set_ylim(-0.8, max(2, len(sp)) - 0.2)
ax2.set_xlim(0, 40)
ax2.set_xlabel("Upper-tail exceedance rate (%)")
ax2.set_title("Fair split-conformal comparison", fontsize=8.6, pad=6)
ax2.axvline(10, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax2.text(10.4, ax2.get_ylim()[1] - 0.25, "10% target", fontsize=7.2, color=REF,
         ha="left", va="center")
light_grid(ax2, axis="x")
panel_label(ax2, "b", x=-0.20, y=1.12)

# ---- (c) Jiaxing external ----
jx = jiaxing_peak_calibration()
dist = jx[jx["district"] != "Combined"]
for yi, (_, r) in enumerate(dist.iterrows()):
    q90, cqr = r["direct_q90_under_pct"], r["cqr_under_pct"]
    ax3.plot([yi, yi], [q90, cqr], color="#9AA3AE", lw=1.1, zorder=2)
    ax3.scatter([yi], [q90], s=52, color=RISK, edgecolor=INK, lw=0.6, zorder=3,
                label="Direct Q90" if yi == 0 else None)
    ax3.scatter([yi], [cqr], s=52, color=JIAXING, edgecolor=INK, lw=0.6, zorder=3,
                label="CQR application" if yi == 0 else None)
    ax3.text(yi, q90 + 1.6, f"{q90:.1f}", ha="center", fontsize=7.0, color="#8A3B2F")
    ax3.text(yi, cqr - 3.0, f"{cqr:.1f}", ha="center", fontsize=7.0, color="#8A6A3D")
ax3.axhline(10, color=REF, lw=0.9, ls=(0, (4, 3)), zorder=2)
ax3.text(0.55, 11.2, "10% target", fontsize=7.2, color=REF, ha="left", va="bottom")
ax3.set_xticks(range(len(dist)))
ax3.set_xticklabels([f"District {i+1}" for i in range(len(dist))], fontsize=7.6)
ax3.set_ylim(0, max(56, float(jx["direct_q90_under_pct"].max()) * 1.30))
ax3.set_xlim(-0.5, len(dist) - 0.5)
ax3.set_xlabel("District")
ax3.set_ylabel("Upper-tail exceedance rate (%)")
ax3.set_title("External district check", fontsize=8.6, pad=6)
ax3.legend(frameon=False, loc="upper right", fontsize=6.8)
light_grid(ax3, axis="y")
panel_label(ax3, "c", x=-0.24, y=1.12)

save_fig(fig, "fig12_calibration_comparison")
print("fig12 ok")
