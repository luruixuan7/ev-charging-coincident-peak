# -*- coding: utf-8 -*-
"""Core Fig. 2  Price-state response and TOU timing.

(a) Hourly effective price and cluster load; (b) event-study paths around the
four TOU transitions. Transition elasticities and lead placebos are in Table 3.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from _data import REPRO, hourly_unit_price, mean_load_by_hour
from _theme import (set_core_style, save_core, soft_grid, panel_label,
                    TRANSITION_COLORS, NAVY, TEAL, CORAL, MUTED, INK, FULLW)

set_core_style()

price = hourly_unit_price()
load = mean_load_by_hour()
hours = np.arange(24)
transitions = ["2025-10-01", "2025-12-01", "2026-02-01", "2026-07-01"]
ev = pd.read_csv(REPRO / "tou_event_study.csv")
base = pd.DataFrame({"transition": transitions, "week_bin": -1, "beta": 0.0, "se": 0.0})
ev = pd.concat([ev, base], ignore_index=True)
pooled = json.loads((REPRO / "tou_protocol.json").read_text())["pooled_elasticity"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULLW, 3.65),
                               gridspec_kw={"width_ratios": [1.0, 1.0]},
                               constrained_layout=True)

# ---- (a) price state and load ----
ax1.axvspan(15 - 0.5, 21 + 0.5, color="#F7E8E2", zorder=0, lw=0)
ax1.axvspan(10 - 0.5, 14 + 0.5, color="#E7F3EE", zorder=0, lw=0)
ax1.axvspan(22 - 0.5, 24, color="#E7F3EE", zorder=0, lw=0)
ax1.axvspan(-0.5, 5 + 0.5, color="#E7F3EE", zorder=0, lw=0)
ax1.fill_between(hours, price["p10"], price["p90"], color=NAVY, alpha=0.12, lw=0, zorder=2)
lp, = ax1.plot(hours, price["mean"], color=NAVY, lw=1.9, zorder=3,
               label="price (CNY/kWh)")
ax1.set_ylim(0, 1.30)
ax1.set_ylabel("Effective price (CNY/kWh)", color=NAVY)
ax1.tick_params(axis="y", colors=NAVY)
ax1b = ax1.twinx()
ll, = ax1b.plot(hours, load, color=CORAL, lw=1.9, ls=(0, (5, 2)), zorder=3,
                label="cluster load (kWh)")
ax1b.scatter([11], [load[11]], s=38, color=CORAL, edgecolor="white", lw=0.7, zorder=5)
ax1b.annotate("peak at 11:00", (11, load[11]), xytext=(13.2, 1430),
              fontsize=6.6, color=CORAL, ha="left", va="center",
              arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.7))
ax1b.tick_params(axis="y", colors=CORAL)
ax1b.set_ylim(0, 1750)
ax1.set_xticks(hours[::2])
ax1.set_xticklabels([f"{h:02d}" for h in hours[::2]])
ax1.set_xlim(-0.5, 23.5)
ax1.set_xlabel("Hour of day")
ax1.set_title("Price state and load timing", pad=6)
ax1.legend(handles=[lp, ll, Patch(fc="#E7F3EE", ec="none", label="valley hours"),
                    Patch(fc="#F7E8E2", ec="none", label="peak hours")],
           frameon=False, loc="upper left", fontsize=6.3, ncol=2,
           handlelength=1.4, columnspacing=0.9, borderaxespad=0.2)
soft_grid(ax1, "y", alpha=0.18)
panel_label(ax1, "a", x=-0.14, y=1.07)

# ---- (b) event study ----
for t in transitions:
    sub = ev[ev["transition"] == t].sort_values("week_bin")
    col = TRANSITION_COLORS[t]
    ax2.errorbar(sub["week_bin"], sub["beta"], yerr=1.96 * sub["se"],
                 marker="o", ms=3.6, lw=1.3, capsize=1.4, color=col,
                 ecolor=col, alpha=0.92, label=t[5:], zorder=3)
ax2.axhline(0, color="#6B7280", lw=0.8, zorder=1)
ax2.axvline(0, color="#6B7280", lw=0.8, ls=(0, (3, 2)), zorder=1)
ax2.set_xticks([-3, -2, -1, 0, 1, 2])
ax2.set_xlabel("Weeks relative to transition (week −1 is base)")
ax2.set_ylabel("Log1p dose-response coefficient")
ax2.set_title("Observed associations around price transitions", pad=6)
ax2.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper right",
           handlelength=1.3, columnspacing=0.9, borderaxespad=0.2)
ax2.text(0.02, 0.04, f"pooled coefficient = −{abs(pooled):.2f} (descriptive)",
         transform=ax2.transAxes, fontsize=6.4, color=NAVY,
         bbox=dict(fc="white", ec="none", pad=0.3))
soft_grid(ax2, "y", alpha=0.22)
panel_label(ax2, "b", x=-0.14, y=1.07)

save_core(fig, "fig02_price_response")
