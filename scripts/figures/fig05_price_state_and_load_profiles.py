# -*- coding: utf-8 -*-
"""Fig. 5  Price states and hourly load profiles (the policy-mechanism figure).

(a) Observed hourly effective electricity price (CNY/kWh, mean with P10-P90
    band) against mean cluster-hour load (kWh): charging peaks exactly inside
    the valley-price window.
(b) Mean hourly load profile per cluster; all seven peak at 11:00.
"""
import numpy as np
from matplotlib.patches import Patch

from _style import (set_style, panel_label, light_grid, save_fig,
                    CLUSTER_COLORS, CLUSTER_ORDER, INK, RISK, FULLW)
from _data import hourly_unit_price, mean_load_by_hour, cluster_hourly, TOU_VALLEY

set_style()

hours = np.arange(24)

fig = __import__("matplotlib").pyplot.figure(figsize=(FULLW, 5.4), constrained_layout=True)
gs = fig.add_gridspec(3, 4, height_ratios=[1.75, 1, 1])
ax = fig.add_subplot(gs[0, :])
panels = [fig.add_subplot(gs[1 + i // 4, i % 4]) for i in range(7)]

# ---- (a) price vs load ----
price = hourly_unit_price()
load = mean_load_by_hour()

# price-state background bands
ax.axvspan(15 - 0.5, 21 + 0.5, color="#F4DCD6", zorder=0, lw=0)
ax.axvspan(10 - 0.5, 14 + 0.5, color="#DFF0E2", zorder=0, lw=0)
ax.axvspan(22 - 0.5, 24, color="#DFF0E2", zorder=0, lw=0)
ax.axvspan(-0.5, 5 + 0.5, color="#DFF0E2", zorder=0, lw=0)

ax.fill_between(hours, price["p10"], price["p90"], color="#3E6B9C", alpha=0.18,
                lw=0, zorder=2)
l_price, = ax.plot(hours, price["mean"], color="#3E6B9C", lw=2.0, zorder=3,
                   label="electricity price (CNY/kWh, left)")
ax.set_ylabel("Effective electricity price (CNY/kWh)", color="#3E6B9C")
ax.tick_params(axis="y", colors="#3E6B9C")
ax.set_ylim(0, 1.32)

ax2 = ax.twinx()
l_load, = ax2.plot(hours, load, color=RISK, lw=2.0, ls=(0, (5, 2)), zorder=3,
                   label="mean cluster load (kWh, right)")
ax2.scatter([11], [load[11]], s=46, color=RISK, zorder=5, edgecolor="white", lw=0.8)
ax2.annotate("all 7 clusters peak at 11:00", (11, load[11]), xytext=(12.6, 1490),
             fontsize=7.8, color=RISK, ha="left", va="center",
             arrowprops=dict(arrowstyle="->", color=RISK, lw=0.8))
ax2.set_ylabel("Mean cluster-hour load (kWh)", color=RISK)
ax2.tick_params(axis="y", colors=RISK)
ax2.set_ylim(0, 1750)

# window labels above the axes
ax.text(12.0, 1.025, "valley-price window", transform=ax.get_xaxis_transform(),
        fontsize=7.6, color="#2E6B38", ha="center", va="bottom")
ax.text(18.5, 1.025, "peak-price window", transform=ax.get_xaxis_transform(),
        fontsize=7.6, color="#8A3B2F", ha="center", va="bottom")
# right valley window (22-24) label
ax.text(23.0, 1.025, "valley", transform=ax.get_xaxis_transform(),
        fontsize=7.6, color="#2E6B38", ha="center", va="bottom")

ax.set_xticks(hours)
ax.set_xticklabels([f"{h:02d}" for h in hours])
ax.set_xlabel("Hour of day")
ax.set_xlim(-0.5, 23.5)

handles = [
    l_price, l_load,
    Patch(fc="#DFF0E2", ec="none", label="valley-price hours"),
    Patch(fc="#F4DCD6", ec="none", label="peak-price hours"),
]
ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=7.5,
          handlelength=1.8, ncol=2, columnspacing=1.2)
panel_label(ax, "a", x=-0.055, y=1.12)

# ---- (b) cluster profiles ----
ch = cluster_hourly()
for i, c in enumerate(CLUSTER_ORDER):
    p = panels[i]
    prof = ch[ch["cluster"] == c].groupby("hour")["充电量kwh"].mean().reindex(range(24))
    color = CLUSTER_COLORS[c]
    p.axvspan(10 - 0.5, 14 + 0.5, color="#DFF0E2", zorder=0, lw=0)
    p.axvspan(-0.5, 5 + 0.5, color="#DFF0E2", zorder=0, lw=0)
    p.axvspan(22 - 0.5, 24, color="#DFF0E2", zorder=0, lw=0)
    p.fill_between(hours, prof, color=color, alpha=0.55, lw=0, zorder=2)
    p.plot(hours, prof, color=color, lw=1.4, zorder=3)
    p.scatter([11], [prof[11]], s=24, color=INK, zorder=4, marker="x", lw=1.2)
    p.set_title(c, fontsize=8.6, color=INK, pad=2.0)
    p.set_xticks([0, 6, 12, 18, 23])
    p.set_xticklabels(["00", "06", "12", "18", "23"], fontsize=6.4)
    p.set_yticks([])
    p.set_ylim(0, max(prof) * 1.28)
    p.margins(x=0)
panels[0].set_ylabel("Mean cluster load (kWh)", fontsize=8)
panels[4].set_ylabel("Mean cluster load (kWh)", fontsize=8)
panel_label(panels[0], "b", x=-0.45, y=1.15)

save_fig(fig, "fig05_price_state_and_load_profiles")
print("fig05 ok")
