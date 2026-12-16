# -*- coding: utf-8 -*-
"""Fig. 8  Capacity-diversity relationship.

Mean coincident index vs P90 daily cluster peak (kWh); point area scales with
mean daily energy.  Shows how synchronization and cluster size combine to set
the capacity-relevant peak level.
"""
import numpy as np
import pandas as pd

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    CLUSTER_COLORS, CLUSTER_ORDER, INK, FULLW)
from _data import bootstrap_ci, daily_peak_metrics, REPRO

set_style()
bs = bootstrap_ci()
bs_all = bs[bs["group"] == "all"].set_index("cluster_id").loc[CLUSTER_ORDER]
pm = pd.read_csv(REPRO / "annual_peak_policy_metrics.csv")
p90_peak = (pm[pm["group"] == "all"].set_index("cluster_id")["peak_kwh_p90"]
            .loc[CLUSTER_ORDER])
mean_energy = (daily_peak_metrics().groupby("cluster_id")["daily_energy_kwh"].mean()
               .loc[CLUSTER_ORDER])

fig, ax = new_fig(FULLW, 3.1)
ax.scatter(bs_all["coincident_mean"], p90_peak,
           s=mean_energy / 70.0, c=[CLUSTER_COLORS[c] for c in CLUSTER_ORDER],
           alpha=0.85, edgecolor=INK, lw=0.8, zorder=3)
for c in CLUSTER_ORDER:
    r = bs_all.loc[c]
    ax.errorbar(r["coincident_mean"], p90_peak[c],
                xerr=[[r["coincident_mean"] - r["coincident_ci_low"]],
                      [r["coincident_ci_high"] - r["coincident_mean"]]],
                fmt="none", ecolor="#777777", lw=0.7, capsize=2, zorder=2)

offsets = {
    "C01": (8, 0, "left"),
    "C02": (8, 0, "left"),
    "C03": (9, 0, "left"),
    "C04": (-9, -1, "right"),
    "C05": (0, 13, "center"),
    "C06": (9, -2, "left"),
    "C07": (8, 0, "left"),
}
for c in CLUSTER_ORDER:
    dx, dy, ha = offsets[c]
    ax.annotate(c, (bs_all.loc[c, "coincident_mean"], p90_peak[c]),
                xytext=(dx, dy), textcoords="offset points", fontsize=8.4,
                fontweight="bold", color=INK, ha=ha, va="center")

ax.annotate("C02: highest synchronization\n(CI 0.916, 8.4% diversity saving left)",
            (bs_all.loc["C02", "coincident_mean"], p90_peak["C02"]),
            xytext=(0.94, 2340), textcoords="data", fontsize=7.4, color="#8A3B2F",
            ha="right", va="bottom", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color="#B9A0A0", lw=0.7))
ax.annotate("C03: lowest synchronization\n(CI 0.699, 30.1% diversity saving)",
            (bs_all.loc["C03", "coincident_mean"], p90_peak["C03"]),
            xytext=(0.675, 2100), textcoords="data", fontsize=7.4, color="#2E6B38",
            ha="left", va="bottom", linespacing=1.25,
            arrowprops=dict(arrowstyle="-", color="#A3BBA3", lw=0.7))

ax.set_xlabel("Annual mean coincident index")
ax.set_ylabel("P90 daily cluster peak (kWh)")
ax.set_xlim(0.67, 0.945)
ax.set_ylim(920, 2500)
light_grid(ax)
ax.text(0.985, 0.03, "point area \u221d mean daily cluster energy",
        transform=ax.transAxes, fontsize=7.3, color="#666666", ha="right", va="bottom")

save_fig(fig, "fig08_capacity_diversity_relationship")
print("fig08 ok")
