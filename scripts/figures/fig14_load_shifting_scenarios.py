# -*- coding: utf-8 -*-
"""Fig. 14  Energy-conserving load-shifting sensitivity scenarios.

Seven panels: mean peak reduction (%) vs shifted fraction for 1-hour and
2-hour offsets, with the daily P10-P90 band for the 2-hour case.  Scenario
output, not an observed tariff experiment.
"""
import numpy as np

from _style import (set_style, new_fig, save_fig, CLUSTER_COLORS,
                    CLUSTER_ORDER, INK, FULLW)
from _data import counterfactual_daily

set_style()
cd = counterfactual_daily()

fig, axes = new_fig(FULLW, 4.3, 3, 3)
axes = np.asarray(axes).ravel()
for p in axes[7:]:
    fig.delaxes(p)

fractions = [0.1, 0.2, 0.3]
for i, c in enumerate(CLUSTER_ORDER):
    ax = axes[i]
    sub = cd[cd["cluster_id"] == c]
    color = CLUSTER_COLORS[c]
    for off, ls, mk in [(1, (0, (5, 2)), "o"), (2, "-", "s")]:
        s = sub[sub["offset_hours"] == off].groupby("fraction_shifted")["peak_reduction_percent"]
        mean_v = s.mean().reindex(fractions).values
        ax.plot([f * 100 for f in fractions], mean_v, color=color, ls=ls, lw=1.5,
                marker=mk, ms=4, zorder=3,
                label=f"{off}-hour offset" if i == 0 else None)
        if off == 2:
            p10 = s.quantile(0.1).reindex(fractions).values
            p90 = s.quantile(0.9).reindex(fractions).values
            ax.fill_between([f * 100 for f in fractions], p10, p90, color=color,
                            alpha=0.16, lw=0, zorder=1)
    # annotate the 20% / 2-h headline value
    v20 = sub[(sub["offset_hours"] == 2) & (sub["fraction_shifted"] == 0.2)]["peak_reduction_percent"].mean()
    ax.annotate(f"\u2212{v20:.1f}%", (20, v20), xytext=(23.5, v20 + 2.2),
                fontsize=7.6, color=INK, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7))
    ax.set_title(c, fontsize=8.4, color=INK, pad=1.0)
    ax.set_xticks([10, 20, 30])
    ax.set_xticklabels(["10", "20", "30"], fontsize=6.6)
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.set_yticklabels([])
    ax.grid(axis="y", color="#9AA3AE", lw=0.5, ls=(0, (3, 3)), alpha=0.22)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)

axes[0].set_yticklabels(["0", "10", "20", "30"], fontsize=6.6)
axes[3].set_yticklabels(["0", "10", "20", "30"], fontsize=6.6)
fig.supxlabel("Shifted fraction of peak-hour load (%)", fontsize=8.5, y=-0.01)
fig.supylabel("Mean daily peak reduction (%)", fontsize=8.5, x=-0.02)
axes[0].legend(frameon=False, loc="upper left", fontsize=7.0)
axes[0].text(0.98, 0.97, "shading: daily P10\u2013P90\n(2-h offset)", transform=axes[0].transAxes,
             fontsize=6.6, color="#666666", ha="right", va="top", linespacing=1.2)

save_fig(fig, "fig14_load_shifting_scenarios")
print("fig14 ok")
