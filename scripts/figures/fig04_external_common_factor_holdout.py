# -*- coding: utf-8 -*-
"""Fig. 4  External district evidence: shared variation but unstable single-site proxy.

(a) District PC1 share and mean pairwise post correlation (bar pairs).
(b) Training vs holdout correlation for the two single-post selection rules;
    arrows drop from the 45-degree line to the holdout value showing the
    temporal deterioration of the single-post proxy.
"""
import numpy as np

from _style import (set_style, new_fig, panel_label, light_grid, save_fig,
                    INK, REF, RISK, JIAXING, PRIMARY, FULLW)
from _data import jiaxing_shared, jiaxing_holdout

set_style()
sh = jiaxing_shared().sort_values("district_id")
ho = jiaxing_holdout()

fig, (ax1, ax2) = new_fig(FULLW, 2.7, 1, 2, width_ratios=[1.0, 1.25])

# ---- (a) district common factor ----
districts = sh["district_id"].tolist()
district_labels = {d: f"District {i+1}" for i, d in enumerate(districts)}
x = np.arange(len(districts))
w = 0.34
ax1.bar(x - w / 2, sh["pc1_share"], w, color=PRIMARY, edgecolor=INK, lw=0.6,
        label="district PC1 share", zorder=3)
ax1.bar(x + w / 2, sh["mean_pairwise_corr"], w, color=JIAXING, edgecolor=INK,
        lw=0.6, label="mean pairwise site correlation", zorder=3)
for xi, (p, c) in enumerate(zip(sh["pc1_share"], sh["mean_pairwise_corr"])):
    ax1.text(xi - w / 2, p + 0.015, f"{p:.2f}", ha="center", fontsize=7.4)
    ax1.text(xi + w / 2, c + 0.015, f"{c:.2f}", ha="center", fontsize=7.4)
for xi, n in enumerate(sh["n_posts"]):
    ax1.text(xi, -0.11, f"{n} sites", ha="center", fontsize=7.0, color="#666666")
ax1.set_xticks(x)
ax1.set_xticklabels([district_labels[d] for d in districts])
ax1.set_ylim(0, 0.72)
ax1.set_ylabel("Share / correlation")
ax1.legend(frameon=False, loc="upper left", fontsize=7.6)
light_grid(ax1)
panel_label(ax1, "a")

# ---- (b) training vs holdout correlation ----
offsets = {
    ("Nanhu", "selected_best_train"): (8, -2),
    ("Tongxiang", "selected_best_train"): (8, -2),
    ("Xiuzhou", "selected_best_train"): (-4, -14),
}
for _, r in ho.iterrows():
    marker = "o" if r["selection"] == "selected_best_train" else "s"
    # arrow from the 45-degree line down to the holdout value
    ax2.annotate("", xy=(r["train_corr"], r["test_corr"]),
                 xytext=(r["train_corr"], r["train_corr"]),
                 arrowprops=dict(arrowstyle="-|>", color="#8A3B2F", lw=0.8,
                                 alpha=0.55, mutation_scale=8), zorder=1)
    ax2.scatter(r["train_corr"], r["test_corr"], s=46, marker=marker,
                color=JIAXING, edgecolor=INK, lw=0.6, zorder=4)
    key = (r["district_id"], r["selection"])
    if key in offsets:
        dx, dy = offsets[key]
        ax2.annotate(district_labels.get(r["district_id"], r["district_id"]), (r["train_corr"], r["test_corr"]),
                     xytext=(dx, dy), textcoords="offset points", fontsize=7.2,
                     color=INK, ha="left" if dx > 0 else "right")
ax2.plot([0.5, 1.0], [0.5, 1.0], color=REF, lw=0.9, ls=(0, (4, 3)), zorder=1)
ax2.axhline(0, color="#C9CDD3", lw=0.6, zorder=1)
ax2.set_xlim(0.5, 1.0)
ax2.set_ylim(-0.45, 1.12)
ax2.set_xlabel("Training-period correlation")
ax2.set_ylabel("Holdout-period correlation")
ax2.text(0.51, 0.985, "site selected in the first half of dates,\nevaluated in the second half",
         fontsize=6.9, color="#666666", ha="left", va="top", linespacing=1.25)

# compact legend for the two selection rules + the 45-degree reference line
from matplotlib.lines import Line2D
ax2.scatter([], [], s=40, marker="o", color=JIAXING, edgecolor=INK, lw=0.6,
            label="best-correlation site (training)")
ax2.scatter([], [], s=40, marker="s", color=JIAXING, edgecolor=INK, lw=0.6,
            label="highest-volume site (training)")
ax2.add_line(Line2D([], [], color=REF, lw=0.9, ls=(0, (4, 3)),
                    label="45\u00b0: no deterioration"))
ax2.legend(frameon=False, bbox_to_anchor=(0.0, 1.005, 1.0, 0.1), loc="lower left",
           ncol=3, fontsize=6.5, handletextpad=0.3, columnspacing=1.0)
light_grid(ax2)
panel_label(ax2, "b")

save_fig(fig, "fig04_external_common_factor_holdout")
print("fig04 ok")
