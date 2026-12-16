# -*- coding: utf-8 -*-
"""Core Fig. 5  Causal robustness for the released TOU schedule.

(a) Actual transition effects vs placebo transitions 21 days earlier.
(b) July coefficient across alternative 14--45-day windows.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from _data import REPRO
from _theme import (set_core_style, save_core, soft_grid, panel_label,
                    NAVY, TEAL, CORAL, GOLD, MUTED, FULLW)

set_core_style()

actual = pd.read_csv(REPRO / "official_tou_transition_effects.csv")
placebo = pd.read_csv(REPRO / "schedule_placebo_transitions.csv")
windows = pd.read_csv(REPRO / "schedule_window_robustness.csv")

labels = ["2025-10", "2025-12", "2026-02", "2026-07"]
actual = actual.set_index("transition").loc[
    ["2025-10-01", "2025-12-01", "2026-02-01", "2026-07-01"]]
placebo = placebo.set_index("transition").loc[
    ["2025-10-01", "2025-12-01", "2026-02-01", "2026-07-01"]]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(FULLW, 3.75),
    gridspec_kw={"width_ratios": [1.15, 1.0]}, constrained_layout=True
)

x = np.arange(len(labels))
w = 0.34
for i, (vals, errs, color, label, shift) in enumerate([
    (actual["beta_official"], actual["se_official"], NAVY, "Actual transition", -w / 2),
    (placebo["beta_placebo"], placebo["se_placebo"], CORAL, "Placebo (21 days earlier)", w / 2),
]):
    ax1.errorbar(x + shift, vals, yerr=1.96 * errs, fmt="o", ms=4.2,
                 color=color, ecolor=color, elinewidth=1.0, capsize=2.4,
                 label=label, zorder=3)
    ax1.plot(x + shift, vals, color=color, lw=0.9, alpha=0.8, zorder=2)
ax1.axhline(0, color=MUTED, lw=0.8)
ax1.set_xticks(x)
ax1.set_xticklabels(labels)
ax1.set_ylabel("Log1p dose coefficient")
ax1.set_title("Actual vs. placebo transitions", pad=6)
ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22, 1.0, 0.1), mode="expand", frameon=False, ncol=2)
soft_grid(ax1, "y")
panel_label(ax1, "a")

w = windows.sort_values("window_days")
ax2.errorbar(w["window_days"], w["beta"], yerr=1.96 * w["se"], fmt="o-",
             ms=4.6, lw=1.2, color=TEAL, ecolor=TEAL, elinewidth=1.0,
             capsize=2.4, zorder=3)
ax2.axhline(0, color=MUTED, lw=0.8)
ax2.set_xlabel("Pre/post window (days)")
ax2.set_ylabel("Log1p dose coefficient")
ax2.set_title("July window sensitivity", pad=6)
ax2.set_xticks(w["window_days"].tolist())
soft_grid(ax2, "y")
panel_label(ax2, "b")

save_core(fig, "fig05_causal_robustness")
print("fig05_causal_robustness ok")
