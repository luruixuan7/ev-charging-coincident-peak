# -*- coding: utf-8 -*-
"""Load-shifting boundary sensitivity.

The published 20%/2h scenario uses a same-day modular 24-hour index. That can
move energy from 23:00 to 01:00 inside the same day's array. This script
compares the published calculation with:

* within-day only: shift only when both +/-2h target hours are inside the same
  calendar day; otherwise the day is left unchanged;
* continuous time: shift to actual +/-2h timestamps, including the next or
  previous day, and recompute daily peaks from the full hourly series. Daily
  energy is not preserved for the days around midnight; total energy over the
  cluster-year is preserved.

Output: load_shift_boundary_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

panel = D.build_cluster_hour_panel()
clusters = sorted(panel["cluster"].unique())
rows = []
boundary_rows = []

for c in clusters:
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    vals = piv.to_numpy(float)
    base_peak = vals.max(axis=1)
    peak_h = vals.argmax(axis=1)
    boundary = np.isin(peak_h, [0, 1, 22, 23])
    boundary_rows.append({"cluster": c, "days": len(vals),
                          "boundary_days": int(boundary.sum()),
                          "boundary_pct": 100 * boundary.mean()})
    for scenario in ["published_modular", "within_day_only", "continuous_time"]:
        for frac, off in [(0.20, 2)]:
            if scenario == "published_modular":
                scen = vals.copy()
                for d in range(len(vals)):
                    h = peak_h[d]
                    moved = vals[d, h] * frac
                    scen[d, h] -= moved
                    scen[d, (h - off) % 24] += moved / 2
                    scen[d, (h + off) % 24] += moved / 2
            elif scenario == "within_day_only":
                scen = vals.copy()
                for d in range(len(vals)):
                    h = peak_h[d]
                    if h - off < 0 or h + off > 23:
                        continue
                    moved = vals[d, h] * frac
                    scen[d, h] -= moved
                    scen[d, h - off] += moved / 2
                    scen[d, h + off] += moved / 2
            else:
                scen = vals.copy()
                flat = scen.ravel()
                for d in range(len(vals)):
                    h = peak_h[d]
                    g = d * 24 + h
                    if g - off < 0 or g + off >= len(flat):
                        continue
                    moved = flat[g] * frac
                    flat[g] -= moved
                    flat[g - off] += moved / 2
                    flat[g + off] += moved / 2
                scen = flat.reshape(len(vals), 24)
            new_peak = scen.max(axis=1)
            red = base_peak - new_peak
            red_pct = 100 * red / base_peak
            rows.append({
                "cluster": c, "scenario": scenario, "days": len(vals),
                "fraction_shifted": frac, "offset_hours": off,
                "mean_peak_reduction_kwh": float(red.mean()),
                "mean_peak_reduction_pct": float(red_pct.mean()),
                "p90_peak_reduction_kwh": float(np.quantile(red, 0.9)),
                "total_energy_change_kwh": float(scen.sum() - vals.sum()),
            })

summary = pd.DataFrame(rows)
D.save_csv(summary, "load_shift_boundary_summary.csv")
D.save_csv(pd.DataFrame(boundary_rows), "load_shift_boundary_counts.csv")
print(summary.round(2).to_string(index=False))
print(pd.DataFrame(boundary_rows).to_string(index=False))
print("21 load-shift boundary sensitivity OK")
