# -*- coding: utf-8 -*-
"""07 Energy-conserving load-shifting sensitivity scenarios.

For each observed cluster-day: shift 10/20/30% of the peak-hour energy to the
hours at +/-1h or +/-2h offset (split equally), total daily energy preserved.
Scenario output, not an observed tariff experiment.  Energy conservation is
asserted for every cluster-day.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

panel = D.build_cluster_hour_panel()
rows = []
for (c, day), g in panel.groupby(["cluster", "date"]):
    base = g.set_index("hour")["energy_kwh"].reindex(range(24)).to_numpy(dtype=float)
    assert np.isfinite(base).all()
    peak = int(base.argmax())
    for frac in (0.10, 0.20, 0.30):
        for off in (1, 2):
            sc = base.copy()
            moved = base[peak] * frac
            t1, t2 = (peak - off) % 24, (peak + off) % 24
            sc[peak] -= moved
            sc[t1] += moved / 2
            sc[t2] += moved / 2
            assert abs(sc.sum() - base.sum()) < 1e-6, "energy not conserved"
            rows.append({
                "cluster_id": c, "date": day.date().isoformat(),
                "scenario": f"shift_{int(frac * 100)}pct_offset_{off}h",
                "fraction_shifted": frac, "offset_hours": off,
                "base_energy_kwh": float(base.sum()),
                "scenario_energy_kwh": float(sc.sum()),
                "base_peak_kwh": float(base.max()),
                "scenario_peak_kwh": float(sc.max()),
                "peak_reduction_kwh": float(base.max() - sc.max()),
                "peak_reduction_percent": float(100 * (base.max() - sc.max()) / base.max()),
                "base_peak_valley_kwh": float(base.max() - base.min()),
                "scenario_peak_valley_kwh": float(sc.max() - sc.min()),
            })
res = pd.DataFrame(rows)
D.assert_finite(res, "load shifting daily")
D.save_csv(res, "policy_counterfactual_daily.csv")

summary = []
for (c, sc), g in res.groupby(["cluster_id", "scenario"]):
    summary.append({
        "cluster_id": c, "scenario": sc, "days": len(g),
        "fraction_shifted": float(g.fraction_shifted.iloc[0]),
        "offset_hours": int(g.offset_hours.iloc[0]),
        "mean_peak_reduction_kwh": float(g.peak_reduction_kwh.mean()),
        "mean_peak_reduction_percent": float(g.peak_reduction_percent.mean()),
        "p90_peak_reduction_kwh": float(g.peak_reduction_kwh.quantile(.9)),
        "mean_peak_valley_reduction_kwh": float(
            (g.base_peak_valley_kwh - g.scenario_peak_valley_kwh).mean()),
    })
sm = pd.DataFrame(summary)
D.assert_finite(sm, "load shifting summary")
D.save_csv(sm, "policy_counterfactual_summary.csv")
print("07 load shifting OK")
print(sm[sm.fraction_shifted == 0.2][["cluster_id", "offset_hours",
                                       "mean_peak_reduction_kwh",
                                       "mean_peak_reduction_percent"]].round(2).to_string(index=False))
