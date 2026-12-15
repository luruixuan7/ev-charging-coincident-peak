# -*- coding: utf-8 -*-
"""04 Capacity-risk benchmark: weekly seasonal-naive forecast.

Forecast for cluster-day d = the cluster-hour vector of d-7 (same weekday,
same hour), taken directly from the complete cluster-hour panel.  No
station-level reindex is involved: the cluster-hour panel is complete and
validated, so no NaN can arise.  Test days start after a 28-day history.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

HISTORY = 28

panel = D.build_cluster_hour_panel()
rows = []
for c, g in panel.groupby("cluster"):
    piv = g.pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index()
    assert piv.shape[1] == 24 and piv.shape[0] == 365
    dates = piv.index
    A = piv.to_numpy(dtype=float)
    D.assert_finite(pd.Series(A.ravel()), f"cluster {c} hour matrix")
    for i in range(HISTORY, len(dates)):
        act = A[i]
        pre = A[i - 7]
        rows.append({
            "cluster_id": c, "date": dates[i].date().isoformat(),
            "season": D.SEASON_MAP[dates[i].month],
            "actual_peak_kwh": float(act.max()),
            "pred_peak_kwh": float(pre.max()),
            "gap_kwh": float(act.max() - pre.max()),
            "underestimated": int(act.max() > pre.max()),
            "actual_total_kwh": float(act.sum()),
            "pred_total_kwh": float(pre.sum()),
        })
res = pd.DataFrame(rows)
D.assert_finite(res, "capacity benchmark daily")
D.save_csv(res, "capacity_weekly_naive_daily.csv")

summary = []
for c, h in res.groupby("cluster_id"):
    bins = [("all", h)] + [(s, h[h.season == s]) for s in D.SEASON_ORDER]
    for lab, s in bins:
        if len(s) == 0:
            continue
        pos = s.loc[s.gap_kwh > 0, "gap_kwh"]
        summary.append({
            "cluster_id": c, "group": lab, "n_days": len(s),
            "underestimation_rate": float(s.underestimated.mean()),
            "mean_gap_kwh": float(s.gap_kwh.mean()),
            "mean_positive_gap_kwh": float(pos.mean()) if len(pos) else 0.0,
            "p90_positive_gap_kwh": float(pos.quantile(.9)) if len(pos) else 0.0,
            "actual_peak_p90_kwh": float(s.actual_peak_kwh.quantile(.9)),
            "pred_peak_p90_kwh": float(s.pred_peak_kwh.quantile(.9)),
        })
sm = pd.DataFrame(summary)
D.assert_finite(sm, "capacity benchmark summary")
D.save_csv(sm, "capacity_weekly_naive_summary.csv")

cap = []
for c, g in res.groupby("cluster_id"):
    for q in (.90, .95, .99):
        thr = g.actual_peak_kwh.quantile(q)
        exceed = g.actual_peak_kwh > thr
        cap.append({
            "cluster_id": c, "threshold_quantile": q,
            "capacity_threshold_kwh": float(thr),
            "weekly_naive_exceedance_rate": float((g.pred_peak_kwh > thr).mean()),
            "actual_exceedance_rate": float(exceed.mean()),
            "mean_shortfall_when_actual_exceeds": float((thr - g.actual_peak_kwh[exceed]).mean())
            if exceed.any() else 0.0,
        })
capd = pd.DataFrame(cap)
D.assert_finite(capd, "capacity threshold risk")
D.save_csv(capd, "capacity_threshold_risk.csv")

print("04 capacity benchmark OK")
print(sm[sm.group == "all"].round(4).to_string(index=False))
