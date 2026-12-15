# -*- coding: utf-8 -*-
"""01 Data audit.

Documents the released aggregate, the analysis window (2025-09-01..2026-08-31),
station coverage, the zero-fill convention for absent station-days, and runs
every integrity assertion.  Fails loudly on any inconsistency.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

h = D.load_hourly()
d = D.load_daily()
meta = D.load_metadata()

H, Dd = D.ANALYSIS_START, D.ANALYSIS_END
hw = h[(h["date"] >= H) & (h["date"] <= Dd)]
dw = d[(d["date"] >= H) & (d["date"] <= Dd)]

# ---- integrity checks ----
assert set(h["充电站ID"]).issubset(set(meta["充电站ID"]))
assert set(d["充电站ID"]).issubset(set(meta["充电站ID"]))
D.assert_close(float(h["充电量kwh"].sum()), float(d["充电量kwh"].sum()),
               "release energy: hourly vs daily")
D.assert_close(float(hw["充电量kwh"].sum()), float(dw["充电量kwh"].sum()),
               "window energy: hourly vs daily")
assert (h["充电量kwh"] > 0).all() and (d["充电量kwh"] > 0).all()

ch = D.build_cluster_hour_panel()      # asserts no NaN / complete grid / energy identity
sh = D.build_station_hour_panel()      # asserts same
sd = D.build_station_day_panel()

# every cluster-day in the window must have at least one recorded station-day
have = set(map(tuple, sh.loc[sh["energy_kwh"] > 0, ["cluster", "date"]]
               .drop_duplicates().itertuples(index=False, name=None)))
alld = pd.date_range(H, Dd, freq="D")
missing = [(c, t.date().isoformat()) for c in sorted(sh["cluster"].unique())
           for t in alld if (c, t) not in have]
assert not missing, f"cluster-days with no station record: {missing[:10]}"

# ---- station coverage ----
days_total = len(alld)
cov = (d.groupby("充电站ID")["date"]
       .agg(first_order="min", last_order="max", active_days="count").reset_index())
cov = cov.merge(meta, on="充电站ID", how="left").sort_values(["cluster", "充电站ID"])
cov["active_days_in_window"] = [
    int(dw.loc[dw["充电站ID"] == s, "date"].nunique()) for s in cov["充电站ID"]
]
cov["window_coverage_pct"] = (cov["active_days_in_window"] / days_total * 100).round(1)
D.save_csv(cov, "data_station_coverage.csv")

# ---- panel summary ----
summary = []
for c, g in sh.groupby("cluster"):
    sub = sd[sd["cluster"] == c]
    n_st_days = len(sub)
    n_possible = sub["充电站ID"].nunique() * days_total
    summary.append({
        "cluster": c,
        "stations": int(g["充电站ID"].nunique()),
        "days": days_total,
        "total_energy_kwh": float(g["energy_kwh"].sum()),
        "station_days_recorded": int((sub["energy_kwh"] > 0).sum()),
        "station_days_zero_filled": int(n_possible - (sub["energy_kwh"] > 0).sum()),
        "station_day_zero_fill_pct": round(
            (n_possible - (sub["energy_kwh"] > 0).sum()) / n_possible * 100, 1),
        "peak_hour_mode": int(g.groupby("hour")["energy_kwh"].sum().idxmax()),
    })
summary = pd.DataFrame(summary)
D.save_csv(summary, "data_panel_summary.csv")

audit = {
    "release": {
        "date_min": str(h["date"].min().date()), "date_max": str(h["date"].max().date()),
        "hourly_rows": int(len(h)), "daily_rows": int(len(d)),
        "stations_listed": int(meta["充电站ID"].nunique()),
        "stations_with_orders": int(h["充电站ID"].nunique()),
        "clusters": int(meta["cluster"].nunique()),
        "orders": int(h["订单数"].sum()),
        "energy_kwh": float(h["充电量kwh"].sum()),
    },
    "analysis_window": {
        "start": str(H.date()), "end": str(Dd.date()), "days": int(days_total),
        "hourly_rows": int(len(hw)), "daily_rows": int(len(dw)),
        "orders": int(hw["订单数"].sum()),
        "energy_kwh": float(hw["充电量kwh"].sum()),
    },
    "excluded_edge_days": {
        "2025-08-30": float(h.loc[h["date"] == "2025-08-30", "充电量kwh"].sum()),
        "2025-08-31": float(h.loc[h["date"] == "2025-08-31", "充电量kwh"].sum()),
    },
    "convention": ("released aggregates contain only station-hours/days with at "
                   "least one order; an absent station-day means zero energy. "
                   "Complete panels use an explicit reindex(fill_value=0) and "
                   "are validated (no NaN, complete grid, energy identity)."),
    "checks": {
        "hourly_vs_daily_energy_identity": True,
        "analysis_window_energy_identity": True,
        "cluster_hour_panel_complete": True,
        "station_hour_panel_complete": True,
        "no_cluster_day_without_any_record": True,
        "all_energy_positive_in_release": True,
    },
}
D.save_json(audit, "data_audit.json")
print("01 data audit OK")
print(summary.to_string(index=False))
print(f"release energy {h['充电量kwh'].sum():,.3f} kWh | window energy {hw['充电量kwh'].sum():,.3f} kWh")
