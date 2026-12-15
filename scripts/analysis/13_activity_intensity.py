# -*- coding: utf-8 -*-
"""13 Activity intensity and temporal flexibility at the station-day level.

The released aggregates contain no user identifiers, so the earlier
transaction-level heavy-user analysis cannot be reconstructed.  The released
daily and hourly aggregates do contain the daily active-vehicle count, the
order count and hourly demand, so an aggregate analogue is computed here:

- sessions_per_vehicle = orders / active vehicles (charging intensity);
- energy_per_vehicle  = kWh / active vehicles;
- effective_price     = total payment / kWh (electricity + service fee);
- hour_entropy        = entropy of the station-day order distribution over
  the 24 hours (nats);
- valley_share       = valley-price energy share of the station-day.

"High-intensity" station-days are the top decile of sessions_per_vehicle.
The script reports the top-decile vs bottom-half comparison, correlations,
and the station-day concentration of energy and active vehicles.

Outputs:
  activity_intensity_summary.csv
  activity_intensity_corr.csv
  activity_intensity_station_day.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

meta = D.load_metadata().set_index("充电站ID")["cluster"]
daily = D.load_daily()
daily = daily[(daily["date"] >= D.ANALYSIS_START) & (daily["date"] <= D.ANALYSIS_END)].copy()
daily["cluster"] = daily["充电站ID"].map(meta)

h = D.load_hourly()
h = h[(h["date"] >= D.ANALYSIS_START) & (h["date"] <= D.ANALYSIS_END)].copy()
orders = h.pivot_table(index=["充电站ID", "date"], columns="hour", values="订单数",
                       aggfunc="sum", fill_value=0).reindex(columns=range(24), fill_value=0)
p = orders.to_numpy(float) / np.maximum(orders.sum(axis=1).to_numpy()[:, None], 1.0)
with np.errstate(divide="ignore", invalid="ignore"):
    ent = -(np.where(p > 0, p * np.log(p), 0.0)).sum(axis=1)
entropy = pd.Series(ent, index=orders.index)

valley = h[h["hour"].isin(D.TOU_VALLEY_HOURS)].groupby(["充电站ID", "date"])["充电量kwh"].sum()
tot = h.groupby(["充电站ID", "date"])["充电量kwh"].sum()
vshare = valley.reindex(tot.index).fillna(0.0) / tot

dd = daily.set_index(["充电站ID", "date"])
dd["hour_entropy"] = entropy.reindex(dd.index)
dd["valley_share"] = vshare.reindex(dd.index)
dd = dd.reset_index()
dd["sessions_per_vehicle"] = dd["订单数"] / dd["活跃车辆数"].replace(0, np.nan)
dd["energy_per_vehicle"] = dd["充电量kwh"] / dd["活跃车辆数"].replace(0, np.nan)
dd["effective_price"] = dd["交易金额"] / dd["充电量kwh"]

keep = ["充电站ID", "cluster", "date", "订单数", "充电量kwh", "活跃车辆数", "活跃充电枪数",
        "sessions_per_vehicle", "energy_per_vehicle", "effective_price",
        "hour_entropy", "valley_share"]
dd = dd[keep]

# A small number of station-days report orders but a zero active-vehicle count.
# The active-vehicle field is treated as missing on those days and they are
# excluded from the per-vehicle ratios (documented in the coverage file).
n_all = len(dd)
excluded = dd[dd["活跃车辆数"] <= 0]
dd = dd[dd["活跃车辆数"] > 0].copy()
assert np.isfinite(dd[["sessions_per_vehicle", "energy_per_vehicle", "effective_price",
                       "hour_entropy", "valley_share"]].to_numpy()).all()
D.save_csv(pd.DataFrame([{
    "station_days_total": int(n_all), "station_days_excluded_zero_vehicles": int(len(excluded)),
    "excluded_order_share": float(excluded["订单数"].sum() / dd["订单数"].sum()),
    "excluded_energy_share": float(excluded["充电量kwh"].sum() / dd["充电量kwh"].sum()),
}]), "activity_intensity_coverage.csv")
D.save_csv(dd, "activity_intensity_station_day.csv")

q = dd["sessions_per_vehicle"]
hi = q >= q.quantile(0.90)
lo = q <= q.quantile(0.50)
metrics = ["sessions_per_vehicle", "energy_per_vehicle", "effective_price",
           "hour_entropy", "valley_share", "活跃车辆数", "活跃充电枪数", "充电量kwh", "订单数"]
summ = []
for m in metrics:
    summ.append({"metric": m, "all": float(dd[m].mean()),
                 "high_intensity": float(dd.loc[hi, m].mean()),
                 "low_intensity": float(dd.loc[lo, m].mean())})
summ = pd.DataFrame(summ)
D.save_csv(summ, "activity_intensity_summary.csv")

corr = dd[["sessions_per_vehicle", "energy_per_vehicle", "effective_price",
           "hour_entropy", "valley_share"]].corr()
D.save_csv(corr.reset_index().rename(columns={"index": "variable"}),
           "activity_intensity_corr.csv")

top = dd["充电量kwh"].sort_values(ascending=False)
n_top = max(1, int(len(dd) * 0.10))
conc = pd.DataFrame([
    {"quantity": "energy", "top10pct_share": float(top.head(n_top).sum() / top.sum())},
    {"quantity": "active_vehicles",
     "top10pct_share": float(dd["活跃车辆数"].sort_values(ascending=False).head(n_top).sum()
                             / dd["活跃车辆数"].sum())},
])
D.save_csv(conc, "activity_intensity_concentration.csv")

print("13 activity intensity OK")
print(summ.round(3).to_string(index=False))
print("\ncorrelations:")
print(corr.round(3).to_string())
print("\nconcentration:")
print(conc.round(4).to_string(index=False))
