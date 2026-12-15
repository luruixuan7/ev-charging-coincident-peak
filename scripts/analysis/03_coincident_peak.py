# -*- coding: utf-8 -*-
"""03 Coincident-peak metrics: daily CI, DS, seasonal/weekday heterogeneity,
bootstrap CI (5,000 resamples of complete cluster-days), valley-energy share.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

RNG_SEED = 20261211
N_BOOT = 5000

panel = D.build_cluster_hour_panel()
dm = D.cluster_day_metrics(panel)

# ---- daily metrics (figure-compatible schema) ----
daily = dm[["cluster", "date", "season", "day_type", "coincident_index",
            "cluster_peak_kwh", "station_peak_sum_kwh", "diversity_saving",
            "peak_hour", "daily_energy_kwh"]].rename(columns={"cluster": "cluster_id"}).copy()
daily["date"] = daily["date"].dt.date.astype(str)
D.save_csv(daily, "annual_daily_peak_metrics.csv")

# ---- grouped summary ----
rows = []
for c, g in daily.groupby("cluster_id"):
    for label, h in [("all", g), ("winter", g[g.season == "winter"]),
                     ("spring", g[g.season == "spring"]), ("summer", g[g.season == "summer"]),
                     ("autumn", g[g.season == "autumn"]),
                     ("weekday", g[g.day_type == "weekday"]),
                     ("weekend", g[g.day_type == "weekend"])]:
        if len(h) == 0:
            continue
        rows.append({
            "cluster_id": c, "group": label, "n_days": len(h),
            "coincident_mean": h.coincident_index.mean(),
            "coincident_median": h.coincident_index.median(),
            "coincident_p10": h.coincident_index.quantile(.1),
            "coincident_p90": h.coincident_index.quantile(.9),
            "diversity_saving_mean": h.diversity_saving.mean(),
            "peak_kwh_mean": h.cluster_peak_kwh.mean(),
            "peak_kwh_p90": h.cluster_peak_kwh.quantile(.9),
            "peak_hour_mode": int(h.peak_hour.mode().iloc[0]),
        })
summary = pd.DataFrame(rows)
D.save_csv(summary, "annual_peak_policy_metrics.csv")

# ---- bootstrap CI of means (complete cluster-days as resampling unit) ----
rng = np.random.default_rng(RNG_SEED)
boot_rows = []
for c, g in daily.groupby("cluster_id"):
    for label, h in [("all", g), ("winter", g[g.season == "winter"]),
                     ("spring", g[g.season == "spring"]), ("summer", g[g.season == "summer"]),
                     ("autumn", g[g.season == "autumn"]),
                     ("weekday", g[g.day_type == "weekday"]),
                     ("weekend", g[g.day_type == "weekend"])]:
        if len(h) < 20:
            continue
        arr = h[["coincident_index", "diversity_saving", "cluster_peak_kwh"]].to_numpy()
        boots = np.array([arr[rng.integers(0, len(arr), len(arr))].mean(axis=0)
                          for _ in range(N_BOOT)])
        m = arr.mean(axis=0)
        boot_rows.append({
            "cluster_id": c, "group": label, "n_days": len(h),
            "coincident_mean": m[0],
            "coincident_ci_low": np.quantile(boots[:, 0], .025),
            "coincident_ci_high": np.quantile(boots[:, 0], .975),
            "diversity_saving_mean": m[1],
            "saving_ci_low": np.quantile(boots[:, 1], .025),
            "saving_ci_high": np.quantile(boots[:, 1], .975),
            "peak_mean_kwh": m[2],
            "peak_ci_low": np.quantile(boots[:, 2], .025),
            "peak_ci_high": np.quantile(boots[:, 2], .975),
        })
boot = pd.DataFrame(boot_rows)
D.save_csv(boot, "annual_peak_bootstrap_ci.csv")

# ---- valley-price energy share (descriptive, manuscript's TOU valley hours) ----
vrows = []
valley = set(D.TOU_VALLEY_HOURS)
for (c, season), g in panel.groupby(["cluster", "season"]):
    tot = g["energy_kwh"].sum()
    v = g[g["hour"].isin(valley)]["energy_kwh"].sum()
    vrows.append({"cluster": c, "season": season, "valley_share": v / tot})
val = pd.DataFrame(vrows).pivot(index="cluster", columns="season", values="valley_share")
val["all"] = [panel.loc[(panel.cluster == c) & (panel.hour.isin(valley)), "energy_kwh"].sum()
              / panel.loc[panel.cluster == c, "energy_kwh"].sum()
              for c in sorted(panel.cluster.unique())]
D.save_csv(val.reset_index(), "valley_energy_share.csv")

# ---- aggregation premium: sum of station peaks vs cluster peak ----
dm = pd.read_csv(D.OUT / "annual_daily_peak_metrics.csv")
prem = []
for c, g in dm.groupby("cluster_id"):
    P = g["cluster_peak_kwh"].mean(); S = g["station_peak_sum_kwh"].mean()
    prem.append({"cluster_id": c, "mean_cluster_peak_kwh": float(P),
                 "mean_station_peak_sum_kwh": float(S),
                 "excess_pct": float((S / P - 1) * 100),
                 "excess_kwh_per_day": float(S - P),
                 "p90_cluster_peak_kwh": float(np.quantile(g["cluster_peak_kwh"], .9)),
                 "p90_station_peak_sum_kwh": float(np.quantile(g["station_peak_sum_kwh"], .9))})
D.save_csv(pd.DataFrame(prem), "aggregation_premium.csv")

print("03 coincident peak OK")
print(summary[summary.group == "all"].round(4).to_string(index=False))
print(boot[boot.group == "all"][["cluster_id", "coincident_mean",
                                 "coincident_ci_low", "coincident_ci_high"]].round(4).to_string(index=False))
print(val.round(3).to_string())
print(pd.DataFrame(prem).round(1).to_string(index=False))
