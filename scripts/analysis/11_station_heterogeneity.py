# -*- coding: utf-8 -*-
"""11 Station heterogeneity and single-station representativeness.

Sample: the 46 stations with orders on the first day of the window (see
02_common_factor.py for the missing-value policy).  No zero-filled log1p
series is used for the co-movement geometry.

Metrics per cluster:
- mean pairwise correlation of log1p station energy over 52 complete weeks;
- mean pairwise correlation over active station-days only (both stations have
  orders) for the daily short-run view;
- peak-hour agreement: share of station-days with orders whose own daily peak
  hour equals the cluster mode (11:00) and the standard deviation of the
  station peak hour;
- HHI of mean station energy shares;
- cluster mean coincidence index (from the full 53-station aggregate).

Plus a primary-data single-station proxy test (first half selects a station,
second half evaluates it after scaling by the training district-to-station
mean ratio), mirroring the Jiaxing holdout.

Outputs: station_heterogeneity.csv, station_heterogeneity_ci_corr.csv,
         primary_single_station_holdout.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import data as D  # noqa: E402

sh = D.build_station_hour_panel()
meta = D.load_metadata().set_index("充电站ID")["cluster"]
ent = sh[sh["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
always = sorted(ent[ent == ent.min()].index)
s_h = sh[sh["充电站ID"].isin(always)].copy()
s_h["cluster"] = s_h["充电站ID"].map(meta)

sd = D.build_station_day_panel()
sd = sd[sd["充电站ID"].isin(always)].copy()
sd["cluster"] = sd["充电站ID"].map(meta)
daily_piv = sd.pivot_table(index="date", columns="充电站ID", values="energy_kwh",
                           aggfunc="sum", fill_value=0.0)
weekly_piv, _ = D.complete_weeks(daily_piv)

apm = pd.read_csv(D.OUT / "annual_peak_policy_metrics.csv")
apm = apm[apm["group"] == "all"].set_index("cluster_id")

rows, ho_rows = [], []
for c in sorted(meta.unique()):
    sts = sorted([s for s in always if meta.get(s) == c])
    W = np.log1p(weekly_piv[sts].to_numpy(float))
    cm = np.corrcoef(W.T)
    iu = np.triu_indices_from(cm, 1)
    pair_weekly = float(np.nanmean(cm[iu]))

    Ld = np.log1p(daily_piv[sts].where(daily_piv[sts] > 0))
    cs = []
    for i in range(len(sts)):
        for j in range(i + 1, len(sts)):
            pair = Ld[[sts[i], sts[j]]].dropna()
            if len(pair) > 30:
                cs.append(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
    pair_daily_active = float(np.nanmean(cs)) if cs else np.nan

    sday = s_h[(s_h.cluster == c) & (s_h["energy_kwh"] > 0)]
    ph = sday.loc[sday.groupby(["date", "充电站ID"])["energy_kwh"].idxmax(),
                  ["date", "充电站ID", "hour"]]
    agree = float((ph["hour"] == 11).mean())
    hour_sd = float(ph["hour"].std())

    em = daily_piv[sts].mean()
    hhi = float(((em / em.sum()) ** 2).sum())

    rows.append({"cluster": c, "n_stations": len(sts),
                 "ci_mean": float(apm.loc[c, "coincident_mean"]),
                 "pairwise_weekly_corr": pair_weekly,
                 "pairwise_daily_active_corr": pair_daily_active,
                 "peak_hour_agreement": agree, "peak_hour_sd": hour_sd,
                 "hhi_station_energy": hhi, "n_station_days": int(len(ph))})

    # primary single-station proxy holdout (daily target = cluster daily peak,
    # plus the daily energy total for comparison), mirroring the Jiaxing test
    sday_c = s_h[(s_h.cluster == c) & (s_h["energy_kwh"] > 0)]
    P = sday_c.groupby(["date", "hour"])["energy_kwh"].sum().groupby("date").max()
    st_peak = sday_c.groupby(["date", "充电站ID"])["energy_kwh"].max().unstack(fill_value=0)
    st_energy = sday_c.groupby(["date", "充电站ID"])["energy_kwh"].sum().unstack(fill_value=0)
    for tname, target, mat in [("daily_peak", P, st_peak), ("daily_energy", P * np.nan, st_energy)]:
        if tname == "daily_energy":
            target = st_energy.sum(axis=1)
        mat = mat.reindex(target.index).fillna(0.0)
        first = target.index[:len(target) // 2]
        second = target.index[len(target) // 2:]
        corr_tr = mat.loc[first].corrwith(target.loc[first])
        best = str(corr_tr.idxmax())
        vol = str(mat.loc[first].mean().idxmax())
        for sel, s in [("selected_best_train", best), ("selected_top_volume", vol)]:
            scale = target.loc[first].mean() / max(mat.loc[first, s].mean(), 1e-9)
            pred = mat.loc[second, s] * scale
            y = target.loc[second]
            ho_rows.append({"cluster": c, "target": tname, "selection": sel,
                            "selected_station": s, "train_corr": float(corr_tr[s]),
                            "test_corr": float(np.corrcoef(pred, y)[0, 1]),
                            "test_r2": float(r2_score(y, pred)),
                            "test_wape": float(np.abs(y - pred).sum() / y.sum())})

out = pd.DataFrame(rows)
D.save_csv(out, "station_heterogeneity.csv")
cc = out.drop(columns=["cluster"]).corr()["ci_mean"].drop("ci_mean")
D.save_csv(cc.rename("corr_with_ci").reset_index().rename(columns={"index": "metric"}),
           "station_heterogeneity_ci_corr.csv")
D.save_csv(pd.DataFrame(ho_rows), "primary_single_station_holdout.csv")

print("11 station heterogeneity OK (46 stations)")
print(out.round(3).to_string(index=False))
print("\ncorrelation with cluster mean CI:")
print(cc.round(3).to_string())
print("\nprimary single-station holdout (first half / second half):")
print(pd.DataFrame(ho_rows).round(3).to_string(index=False))
