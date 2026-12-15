# -*- coding: utf-8 -*-
"""12 Utilisation-conditioned co-movement test (aggregate proxy).

Missing-value policy (v3): the daily co-movement geometry is computed on the
288 "complete days" on which all 46 station-level sample stations have orders
(no zero-fill in log space).  Co-movement is the cross-station pair-product
ratio R of the two-way (station + date) fixed-effects residuals of log1p
station-day energy; cluster-day utilisation is U = sum orders / sum active
charging guns (released daily aggregates).

The test asks whether R is lower (substitution) or higher (synchronised busy
periods) on high-utilisation days.  Pooled fixed-effects regression of R on
within-cluster centred U, cluster FE, standard errors clustered by date.

Outputs:
  utilisation_comovement_daily.csv
  utilisation_comovement_summary.csv
  utilisation_comovement_regression.csv
  utilisation_comovement_sample.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import json  # noqa: E402

import data as D  # noqa: E402

sd = D.build_station_day_panel()
meta = D.load_metadata().set_index("充电站ID")["cluster"]
ent = sd[sd["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
always = sorted(ent[ent == ent.min()].index)

piv = sd[sd["充电站ID"].isin(always)].pivot_table(
    index="date", columns="充电站ID", values="energy_kwh", aggfunc="sum", fill_value=0.0)
complete = (piv > 0).all(axis=1)
piv_c = piv[complete]
L = np.log1p(piv_c.to_numpy(float)).copy()
for _ in range(10):
    L -= L.mean(axis=0, keepdims=True)
    L -= L.mean(axis=1, keepdims=True)
R = pd.DataFrame(L, index=piv_c.index, columns=piv_c.columns)

d = D.load_daily()
d = d[(d["date"] >= D.ANALYSIS_START) & (d["date"] <= D.ANALYSIS_END)].copy()
d = d[d["充电站ID"].isin(always)].copy()
d["cluster"] = d["充电站ID"].map(meta)
assert d["活跃充电枪数"].notna().all() and (d["活跃充电枪数"] > 0).all()
cdU = (d.groupby(["cluster", "date"])[["订单数", "活跃充电枪数"]].sum()
        .assign(U=lambda x: x["订单数"] / x["活跃充电枪数"])["U"])

rows = []
for c in sorted(meta.unique()):
    sts = [s for s in piv_c.columns if meta.get(s) == c]
    n = len(sts)
    vals = R[sts].to_numpy()
    var = (vals ** 2).mean(axis=1)
    cross = (vals.sum(axis=1) ** 2 - (vals ** 2).sum(axis=1)) / (n * (n - 1))
    ratio = cross / np.maximum(var, 1e-12)
    U = cdU.loc[c].reindex(piv_c.index)
    for dd, r_, u_ in zip(piv_c.index, ratio, U.to_numpy()):
        rows.append({"cluster": c, "date": dd.date().isoformat(),
                     "U": float(u_) if np.isfinite(u_) else np.nan, "ratio": float(r_)})
daily = pd.DataFrame(rows)
D.save_csv(daily, "utilisation_comovement_daily.csv")

summ = []
for c, g in daily.groupby("cluster"):
    g2 = g.dropna(subset=["U", "ratio"])
    hi = g2["U"] >= g2["U"].quantile(0.9)
    summ.append({
        "cluster": c, "n_days": int(len(g2)),
        "ratio_mean": float(g2["ratio"].mean()),
        "ratio_hiU": float(g2.loc[hi, "ratio"].mean()),
        "ratio_other": float(g2.loc[~hi, "ratio"].mean()),
        "corr_ratio_U": float(np.corrcoef(g2["ratio"], g2["U"])[0, 1]),
    })
summ = pd.DataFrame(summ)
D.save_csv(summ, "utilisation_comovement_summary.csv")

d2 = daily.dropna(subset=["U", "ratio"]).copy()
d2["Uc"] = d2["U"] - d2.groupby("cluster")["U"].transform("mean")
for _ in range(10):
    d2["Uc"] = d2["Uc"] - d2.groupby("cluster")["Uc"].transform("mean")
    d2["ratio"] = d2["ratio"] - d2.groupby("cluster")["ratio"].transform("mean")
b = float(d2["Uc"] @ d2["ratio"] / (d2["Uc"] @ d2["Uc"]))
e = d2["ratio"].to_numpy() - b * d2["Uc"].to_numpy()
sc = (d2["Uc"].to_numpy() * e)
se = float(np.sqrt(np.sum(pd.Series(sc).groupby(d2["date"]).sum() ** 2) /
                   (d2["Uc"] @ d2["Uc"]) ** 2))
reg = pd.DataFrame([{"term": "U_centred", "beta": b, "se": se, "t": b / se,
                     "n_obs": int(len(d2)), "n_clusters": 7}])
D.save_csv(reg, "utilisation_comovement_regression.csv")

with open(D.OUT / "utilisation_comovement_sample.json", "w", encoding="utf-8") as f:
    json.dump({"stations": int(len(always)), "complete_days": int(complete.sum()),
               "total_days": int(len(piv)), "cluster_day_obs": int(len(d2))}, f, indent=2)

print("12 utilisation-conditioned co-movement OK (complete-day sample, %d days)" % int(complete.sum()))
print(summ.round(3).to_string(index=False))
print("\npooled FE regression (R on centred U, cluster FE, SE by date):")
print(reg.round(4).to_string(index=False))
