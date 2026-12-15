# -*- coding: utf-8 -*-
"""Two- and three-station training-period proxies.

The single-station holdout shows that one station is a poor proxy. A practical
multi-station monitoring design can select a small number of stations during a
training period. We test top-1/2/3 selections by training-period correlation
or mean volume; the proxy is the daily peak of the summed hourly load of the
selected stations, scaled by the training-period district-to-proxy mean ratio.

Output: primary_multi_station_holdout.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import data as D

sh = D.build_station_hour_panel()
meta = D.load_metadata().set_index("充电站ID")["cluster"]
ent = sh[sh["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
always = sorted(ent[ent == ent.min()].index)
s_h = sh[sh["充电站ID"].isin(always)].copy()
s_h["cluster"] = s_h["充电站ID"].map(meta)

panel = D.build_cluster_hour_panel()
rows = []
for c in sorted(meta.unique()):
    sts = sorted([s for s in always if meta.get(s) == c])
    # target cluster daily peak
    piv_c = (panel[panel["cluster"] == c]
             .pivot_table(index="date", columns="hour", values="energy_kwh",
                          aggfunc="sum", fill_value=0.0).sort_index())
    target = piv_c.max(axis=1)
    first = target.index[:len(target) // 2]
    second = target.index[len(target) // 2:]

    # station daily peak for selection correlation
    s_c = s_h[s_h.cluster == c]
    st_peak = (s_c.groupby(["date", "充电站ID"])["energy_kwh"].max()
               .unstack(fill_value=0.0).reindex(target.index).fillna(0.0))
    corr_tr = st_peak.loc[first].corrwith(target.loc[first])
    vol_tr = s_c[s_c.date.isin(first)].groupby("充电站ID")["energy_kwh"].sum()

    for k in [1, 2, 3]:
        for sel in ["best_corr", "top_volume"]:
            if sel == "best_corr":
                chosen = list(corr_tr.sort_values(ascending=False).index[:k])
            else:
                chosen = list(vol_tr.sort_values(ascending=False).index[:k])
            # sum selected station hourly loads, then daily peak
            sub = s_c[s_c["充电站ID"].isin(chosen)]
            proxy = (sub.groupby(["date", "hour"])["energy_kwh"].sum()
                     .unstack(fill_value=0.0)
                     .reindex(index=target.index, columns=range(24))
                     .fillna(0.0).max(axis=1))
            scale = target.loc[first].mean() / max(proxy.loc[first].mean(), 1e-9)
            pred = proxy.loc[second] * scale
            y = target.loc[second]
            rows.append({
                "cluster": c, "k": k, "selection": sel,
                "selected": ";".join(map(str, chosen)),
                "train_corr": float(np.corrcoef(proxy.loc[first], target.loc[first])[0, 1]),
                "test_corr": float(np.corrcoef(pred, y)[0, 1]),
                "test_r2": float(r2_score(y, pred)),
                "test_wape": float(np.abs(y - pred).sum() / y.sum()),
            })

out = pd.DataFrame(rows)
D.save_csv(out, "primary_multi_station_holdout.csv")
print(out.groupby(["k", "selection"])[["test_corr", "test_r2", "test_wape"]]
      .mean().round(3).to_string())
print("22 multi-station proxy OK")
