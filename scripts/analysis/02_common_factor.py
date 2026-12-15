# -*- coding: utf-8 -*-
"""02 Common temporal demand: weekly common factor + residual test.

Missing-value policy (v3)
-------------------------
The released aggregate contains a station-hour/day row only when orders exist.
For *aggregate* quantities (cluster sums, peaks, forecasts) an absent row
contributes zero energy and is zero-filled (see lib/data.py).
For *station-level* time-series geometry a zero-filled daily log1p series is
not used: a station that starts (or resumes) after a gap creates a large
0 -> positive step that dominates variance-based decompositions.  Instead:
  * sample = the 46 stations with orders on the first day of the window
    (stations that open later - S004, S014, S026, S040, S049, S053, S054 -
    are excluded from station-level metrics; they remain in cluster sums);
  * time resolution = 52 complete 7-day weeks (2025-09-01..2026-08-30;
    the final single day 2026-08-31 is excluded from the weekly geometry);
    log1p weekly totals; 2 of 2392 station-weeks are zero.  This removes the
    day-level zero artifacts and avoids a one-day 'week' at the window edge;
  * a supplementary daily measure uses only active station-days (both
    stations have orders): mean pairwise correlation of log1p daily energy.

(a) Weekly station x week log1p matrix -> PC1 share, station R2 against the
    PC1 score, mean pairwise correlation.
(b) Non-competition check on weekly residuals after removing the rank-one
    factor: observed mean pairwise residual correlation vs a parametric
    rank-one null (independent Gaussian residuals, same per-station variance).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import data as D  # noqa: E402

RNG_SEED = 0
N_SIM = 500

sd_all = D.build_station_day_panel()
meta = D.load_metadata().set_index("充电站ID")["cluster"]
entry = sd_all[sd_all["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
always = sorted(entry[entry == entry.min()].index)
sd_all["cluster"] = sd_all["充电站ID"].map(meta)

# document the stations excluded from station-level metrics
excl_rows = []
for s in sorted(entry.index.difference(always)):
    c = meta.get(s, None)
    ctot = sd_all.loc[sd_all["cluster"] == c, "energy_kwh"].sum()
    stot = sd_all.loc[sd_all["充电站ID"] == s, "energy_kwh"].sum()
    excl_rows.append({"station": s, "cluster": c, "entry_date": str(entry[s].date()),
                      "energy_share_of_cluster": float(stot / ctot) if ctot else np.nan})
D.save_csv(pd.DataFrame(excl_rows), "common_factor_excluded_stations.csv")

sd = sd_all[sd_all["充电站ID"].isin(always)].copy()
daily_piv = sd.pivot_table(index="date", columns="充电站ID", values="energy_kwh",
                           aggfunc="sum", fill_value=0.0)
weekly_piv, n_weeks = D.complete_weeks(daily_piv)

rows, r2_rows, test_rows = [], [], []
rng = np.random.default_rng(RNG_SEED)

for cl in sorted(meta.unique()):
    sts = [s for s in weekly_piv.columns if meta.get(s) == cl]
    W = np.log1p(weekly_piv[sts].to_numpy(float))
    Xc = W - W.mean(axis=0)
    pca = PCA(n_components=1).fit(Xc)
    scores = pca.transform(Xc)[:, 0]
    r2 = np.array([np.corrcoef(Xc[:, j], scores)[0, 1] ** 2 for j in range(Xc.shape[1])])
    cm = np.corrcoef(W.T)
    iu = np.triu_indices_from(cm, 1)
    pair_weekly = float(np.nanmean(cm[iu]))

    # daily co-movement on active days only (no zero days)
    Ld = np.log1p(daily_piv[sts].where(daily_piv[sts] > 0))
    cs = []
    for i in range(len(sts)):
        for j in range(i + 1, len(sts)):
            pair = Ld[[sts[i], sts[j]]].dropna()
            if len(pair) > 30:
                cs.append(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
    pair_daily_active = float(np.nanmean(cs)) if cs else np.nan

    rows.append({"cluster": cl, "n_stations": Xc.shape[1], "n_weeks": int(Xc.shape[0]),
                 "pc1_share": float(pca.explained_variance_ratio_[0]),
                 "station_r2_mean": float(r2.mean()),
                 "station_r2_min": float(r2.min()), "station_r2_max": float(r2.max()),
                 "pairwise_weekly_corr": pair_weekly,
                 "pairwise_daily_active_corr": pair_daily_active})
    for st, v in zip(sts, r2):
        r2_rows.append({"cluster": cl, "station": st, "station_r2": float(v)})

    loading = pca.components_[0]
    resid = Xc - np.outer(scores, loading)
    sigma = resid.std(axis=0, ddof=1)
    sigma = np.where(sigma > 0, sigma, 1e-9)

    def mean_pair_corr(mat):
        cm = np.corrcoef(mat, rowvar=False)
        iu = np.triu_indices_from(cm, 1)
        v = cm[iu]
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan

    obs = mean_pair_corr(resid)
    null = np.empty(N_SIM)
    for b in range(N_SIM):
        E = rng.normal(size=Xc.shape) * sigma
        Xs = np.outer(scores, loading) + E
        Xs = Xs - Xs.mean(axis=0)
        p1 = PCA(n_components=1).fit(Xs)
        rs = Xs - np.outer(p1.transform(Xs)[:, 0], p1.components_[0])
        null[b] = mean_pair_corr(rs)
    p_lower = float((null <= obs).mean())
    test_rows.append({"cluster": cl, "n_stations": Xc.shape[1], "n_weeks": int(Xc.shape[0]),
                      "observed_mean_residual_corr": obs,
                      "null_mean": float(null.mean()),
                      "null_p05": float(np.quantile(null, 0.05)),
                      "null_p95": float(np.quantile(null, 0.95)),
                      "p_lower_tail": p_lower, "n_sim": N_SIM,
                      "interpretation": ("not more negative than rank-one null" if p_lower > 0.05
                                         else "significantly more negative than null")})

# ---- robustness: include the two first-week starters (S004, S049) ----
week1 = sorted(entry[entry <= pd.Timestamp("2025-09-08")].index)
sd_w = sd_all[sd_all["充电站ID"].isin(week1)].copy()
wk_piv = sd_w.pivot_table(index="date", columns="充电站ID", values="energy_kwh",
                          aggfunc="sum", fill_value=0.0)
wk_piv, _ = D.complete_weeks(wk_piv)
rob_rows = []
for cl in sorted(meta.unique()):
    sts = [x for x in wk_piv.columns if meta.get(x) == cl]
    W = np.log1p(wk_piv[sts].to_numpy(float))
    Xc = W - W.mean(axis=0)
    p1 = PCA(n_components=1).fit(Xc)
    sc = p1.transform(Xc)[:, 0]
    r2 = np.array([np.corrcoef(Xc[:, j], sc)[0, 1] ** 2 for j in range(Xc.shape[1])])
    cm = np.corrcoef(W.T)
    iu = np.triu_indices_from(cm, 1)
    rob_rows.append({"sample": "first_week_present_48", "cluster": cl, "n_stations": len(sts),
                     "weekly_pc1_share": float(p1.explained_variance_ratio_[0]),
                     "station_r2_mean": float(r2.mean()),
                     "pairwise_weekly_corr": float(np.nanmean(cm[iu]))})
D.save_csv(pd.DataFrame(rob_rows), "common_factor_robustness.csv")

D.save_csv(pd.DataFrame(rows), "common_factor_pc1.csv")
D.save_csv(pd.DataFrame(r2_rows), "common_factor_station_r2.csv")
D.save_csv(pd.DataFrame(test_rows), "common_factor_residual_test.csv")
print(rob_rows)
print("02 common factor OK (weekly, %d stations)" % len(always))
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(pd.DataFrame(test_rows)[["cluster", "observed_mean_residual_corr", "null_mean",
                               "p_lower_tail"]].round(4).to_string(index=False))
