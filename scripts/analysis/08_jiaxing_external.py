# -*- coding: utf-8 -*-
"""08 Jiaxing external validation.

Missing-value policy (v3):
- common-factor geometry: 104 complete 7-day weeks (2020-01-01..2021-12-28;
  the trailing 3 days are excluded) of the posts present on the first day of
  the Jiaxing series (63 of 92 posts).  Missing/zero-order days stay zero;
  daily short-run correlations use active days only (both posts have orders).
- representative-post holdout: candidates are the 63 start-present posts;
  the target is the full district total (all 92 posts, daily sums) and,
  separately, the full district daily peak (district-hour data).  First half
  selects the post, second half evaluates after scaling by the training
  district-to-post mean ratio.
- peak calibration: unchanged, district daily peak (all posts), 70/10/20 split.

Outputs:
  jiaxing_common_factor.csv
  jiaxing_representative_holdout.csv        (daily district total target)
  jiaxing_representative_holdout_peak.csv   (daily district peak target)
  jiaxing_peak_calibration.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402

import data as D  # noqa: E402

JX = D.JIAXING
ph = pd.read_csv(JX / "post_hour.csv")
ph["date"] = pd.to_datetime(ph["date"])
ph["post_id"] = ph["post_id"].astype(str)
D.assert_finite(ph, "jiaxing post_hour")
dh = pd.read_csv(JX / "district_hour.csv")
dh["date"] = pd.to_datetime(dh["date"])
D.assert_finite(dh, "jiaxing district_hour")

JX_START = pd.Timestamp("2020-01-01")
JX_END = pd.Timestamp("2021-12-31")
ph = ph[(ph["date"] >= JX_START) & (ph["date"] <= JX_END)].copy()
dh = dh[(dh["date"] >= JX_START) & (dh["date"] <= JX_END)].copy()

daily_all = ph.groupby(["district_id", "post_id", "date"], as_index=False)["energy_kwh"].sum()
entry = daily_all[daily_all["energy_kwh"] > 0].groupby("post_id")["date"].min()
jx_posts = sorted(entry[entry <= JX_START].index)
daily63 = daily_all[daily_all["post_id"].isin(jx_posts)].copy()
ph63 = ph[ph["post_id"].isin(jx_posts)].copy()

# ---- (a) weekly common factor + daily active-day correlations ----
cf_rows, ho_total, ho_peak = [], [], []
for dist in sorted(ph["district_id"].unique()):
    g = daily63[daily63["district_id"] == dist]
    piv = g.pivot_table(index="date", columns="post_id", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index()
    full_dates = pd.date_range(JX_START, JX_END)
    wk, n_weeks_jx = D.complete_weeks(piv.reindex(full_dates).fillna(0.0))
    X = np.log1p(wk.to_numpy(float))
    pca = PCA(n_components=1).fit(X - X.mean(axis=0))
    cm = np.corrcoef(X.T)
    pair = cm[np.triu_indices_from(cm, 1)]

    L = np.log1p(piv.where(piv > 0))
    cs = []
    cols = list(piv.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pr = L[[cols[i], cols[j]]].dropna()
            if len(pr) > 30:
                cs.append(np.corrcoef(pr.iloc[:, 0], pr.iloc[:, 1])[0, 1])

    tot_all = daily_all.loc[daily_all["district_id"] == dist].groupby("date")["energy_kwh"].sum()
    sample_share = float(piv.sum().sum() / tot_all.sum())
    cf_rows.append({"district_id": dist, "n_posts": piv.shape[1],
                    "n_posts_all": int(daily_all.loc[daily_all["district_id"] == dist]["post_id"].nunique()),
                    "sample_energy_share": sample_share,
                    "n_days": int(len(piv)), "n_weeks": int(n_weeks_jx),
                    "pc1_share": float(pca.explained_variance_ratio_[0]),
                    "mean_pairwise_corr": float(np.nanmean(pair)),
                    "median_pairwise_corr": float(np.nanmedian(pair)),
                    "active_day_pair_corr": float(np.nanmean(cs)) if cs else np.nan})

    # --- holdout, full district total (all posts), candidates from 63 ---
    daily_tot = tot_all.reindex(piv.index).fillna(0.0)
    idx = piv.index
    cut = idx[len(idx) // 2]
    first, second = idx < cut, idx >= cut
    corrs = piv.loc[first].corrwith(daily_tot.loc[first])
    best = str(corrs.idxmax())
    top = str(piv.loc[first].mean().idxmax())
    for label, post in [("selected_best_train", best), ("selected_top_volume", top)]:
        scale = daily_tot.loc[first].mean() / max(piv.loc[first, post].mean(), 1e-9)
        pred = piv.loc[second, post] * scale
        y = daily_tot.loc[second]
        ho_total.append({"district_id": dist, "selection": label, "selected_post": post,
                         "train_corr": float(corrs[post]),
                         "test_corr": float(piv.loc[second, post].corr(y)),
                         "test_r2": float(r2_score(y, pred)),
                         "test_wape": float(np.abs(y - pred).sum() / (y.sum() + 1e-9))})

    # --- holdout, full district daily peak, candidates from 63 ---
    dg = dh[dh["district_id"] == dist]
    dpeak = (dg.groupby(["date", "hour"])["energy_kwh"].sum().groupby("date").max()
             .reindex(piv.index))
    ppeak63 = (ph63[ph63["district_id"] == dist].groupby(["date", "post_id"])["energy_kwh"]
               .max().unstack(fill_value=0).reindex(piv.index).fillna(0.0))
    pcor = ppeak63.loc[first].corrwith(dpeak.loc[first])
    pbest = str(pcor.idxmax())
    ptop = str(ppeak63.loc[first].mean().idxmax())
    for label, post in [("selected_best_train", pbest), ("selected_top_volume", ptop)]:
        scale = dpeak.loc[first].mean() / max(ppeak63.loc[first, post].mean(), 1e-9)
        pred = ppeak63.loc[second, post] * scale
        y = dpeak.loc[second]
        ho_peak.append({"district_id": dist, "selection": label, "selected_post": post,
                        "train_corr": float(pcor[post]),
                        "test_corr": float(ppeak63.loc[second, post].corr(y)),
                        "test_r2": float(r2_score(y, pred)),
                        "test_wape": float(np.abs(y - pred).sum() / (y.sum() + 1e-9))})

D.save_csv(pd.DataFrame(cf_rows), "jiaxing_common_factor.csv")
D.save_csv(pd.DataFrame(ho_total), "jiaxing_representative_holdout.csv")
D.save_csv(pd.DataFrame(ho_peak), "jiaxing_representative_holdout_peak.csv")

# ---- (c) district daily-peak calibration: Direct Q90 vs PT-CQR ----
def hgb_q(q, seed=0):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=300,
                                         learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=seed)


def peak_feats(dp, dt, dow, mo, day):
    pp = np.pad(dp[max(0, day - 7):day], (7 - len(dp[max(0, day - 7):day]), 0))
    pt = np.pad(dt[max(0, day - 7):day], (7 - len(dt[max(0, day - 7):day]), 0))
    return np.r_[pp, pt, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                 np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)]


cal_rows = []
for dist, g in dh.groupby("district_id"):
    pivh = (g.pivot_table(index="date", columns="hour", values="energy_kwh",
                          aggfunc="sum", fill_value=0.0).sort_index())
    pivh = pivh.reindex(columns=range(24), fill_value=0.0)
    arr = pivh.to_numpy(dtype=float)
    dp, dt = arr.max(axis=1), arr.sum(axis=1)
    dates = pivh.index
    n = len(dp)
    n_test, n_cal = int(n * 0.20), int(n * 0.10)
    test_start = n - n_test
    cal_start = test_start - n_cal
    days = np.arange(7, n)
    dows = dates.dayofweek.to_numpy()
    mos = dates.month.to_numpy()
    X = np.array([peak_feats(dp, dt, dows[d], mos[d], d) for d in days])
    mu, sd = dp[7:cal_start].mean(), dp[7:cal_start].std() or 1.0
    y = (dp - mu) / sd
    fit_mask = days < cal_start
    cal_mask = (days >= cal_start) & (days < test_start)
    test_mask = days >= test_start
    m10 = hgb_q(0.1).fit(X[fit_mask], y[days[fit_mask]])
    m90 = hgb_q(0.9).fit(X[fit_mask], y[days[fit_mask]])
    E = np.maximum(m10.predict(X[cal_mask]) - y[days[cal_mask]],
                   y[days[cal_mask]] - m90.predict(X[cal_mask]))
    qq = np.quantile(E, 0.9 * (1 + 1 / len(E)))
    u_d = m90.predict(X[test_mask])
    u_c = u_d + qq
    yt = y[days[test_mask]]
    cal_rows.append({"district": dist, "n_test_days": int(test_mask.sum()),
                     "direct_q90_under_pct": float((u_d < yt).mean() * 100),
                     "cqr_under_pct": float((u_c < yt).mean() * 100),
                     "improvement_pp": float(((u_d < yt).mean() - (u_c < yt).mean()) * 100)})
cal = pd.DataFrame(cal_rows)
cal.loc[len(cal)] = {"district": "Combined", "n_test_days": int(cal["n_test_days"].sum()),
                     "direct_q90_under_pct": float(cal["direct_q90_under_pct"].mean()),
                     "cqr_under_pct": float(cal["cqr_under_pct"].mean()),
                     "improvement_pp": float(cal["improvement_pp"].mean())}
D.save_csv(cal, "jiaxing_peak_calibration.csv")

print("08 Jiaxing external OK (%d start-present posts of %d)" % (len(jx_posts), ph["post_id"].nunique()))
print(pd.DataFrame(cf_rows).round(3).to_string(index=False))
print(pd.DataFrame(ho_total).round(3).to_string(index=False))
print(pd.DataFrame(ho_peak).round(3).to_string(index=False))
print(cal.round(2).to_string(index=False))
