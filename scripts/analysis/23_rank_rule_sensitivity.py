# -*- coding: utf-8 -*-
"""Static finite-sample rank-rule sensitivity for batch calibration methods.

The adaptive methods use the exact order statistic ceil((1-alpha)(n+1)),
capped at n. Batch methods in the comparison use linear interpolation at
p=(1-alpha)(1+1/n). This script compares the two rules on the static split for
Peak-targeted CQR, OS-CQR, EnbPI and local split conformal, using the same
dates, features and models as 14_sync_adaptive_conformal.py.

Output: rank_rule_sensitivity_static.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import data as D

ALPHA = 0.1
SEED = 0
FIT_DAYS = np.arange(7, 230)
CAL_DAYS = np.arange(256, 292)
TEST_DAYS = np.arange(292, 365)
VALLEY = set(D.TOU_VALLEY_HOURS)
panel = D.build_cluster_hour_panel()
clusters = sorted(panel["cluster"].unique())


def hgb_q(q, it=300):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=it,
                                         learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=SEED)


def hgb_point(it=300, seed=SEED):
    return HistGradientBoostingRegressor(max_iter=it, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=seed)


def peak_features(vals, dates, dp, dt, day):
    def vf(d):
        row = vals[d]
        return row[list(VALLEY)].sum() / max(row.sum(), 1.0)
    pp = np.pad(dp[max(0, day - 7):day], (7 - len(dp[max(0, day - 7):day]), 0))
    pt = np.pad(dt[max(0, day - 7):day], (7 - len(dt[max(0, day - 7):day]), 0))
    v = [vf(max(0, day - k)) for k in range(7, 0, -1)]
    dow = D.calendar_weekday(dates[day])
    mo = dates[day].month
    return np.r_[pp, pt, v, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                 np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)]


def rank_q(x, alpha):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    k = max(1, min(k, n))
    return float(x[k - 1])


def lin_q(x, alpha):
    x = np.asarray(x, dtype=float)
    n = len(x)
    return float(np.quantile(x, (1 - alpha) * (1 + 1 / n)))


rows = []
for c in clusters:
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    vals = piv.to_numpy(float)
    dp = vals.max(axis=1)
    dt = vals.sum(axis=1)
    mu, sd = dp[FIT_DAYS].mean(), dp[FIT_DAYS].std() or 1.0
    y = (dp - mu) / sd
    X = np.array([peak_features(vals, piv.index, dp, dt, d) for d in range(7, 365)])
    xf, yf = X[FIT_DAYS - 7], y[FIT_DAYS]
    xc, yc = X[CAL_DAYS - 7], y[CAL_DAYS]
    xt, yt = X[TEST_DAYS - 7], y[TEST_DAYS]

    m10, m90 = hgb_q(0.1).fit(xf, yf), hgb_q(0.9).fit(xf, yf)
    u = {}
    E = np.maximum(m10.predict(xc) - yc, yc - m90.predict(xc))
    u["Peak-targeted CQR"] = (m90.predict(xt), E)
    Eos = yc - m90.predict(xc)
    u["OS-CQR"] = (m90.predict(xt), Eos)

    # EnbPI point ensemble
    rng = np.random.default_rng(SEED)
    pt_t, pt_c = [], []
    for b in range(30):
        idx = rng.choice(len(xf), len(xf), replace=True)
        mb = hgb_point(200, b).fit(xf[idx], yf[idx])
        pt_t.append(mb.predict(xt))
        pt_c.append(mb.predict(xc))
    pt_t, pt_c = np.mean(pt_t, axis=0), np.mean(pt_c, axis=0)
    u["Bootstrap ensemble + residual calibration"] = (pt_t, yc - pt_c)

    # local split conformal HGB
    mp = hgb_point(300).fit(xf, yf)
    u["Split conformal (HGB)"] = (mp.predict(xt), yc - mp.predict(xc))

    for method, (base, score) in u.items():
        a, b = lin_q(score, ALPHA), rank_q(score, ALPHA)
        rows.append({
            "cluster": c, "method": method,
            "under_quantile_pct": 100 * np.mean(base + a < yt),
            "under_rank_pct": 100 * np.mean(base + b < yt),
            "q_quantile": a, "q_rank": b,
        })

out = pd.DataFrame(rows)
D.save_csv(out, "rank_rule_sensitivity_static.csv")
print(out.groupby("method")[["under_quantile_pct", "under_rank_pct"]]
      .mean().round(2).to_string())
print("23 rank-rule sensitivity OK")
