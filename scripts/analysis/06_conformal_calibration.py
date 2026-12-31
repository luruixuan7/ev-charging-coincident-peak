# -*- coding: utf-8 -*-
"""06 Conformal calibration comparisons (sklearn-based, local CPU).

Unified calendar split shared with the remote forecast comparison:
    fit   days   7..229   (223 days)
    val   days 230..255   (26 days, torch early stopping only)
    cal   days 256..291   (36 days, conformal calibration)
    test  days 292..364   (73 days)
Target: cluster daily peak.  Methods:
  * Direct Q90 (HistGBDT quantile 0.9)
  * Peak-targeted CQR (quantile 0.1/0.9 + conformity correction)
  * Vanilla hourly CQR -> daily peak (CQR on the 24-hour series)
  * EnbPI (30 bootstrap HistGBDT point models + residual quantile)
  * ACI (median HistGBDT + adaptive conformal alpha)
  * Split conformal on point-model hourly forecasts (HGB / DLinear / PatchTST
    forecasts come from the frozen GPU artifact forecasts_trained.npz)
  * Rolling-origin check: 140-day train + 20-day calibration, re-estimated
    every 7th day from day 256 (112 cases; Direct Q90 vs Peak-targeted CQR)
    with the same HistGBDT iteration count (300) as the static split.
  * Leave-one-cluster: Direct Q90 vs Peak-targeted CQR per held-out cluster
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import data as D  # noqa: E402

ALPHA = 0.1
FIT_DAYS = np.arange(7, 230)
CAL_DAYS = np.arange(256, 292)
TEST_DAYS = np.arange(292, 365)
SEED = 0
VALLEY = set(D.TOU_VALLEY_HOURS)

panel = D.build_cluster_hour_panel()
clusters = sorted(panel["cluster"].unique())


def hgb_quantile(q, max_iter=300, seed=SEED):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=max_iter,
                                         learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=seed)


def hgb_point(max_iter=300, seed=SEED):
    return HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.05,
                                         max_leaf_nodes=31, random_state=seed)


def peak_features(vals, dates, dp, dt, day):
    def vf(d):
        row = vals[d]
        return row[list(VALLEY)].sum() / max(row.sum(), 1.0)
    pp = dp[max(0, day - 7):day]
    pp = np.pad(pp, (7 - len(pp), 0))
    pt = dt[max(0, day - 7):day]
    pt = np.pad(pt, (7 - len(pt), 0))
    v = [vf(max(0, day - k)) for k in range(7, 0, -1)]
    dow = D.calendar_weekday(dates[day])
    mo = dates[day].month
    return np.r_[pp, pt, v, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                 np.sin(2 * np.pi * mo / 12), np.cos(2 * np.pi * mo / 12)]


def hourly_features(vn, day):
    i = day * 24
    x = vn[i - 168:i]
    F = []
    for h in range(24):
        F.append(np.r_[x[h], x[h + 24], x[h + 48], x[h + 72], x[h + 96],
                       x[h + 120], x[h + 144], x[-1], x[-2], x[-3], x[-6],
                       x[-12], x[-24], x[-24:].mean(), x.mean(), x.std(),
                       np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)])
    return np.array(F)


# ---------------------------------------------------------------- per cluster --
data = {}
for c in clusters:
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    vals = piv.to_numpy(dtype=float)
    dp = vals.max(axis=1)
    dt = vals.sum(axis=1)
    mu, sd = dp[FIT_DAYS].mean(), dp[FIT_DAYS].std() or 1.0
    dpn = (dp - mu) / sd
    X = np.array([peak_features(vals, piv.index, dp, dt, d) for d in range(7, 365)])
    data[c] = {"piv": piv, "vals": vals, "dp": dp, "dt": dt, "mu": mu, "sd": sd,
               "dpn": dpn, "X": X}

annual_rows = []   # method, cluster, under, margin


def eval_upper(upper, y):
    return float((upper < y).mean())


# ---- 1) Direct Q90 + 2) Peak-targeted CQR + 3) EnbPI + 4) ACI (per cluster) ----
for c in clusters:
    d = data[c]
    X = d["X"]
    y = d["dpn"]
    xf, yf = X[FIT_DAYS - 7], y[FIT_DAYS]
    xc, yc = X[CAL_DAYS - 7], y[CAL_DAYS]
    xt, yt = X[TEST_DAYS - 7], y[TEST_DAYS]

    m90 = hgb_quantile(0.9).fit(xf, yf)
    up = m90.predict(xt)
    annual_rows.append({"method": "Direct Q90", "cluster": c,
                        "under_pct": eval_upper(up, yt) * 100,
                        "margin_kwh": float((up - yt).mean() * d["sd"])})

    m10 = hgb_quantile(0.1).fit(xf, yf)
    q10c, q90c = m10.predict(xc), m90.predict(xc)
    E = np.maximum(q10c - yc, yc - q90c)
    n = len(E)
    q = np.quantile(E, (1 - ALPHA) * (1 + 1 / n))
    up = m90.predict(xt) + q
    annual_rows.append({"method": "Peak-targeted CQR", "cluster": c,
                        "under_pct": eval_upper(up, yt) * 100,
                        "margin_kwh": float((up - yt).mean() * d["sd"])})

    rng = np.random.default_rng(SEED)
    pts_t, pts_c = [], []
    for b in range(30):
        idx = rng.choice(len(xf), len(xf), replace=True)
        m = hgb_point(200, b).fit(xf[idx], yf[idx])
        pts_t.append(m.predict(xt))
        pts_c.append(m.predict(xc))
    pt_t, pt_c = np.mean(pts_t, axis=0), np.mean(pts_c, axis=0)
    q_en = np.quantile(yc - pt_c, 1 - ALPHA)
    up = pt_t + q_en
    annual_rows.append({"method": "EnbPI", "cluster": c,
                        "under_pct": eval_upper(up, yt) * 100,
                        "margin_kwh": float((up - yt).mean() * d["sd"])})

    m05 = hgb_quantile(0.5).fit(xf, yf)
    pt_all = m05.predict(np.vstack([xc, xt]))
    pt_c, pt_t = pt_all[:len(xc)], pt_all[len(xc):]
    res_sorted = np.sort(yc - pt_c)
    n_cal = len(yc)
    a_t = ALPHA
    gamma = 0.01
    ups = []
    for i in range(len(yt)):
        qi = int(np.ceil((1 - a_t) * (n_cal + 1))) - 1
        qi = max(0, min(qi, n_cal - 1))
        up = pt_t[i] + res_sorted[qi]
        ups.append(up)
        err = 0.0 if yt[i] <= up else 1.0
        a_t = max(0.01, a_t + gamma * (ALPHA - err))
    ups = np.array(ups)
    annual_rows.append({"method": "ACI", "cluster": c,
                        "under_pct": eval_upper(ups, yt) * 100,
                        "margin_kwh": float((ups - yt).mean() * d["sd"])})

# ---- 5) Vanilla hourly CQR -> daily peak ----
van_rows = []
for c in clusters:
    d = data[c]
    vals = d["vals"]
    vn_flat = vals.ravel()
    mu_h, sd_h = vn_flat[:256 * 24].mean(), vn_flat[:256 * 24].std() or 1.0
    z = (vn_flat - mu_h) / sd_h
    Xh = np.concatenate([hourly_features(z, dd) for dd in FIT_DAYS])
    Yh = np.concatenate([z[dd * 24:(dd + 1) * 24] for dd in FIT_DAYS])
    Xc = np.concatenate([hourly_features(z, dd) for dd in CAL_DAYS])
    Yc = np.concatenate([z[dd * 24:(dd + 1) * 24] for dd in CAL_DAYS])
    Xt = np.concatenate([hourly_features(z, dd) for dd in TEST_DAYS])
    m10 = hgb_quantile(0.1).fit(Xh, Yh)
    m90 = hgb_quantile(0.9).fit(Xh, Yh)
    E = np.maximum(m10.predict(Xc) - Yc, Yc - m90.predict(Xc))
    q = np.quantile(E, (1 - ALPHA) * (1 + 1 / len(E)))
    up_h = (m90.predict(Xt) + q).reshape(-1, 24) * sd_h + mu_h
    up_peak = up_h.max(axis=1)
    y_peak = d["dp"][TEST_DAYS]
    van_rows.append({"method": "Vanilla hourly CQR -> peak", "cluster": c,
                     "under_pct": float((up_peak < y_peak).mean() * 100),
                     "margin_kwh": float((up_peak - y_peak).mean())})
annual_rows += van_rows

# ---- 6) Split conformal on point-model forecasts (from remote r02) ----
split_rows = []
fc_path = D.OUT / "forecasts_trained.npz"
if fc_path.exists():
    zf = np.load(fc_path, allow_pickle=True)
    days = zf["days"]
    pos_cal = np.searchsorted(days, CAL_DAYS)
    pos_test = np.searchsorted(days, TEST_DAYS)
    for name, key in [("HistGradientBoosting", "HistGradientBoosting"),
                      ("DLinear", "DLinear"), ("PatchTST", "PatchTST")]:
        fc = zf[key]
        for ci, c in enumerate(clusters):
            act = data[c]["dp"]
            fp_c = fc[ci][pos_cal].max(axis=1)
            fp_t = fc[ci][pos_test].max(axis=1)
            res = act[CAL_DAYS] - fp_c
            q = np.quantile(res, (1 - ALPHA) * (1 + 1 / len(res)))
            up = fp_t + q
            split_rows.append({"base_model": name, "cluster": c,
                               "under_pct": float((up < act[TEST_DAYS]).mean() * 100),
                               "margin_kwh": float((up - act[TEST_DAYS]).mean())})
else:
    print("WARNING: forecasts_trained.npz not found - skipping split conformal")

# ---- 7) Rolling-origin check: 140-day train + 20-day calibration ----
# Evaluation days follow the manuscript protocol: every 7th day of the
# out-of-sample block starting at day 256 -> 16 days x 7 clusters = 112 cases.
ROLL_DAYS = np.arange(256, 365, 7)
roll_rows = []
for c in clusters:
    d = data[c]
    X, y = d["X"], d["dpn"]
    for t in ROLL_DAYS:
        # X is indexed by day-7, y by day: keep the two index bases explicit
        xf, yf = X[t - 140 - 7:t - 20 - 7], y[t - 140:t - 20]
        xc, yc = X[t - 20 - 7:t - 7], y[t - 20:t]
        m10 = hgb_quantile(0.1, 300).fit(xf, yf)
        m90 = hgb_quantile(0.9, 300).fit(xf, yf)
        q10c, q90c = m10.predict(xc), m90.predict(xc)
        E = np.maximum(q10c - yc, yc - q90c)
        q = np.quantile(E, (1 - ALPHA) * (1 + 1 / len(E)))
        xte = X[t - 7:t - 6]
        u_d = m90.predict(xte)[0]
        u_c = u_d + q
        roll_rows.append({"cluster": c, "test_day": int(t),
                          "direct_q90_under": int(u_d < y[t]),
                          "pt_cqr_under": int(u_c < y[t])})
roll = pd.DataFrame(roll_rows)
D.save_csv(roll, "calibration_rolling_primary.csv")

# ---- 8) Leave-one-cluster ----
lo_rows = []
for held in clusters:
    others = [c for c in clusters if c != held]
    Xf = np.vstack([data[c]["X"][FIT_DAYS - 7] for c in others])
    Yf = np.concatenate([data[c]["dpn"][FIT_DAYS] for c in others])
    Xc = np.vstack([data[c]["X"][CAL_DAYS - 7] for c in others])
    Yc = np.concatenate([data[c]["dpn"][CAL_DAYS] for c in others])
    m10 = hgb_quantile(0.1).fit(Xf, Yf)
    m90 = hgb_quantile(0.9).fit(Xf, Yf)
    E = np.maximum(m10.predict(Xc) - Yc, Yc - m90.predict(Xc))
    q = np.quantile(E, (1 - ALPHA) * (1 + 1 / len(E)))
    d = data[held]
    xt, yt = d["X"][TEST_DAYS - 7], d["dpn"][TEST_DAYS]
    u_d = m90.predict(xt)
    u_c = u_d + q
    lo_rows.append({"held_out_cluster": held,
                    "direct_q90_under_pct": float((u_d < yt).mean() * 100),
                    "pt_cqr_under_pct": float((u_c < yt).mean() * 100),
                    "improvement_pp": float(((u_d < yt).mean() - (u_c < yt).mean()) * 100)})
lo = pd.DataFrame(lo_rows)
D.save_csv(lo, "calibration_leave_one_cluster.csv")

# ---- outputs ----
ann = pd.DataFrame(annual_rows)
ann.to_csv(D.OUT / "calibration_annual_by_cluster.csv", index=False)
D.assert_finite(ann[["under_pct"]], "calibration annual")
agg = (ann.groupby("method", as_index=False)["under_pct"].mean().round(2)
       .rename(columns={"under_pct": "under_pct_mean"}))
agg["n_clusters"] = len(clusters)
D.save_csv(agg, "calibration_annual_methods.csv")

if split_rows:
    sp = pd.DataFrame(split_rows)
    sp.to_csv(D.OUT / "calibration_split_conformal_by_cluster.csv", index=False)
    sp_agg = (sp.groupby("base_model", as_index=False)["under_pct"].mean().round(2)
              .rename(columns={"under_pct": "under_pct_mean"}))
    D.save_csv(sp_agg, "calibration_split_conformal.csv")

roll_agg = pd.DataFrame([{
    "method": "Rolling Direct Q90", "n_cases": len(roll),
    "under_pct": round(roll["direct_q90_under"].mean() * 100, 2)},
    {"method": "Rolling Peak-targeted CQR", "n_cases": len(roll),
     "under_pct": round(roll["pt_cqr_under"].mean() * 100, 2)}])
D.save_csv(roll_agg, "calibration_rolling_primary_summary.csv")

print("06 conformal calibration OK")
print(agg.to_string(index=False))
print(roll_agg.to_string(index=False))
if split_rows:
    print(sp_agg.to_string(index=False))
print(lo.round(2).to_string(index=False))
