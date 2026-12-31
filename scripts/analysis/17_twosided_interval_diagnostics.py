# -*- coding: utf-8 -*-
"""Two-sided interval diagnostics for the conformal calibration comparison.

The main calibration task is one-sided upper-tail protection and is scored
with undercoverage, mean upper margin and 0.9-pinball loss. WIS and CRPS are
defined for two-sided probabilistic forecasts. This script therefore builds
two-sided diagnostics for the two procedures that naturally provide lower and
upper bounds: split conformal on the trained point models and a central
two-sided version of peak-targeted CQR. The one-sided main rankings are not
replaced by these diagnostics.

Outputs: results/reproduced/twosided_interval_diagnostics.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import data as D

ALPHA = 0.1
FIT_DAYS = np.arange(7, 230)
CAL_DAYS = np.arange(256, 292)
TEST_DAYS = np.arange(292, 365)
SEED = 0
VALLEY = set(D.TOU_VALLEY_HOURS)


def hgb_quantile(q):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_iter=300, learning_rate=0.05,
        max_leaf_nodes=31, random_state=SEED,
    )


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


panel = D.build_cluster_hour_panel()
clusters = sorted(panel["cluster"].unique())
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
    data[c] = {"dp": dp, "dpn": dpn, "X": X, "sd": sd, "mu": mu}


def interval_score(lo, up, y, alpha=ALPHA):
    return (up - lo) + (2.0 / alpha) * np.maximum(lo - y, 0.0) \
        + (2.0 / alpha) * np.maximum(y - up, 0.0)


def wis(lo, up, median, y, alpha=ALPHA):
    # WIS for one central interval (K=1) and a median forecast.
    return (0.5 * np.abs(y - median) + 0.5 * alpha * interval_score(lo, up, y, alpha)) / 1.5


def crps_empirical(center, residuals, y):
    """Mean CRPS for an empirical predictive distribution centre + residuals."""
    resid = np.asarray(residuals, dtype=float)
    n = len(resid)
    mean_abs = np.mean(np.abs(center + resid - y))
    # 0.5 * E|R - R'| for the empirical distribution, via sorted residuals.
    s = np.sort(resid)
    pairwise_half = np.sum((2.0 * np.arange(1, n + 1) - n - 1) * s) / (n * n)
    return mean_abs - pairwise_half


rows = []

# ---- split conformal: two-sided central intervals from the point forecasts ----
zf = np.load(D.OUT / "forecasts_trained.npz", allow_pickle=True)
days = zf["days"]
pos_cal = np.searchsorted(days, CAL_DAYS)
pos_test = np.searchsorted(days, TEST_DAYS)
for model_name in ["HistGradientBoosting", "DLinear", "PatchTST"]:
    for ci, c in enumerate(clusters):
        d = data[c]
        fc = zf[model_name][ci]
        fp_cal = fc[pos_cal].max(axis=1)
        fp_test = fc[pos_test].max(axis=1)
        res = d["dp"][CAL_DAYS] - fp_cal
        q_abs = np.quantile(np.abs(res), (1.0 - ALPHA) * (1.0 + 1.0 / len(res)))
        lo = fp_test - q_abs
        up = fp_test + q_abs
        med = fp_test + np.median(res)
        y = d["dp"][TEST_DAYS]
        wis_val = wis(lo, up, med, y).mean()
        crps_val = np.mean([crps_empirical(fp_test[i], res, y[i])
                            for i in range(len(y))])
        rows.append({"method": f"Split conformal ({model_name})",
                     "coverage_pct": float(np.mean((y >= lo) & (y <= up)) * 100),
                     "mean_width_kwh": float(np.mean(up - lo)),
                     "interval_score_kwh": float(interval_score(lo, up, y).mean()),
                     "wis_kwh": float(wis_val), "crps_kwh": float(crps_val),
                     "n_cases": int(len(y))})

# ---- peak-targeted CQR: central two-sided variant ----
for ci, c in enumerate(clusters):
    d = data[c]
    X = d["X"]
    y = d["dpn"]
    xf, yf = X[FIT_DAYS - 7], y[FIT_DAYS]
    xc, yc = X[CAL_DAYS - 7], y[CAL_DAYS]
    xt, yt = X[TEST_DAYS - 7], y[TEST_DAYS]
    m10 = hgb_quantile(0.1).fit(xf, yf)
    m90 = hgb_quantile(0.9).fit(xf, yf)
    m50 = hgb_quantile(0.5).fit(xf, yf)
    q10c, q90c = m10.predict(xc), m90.predict(xc)
    E = np.maximum(q10c - yc, yc - q90c)
    q = np.quantile(E, (1.0 - ALPHA) * (1.0 + 1.0 / len(E)))
    lo = (m10.predict(xt) - q) * d["sd"] + d["mu"]
    up = (m90.predict(xt) + q) * d["sd"] + d["mu"]
    med = m50.predict(xt) * d["sd"] + d["mu"]
    yt_kwh = d["dp"][TEST_DAYS]
    rows.append({"method": "Peak-targeted CQR (two-sided)",
                 "coverage_pct": float(np.mean((yt_kwh >= lo) & (yt_kwh <= up)) * 100),
                 "mean_width_kwh": float(np.mean(up - lo)),
                 "interval_score_kwh": float(interval_score(lo, up, yt_kwh).mean()),
                 "wis_kwh": float(wis(lo, up, med, yt_kwh).mean()),
                 "crps_kwh": np.nan,
                 "n_cases": int(len(yt_kwh))})

out = pd.DataFrame(rows)
out.to_csv(D.OUT / "twosided_interval_diagnostics.csv", index=False)
summary = (out.groupby("method", as_index=False)
           .agg(coverage_pct=("coverage_pct", "mean"),
                mean_width_kwh=("mean_width_kwh", "mean"),
                interval_score_kwh=("interval_score_kwh", "mean"),
                wis_kwh=("wis_kwh", "mean"),
                crps_kwh=("crps_kwh", "mean"),
                n_cases=("n_cases", "sum")))
summary.to_csv(D.OUT / "twosided_interval_diagnostics_summary.csv", index=False)
print(summary.to_string(index=False))
