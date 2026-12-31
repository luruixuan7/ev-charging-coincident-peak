# -*- coding: utf-8 -*-
"""Ancillary cluster-day price-window and peak-timing diagnostics.

The main cluster-day table reports only log peak and coincidence-index changes.
This script re-computes the two ancillary descriptions with fixed price windows:

* high-price energy share using the pre-transition high-price hours, the
  post-transition high-price hours, and the date-specific current window;
* circular mean peak hour, which avoids the linear-mean problem when peaks
  straddle midnight.

High-price shares are shares of the same daily cluster energy; thus the three
columns differ only in which hours are labelled high-price. They are not a
measure of migration into a changing price window.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

TRANSITIONS = pd.to_datetime(["2024-10-01", "2024-12-01", "2025-02-01", "2025-07-01"])
OUT_W = 21
ALPHA = 0.1


def season_group(month):
    if month in (7, 8, 9):
        return "summer"
    if month in (12, 1):
        return "winter"
    return "spring_autumn"


def schedule_category(month, hour):
    s = season_group(month)
    if s == "summer":
        if 16 <= hour <= 23:
            return "high"
        if (0 <= hour <= 1) or (9 <= hour <= 10) or (13 <= hour <= 15):
            return "flat"
        return "valley"
    if s == "winter":
        if 15 <= hour <= 22:
            return "high"
        if (6 <= hour <= 11) or hour == 14:
            return "flat"
        return "valley"
    if (6 <= hour <= 7) or (16 <= hour <= 21):
        return "high"
    if (8 <= hour <= 10) or (14 <= hour <= 15) or hour == 22:
        return "flat"
    return "valley"


def ols_cluster(y, X, groups):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    b = np.linalg.pinv(X.T @ X) @ (X.T @ y)
    e = y - X @ b
    Xg = pd.DataFrame(X * e[:, None]).groupby(groups).sum().to_numpy()
    XtX_inv = np.linalg.pinv(X.T @ X)
    V = XtX_inv @ (Xg.T @ Xg) @ XtX_inv
    return b, np.sqrt(np.diag(V))


def design(df):
    cluster = pd.Categorical(df["cluster"])
    wd = D.calendar_weekday(df["date"])
    X = [np.ones(len(df)), df["post"].to_numpy(float)]
    for k in range(1, len(cluster.categories)):
        X.append((cluster.codes == k).astype(float))
    for k in range(1, 7):
        X.append((wd == k).to_numpy(float))
    return np.column_stack(X)


def circular_mean_hour(hours):
    a = 2 * np.pi * np.asarray(hours, dtype=float) / 24.0
    z = np.mean(np.exp(1j * a))
    return (np.angle(z) / (2 * np.pi) * 24.0) % 24.0


def wrapped_diff(post, pre):
    return ((post - pre + 12.0) % 24.0) - 12.0


panel = D.build_cluster_hour_panel()
high_rows = []
circ_rows = []
for T in TRANSITIONS:
    win = panel[(panel["date"] >= T - pd.Timedelta(days=OUT_W)) &
                (panel["date"] <= T + pd.Timedelta(days=OUT_W - 1))].copy()
    # fixed pre/post high-hour sets from the transition-adjacent seasons
    pre_month = (T - pd.Timedelta(days=1)).month
    post_month = T.month
    high_pre = {h for h in range(24) if schedule_category(pre_month, h) == "high"}
    high_post = {h for h in range(24) if schedule_category(post_month, h) == "high"}
    daily = (win.groupby(["cluster", "date", "hour"])["energy_kwh"].sum()
             .reset_index())
    daily["total"] = daily.groupby(["cluster", "date"])["energy_kwh"].transform("sum")
    daily["high_pre"] = daily["hour"].isin(high_pre) * daily["energy_kwh"]
    daily["high_post"] = daily["hour"].isin(high_post) * daily["energy_kwh"]
    # current window, date-specific
    daily["high_current"] = [
        e if schedule_category(d.month, h) == "high" else 0.0
        for e, d, h in zip(daily["energy_kwh"], daily["date"], daily["hour"])
    ]
    agg = (daily.groupby(["cluster", "date"])
           .agg(energy=("total", "first"), high_pre=("high_pre", "sum"),
                high_post=("high_post", "sum"), high_current=("high_current", "sum"))
           .reset_index())
    for col in ["high_pre", "high_post", "high_current"]:
        agg[col] = agg[col] / agg["energy"].replace(0, np.nan)
    # cluster-day peak hour
    peaks = (win.loc[win.groupby(["cluster", "date"])["energy_kwh"].idxmax(),
                     ["cluster", "date", "hour"]]
             .rename(columns={"hour": "peak_hour"}))
    agg = agg.merge(peaks, on=["cluster", "date"], how="left")
    agg["post"] = (agg["date"] >= T).astype(float)
    for col in ["high_pre", "high_post", "high_current"]:
        sub = agg.dropna(subset=[col]).copy()
        b, se = ols_cluster(sub[col].to_numpy(float), design(sub), sub["date"].to_numpy())
        high_rows.append({"transition": str(T.date()), "outcome": col,
                          "effect": float(b[1]), "se": float(se[1])})
    pre_h = agg.loc[~agg["post"].astype(bool), "peak_hour"].dropna()
    post_h = agg.loc[agg["post"].astype(bool), "peak_hour"].dropna()
    cm_pre = circular_mean_hour(pre_h)
    cm_post = circular_mean_hour(post_h)
    circ_rows.append({"transition": str(T.date()),
                      "pre_mean_hour": float(cm_pre),
                      "post_mean_hour": float(cm_post),
                      "circular_difference_hour": float(wrapped_diff(cm_post, cm_pre))})

D.save_csv(pd.DataFrame(high_rows), "released_cluster_ancillary.csv")
D.save_csv(pd.DataFrame(circ_rows), "released_cluster_peak_circular.csv")
print(pd.DataFrame(high_rows).round(3).to_string(index=False))
print(pd.DataFrame(circ_rows).round(3).to_string(index=False))
print("26 cluster ancillary OK")
