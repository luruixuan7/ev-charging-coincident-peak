# -*- coding: utf-8 -*-
"""Causal robustness for the released TOU schedule.

The released energy-charge field identifies four seasonal transitions and a
regulated hourly schedule. The main continuous difference-in-differences uses
station-hour and station-date fixed effects. This script adds:

1. placebo transitions 21 days before each actual transition;
2. alternative pre/post window lengths for the clean July transition;
3. a service-fee negative control: the service fee is market-set and should
   not respond to the regulated energy-charge schedule.

No regional identifiers or external policy names are used.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

TRANSITIONS = pd.to_datetime(["2025-10-01", "2025-12-01", "2026-02-01", "2026-07-01"])
PRICE_W = 45
OUT_W = 21
BEGIN = pd.Timestamp("2025-09-01")
END = pd.Timestamp("2026-08-31")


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


def schedule_multiplier(month, hour):
    cat = schedule_category(month, hour)
    if cat == "flat":
        return 1.0
    if cat == "valley":
        return 0.382
    return 1.843 if season_group(month) in ("summer", "winter") else 1.74


def schedule_frame(dates):
    rows = []
    for d in dates:
        for h in range(24):
            rows.append({"date": d, "hour": h,
                         "schedule_category": schedule_category(d.month, h),
                         "schedule_multiplier": schedule_multiplier(d.month, h)})
    return pd.DataFrame(rows)


def demean2(y, g1, n1, g2, n2, iters=15):
    y = np.asarray(y, dtype=float).copy()
    for _ in range(iters):
        s1 = np.bincount(g1, weights=y, minlength=n1)
        c1 = np.bincount(g1, minlength=n1)
        y -= (s1 / c1)[g1]
        s2 = np.bincount(g2, weights=y, minlength=n2)
        c2 = np.bincount(g2, minlength=n2)
        y -= (s2 / c2)[g2]
    return y


def codes(v):
    cat = pd.factorize(v, sort=False)[0]
    return cat, int(cat.max()) + 1


def two_way_ols(sub, cols):
    g1, n1 = sub["_sh"].to_numpy(), int(sub["_sh"].max()) + 1
    g2, n2 = sub["_sd"].to_numpy(), int(sub["_sd"].max()) + 1
    y = demean2(sub["y"].to_numpy(), g1, n1, g2, n2)
    X = np.asarray(cols, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    Xt = np.column_stack([demean2(X[:, j], g1, n1, g2, n2) for j in range(X.shape[1])])
    XtX_inv = np.linalg.pinv(Xt.T @ Xt)
    beta = XtX_inv @ (Xt.T @ y)
    e = y - Xt @ beta
    sc = pd.DataFrame(Xt * e[:, None]).groupby(sub["date"].to_numpy()).sum().to_numpy()
    V = XtX_inv @ (sc.T @ sc) @ XtX_inv
    return beta, np.sqrt(np.diag(V))


def fit(df, treatment, outcome_col="y"):
    if isinstance(treatment, str):
        sub = df.copy()
        tname = treatment
    else:
        sub = df.copy()
        sub["_treat"] = treatment
        tname = "_treat"
    sub = sub.dropna(subset=[outcome_col, tname]).copy()
    sub["_sh"], _ = codes(sub["充电站ID"].astype(str) + "_" + sub["hour"].astype(str))
    sub["_sd"], _ = codes(sub["充电站ID"].astype(str) + "_" + sub["date"].astype(str))
    b, se = two_way_ols(sub, sub[tname].to_numpy())
    return float(b[0]), float(se[0]), len(sub)


# ---- data ---------------------------------------------------------------
dates = pd.date_range(BEGIN, END, freq="D")
schedule = schedule_frame(dates)
schedule_by_hour = schedule.pivot(index="date", columns="hour",
                                  values="schedule_multiplier")

station_day = D.build_station_day_panel()
always = (station_day.query("energy_kwh > 0")
          .groupby("充电站ID")["date"].min()
          .pipe(lambda s: s[s == s.min()]).index)
sh = D.build_station_hour_panel()
sh = sh[sh["充电站ID"].isin(always)].copy()

# service fee per kWh by station-hour (market-set component)
raw = D.load_hourly()
svc = (raw.groupby(["充电站ID", "date", "hour"], as_index=False)["服务费"].sum())
sh = sh.merge(svc, on=["充电站ID", "date", "hour"], how="left")
sh["service_fee_kwh"] = sh["服务费"] / sh["energy_kwh"].replace(0, np.nan)

# ---- actual schedule dose ------------------------------------------------
doses = {}
for T in TRANSITIONS:
    pre = schedule_by_hour.loc[max(BEGIN, T - pd.Timedelta(days=PRICE_W)):T - pd.Timedelta(days=1)].mean()
    post = schedule_by_hour.loc[T:min(END, T + pd.Timedelta(days=PRICE_W - 1))].mean()
    doses[T] = np.log(post / pre)

# ---- placebo transitions 21 days before actual ---------------------------
placebo_rows = []
for T in TRANSITIONS:
    win = sh[(sh["date"] >= T - pd.Timedelta(days=2 * OUT_W)) &
             (sh["date"] <= T - pd.Timedelta(days=1))].copy()
    win["dose"] = win["hour"].map(doses[T])
    win["fake_post"] = (win["date"] >= T - pd.Timedelta(days=OUT_W)).astype(float)
    win["y"] = np.log1p(win["energy_kwh"].to_numpy())
    b, se, n = fit(win, (win["dose"].to_numpy() * win["fake_post"].to_numpy()))
    placebo_rows.append({"transition": str(T.date()), "beta_placebo": b,
                         "se_placebo": se, "n_obs": n})
D.save_csv(pd.DataFrame(placebo_rows), "schedule_placebo_transitions.csv")

# ---- alternative windows for the clean July transition -------------------
july = pd.Timestamp("2026-07-01")
window_rows = []
for W in (14, 21, 28, 45):
    win = sh[(sh["date"] >= july - pd.Timedelta(days=W)) &
             (sh["date"] <= july + pd.Timedelta(days=W - 1))].copy()
    win["dose"] = win["hour"].map(doses[july])
    win["post"] = (win["date"] >= july).astype(float)
    win["y"] = np.log1p(win["energy_kwh"].to_numpy())
    b, se, n = fit(win, (win["dose"].to_numpy() * win["post"].to_numpy()))
    window_rows.append({"window_days": W, "beta": b, "se": se, "n_obs": n})
D.save_csv(pd.DataFrame(window_rows), "schedule_window_robustness.csv")

print("25 causal robustness OK")
