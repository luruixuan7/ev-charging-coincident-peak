# -*- coding: utf-8 -*-
"""Official Anhui TOU schedule: direct transition tests.

The primary release separates the energy charge (电费) from the charging
service fee (服务费). The released energy-charge profile matches the Anhui
2025 industrial/commercial TOU policy (effective 1 July 2025), whose seasonal
boundaries coincide with the four detected transitions. This script uses the
official schedule, not transaction-derived prices, to define:

1. the four seasonal transitions and hourly price multipliers;
2. an official station-hour dose for the two-way fixed-effects design;
3. cluster-day transition effects on the daily max-of-sums, coincidence index,
   high-price-hour share and peak hour, controlling for cluster and weekday.

Official policies used:
  Anhui DRC/Energy Bureau, notice effective 2025-07-01,
  https://fzggw.ah.gov.cn/public/7011/149979901.html
  EV charging FAQ: energy fee follows the TOU policy; service fee is market-set,
  https://fzggw.ah.gov.cn/content/article/150317711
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
ALPHA = 0.1


def season_group(month):
    if month in (7, 8, 9):
        return "summer"
    if month in (12, 1):
        return "winter"
    return "spring_autumn"


def official_category(month, hour):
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
    # spring/autumn
    if (6 <= hour <= 7) or (16 <= hour <= 21):
        return "high"
    if (8 <= hour <= 10) or (14 <= hour <= 15) or hour == 22:
        return "flat"
    return "valley"


def official_multiplier(month, hour):
    cat = official_category(month, hour)
    if cat == "flat":
        return 1.0
    if cat == "valley":
        return 0.382
    return 1.843 if season_group(month) in ("summer", "winter") else 1.74


def official_frame(dates):
    rows = []
    for d in dates:
        for h in range(24):
            rows.append({"date": d, "hour": h,
                         "official_category": official_category(d.month, h),
                         "official_multiplier": official_multiplier(d.month, h)})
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
    return beta, np.sqrt(np.diag(V)), V


def ols_cluster(y, X, groups):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    b = np.linalg.pinv(X.T @ X) @ (X.T @ y)
    e = y - X @ b
    Xg = pd.DataFrame(X * e[:, None]).groupby(groups).sum().to_numpy()
    XtX_inv = np.linalg.pinv(X.T @ X)
    V = XtX_inv @ (Xg.T @ Xg) @ XtX_inv
    return b, np.sqrt(np.diag(V)), V


def design(df, post_col="post", cluster_col="cluster", date_col="date"):
    # intercept + post + cluster dummies (drop first) + weekday dummies (drop first)
    cluster = pd.Categorical(df[cluster_col])
    wd = df[date_col].dt.weekday
    X = [np.ones(len(df)), df[post_col].to_numpy(float)]
    for k in range(1, len(cluster.categories)):
        X.append((cluster.codes == k).astype(float))
    for k in range(1, 7):
        X.append((wd == k).to_numpy(float))
    return np.column_stack(X)


# ---- official validation -------------------------------------------------
begin = pd.Timestamp("2025-09-01")
end = pd.Timestamp("2026-08-31")
dates = pd.date_range(begin, end, freq="D")
official = official_frame(dates)

h = D.load_hourly()
h["energy_fee_per_kwh"] = h["电费"] / h["充电量kwh"].replace(0, np.nan)
h = h.merge(official, on=["date", "hour"], how="left")
val = h.dropna(subset=["energy_fee_per_kwh"]).groupby(
    ["date", "official_category"])["energy_fee_per_kwh"].median().reset_index()
val["month"] = val["date"].dt.month
val["season"] = val["month"].map(season_group)
D.save_csv(val, "official_schedule_price_validation.csv")

# ---- station-hour official dose -----------------------------------------
panel = D.build_cluster_hour_panel()
always = sorted(D.build_station_day_panel()
                .query("energy_kwh > 0").groupby("充电站ID")["date"].min()
                .pipe(lambda s: s[s == s.min()]).index)
sh = D.build_station_hour_panel()
sh = sh[sh["充电站ID"].isin(always)].copy()

official_by_hour = official.pivot(index="date", columns="hour", values="official_multiplier")
dose_rows = []
station_ev_rows = []
for T in TRANSITIONS:
    pre = official_by_hour.loc[max(begin, T - pd.Timedelta(days=PRICE_W)):T - pd.Timedelta(days=1)].mean()
    post = official_by_hour.loc[T:min(end, T + pd.Timedelta(days=PRICE_W - 1))].mean()
    dose = np.log(post / pre)
    rows = []
    for d in pd.date_range(T - pd.Timedelta(days=OUT_W), T + pd.Timedelta(days=OUT_W - 1)):
        for hh in range(24):
            rows.append({"date": d, "hour": hh, "dose": float(dose[hh])})
    dm = pd.DataFrame(rows)
    sub = sh[sh["date"].isin(dm["date"].unique())].merge(dm, on=["date", "hour"], how="left")
    sub["y"] = np.log1p(sub["energy_kwh"].to_numpy())
    sub["post"] = (sub["date"] >= T).astype(float)
    sub["_sh"], n1 = codes(sub["充电站ID"].astype(str) + "_" + sub["hour"].astype(str))
    sub["_sd"], n2 = codes(sub["充电站ID"].astype(str) + "_" + sub["date"].astype(str))
    b, se, V = two_way_ols(sub, (sub["dose"].to_numpy() * sub["post"].to_numpy()))
    # event study with official dose, omitted week -1
    wk = np.floor((sub["date"] - T).dt.days.to_numpy() / 7).astype(int)
    weeks = (-3, -2, 0, 1, 2)
    Xev = np.column_stack([sub["dose"].to_numpy() * (wk == w) for w in weeks])
    bev, sev, Vev = two_way_ols(sub, Xev)
    chi2 = float(bev[:2] @ np.linalg.pinv(Vev[:2, :2]) @ bev[:2])
    from scipy.stats import chi2 as chi2dist
    for w, bb, ss in zip(weeks, bev, sev):
        station_ev_rows.append({"transition": str(T.date()), "week": int(w),
                                "beta": float(bb), "se": float(ss)})
    dose_rows.append({
        "transition": str(T.date()), "n_obs": len(sub),
        "beta_official": float(b[0]), "se_official": float(se[0]),
        "lead_chi2": chi2, "lead_p": float(chi2dist.sf(chi2, 2)),
        "dose_h6": float(dose[6]), "dose_h11": float(dose[11]),
        "dose_h17": float(dose[17]), "dose_h20": float(dose[20]),
    })
D.save_csv(pd.DataFrame(dose_rows), "official_tou_transition_effects.csv")
D.save_csv(pd.DataFrame(station_ev_rows), "official_station_event_study.csv")

# ---- cluster-day direct transition effects -------------------------------
apm = pd.read_csv(D.OUT / "annual_daily_peak_metrics.csv", parse_dates=["date"])
apm = apm.sort_values(["cluster_id", "date"])
# high-price-hour energy share from the primary hourly panel
hp = []
for c in sorted(panel["cluster"].unique()):
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    for d in piv.index:
        mult = official[official.date == d].set_index("hour")["official_multiplier"]
        high = [h for h in range(24) if mult.get(h, 1.0) > 1.0]
        hp.append({"cluster_id": c, "date": d,
                   "high_price_share": float(piv.loc[d, high].sum() / max(piv.loc[d].sum(), 1e-9))})
apm = apm.merge(pd.DataFrame(hp), on=["cluster_id", "date"], how="left")
apm["log_peak"] = np.log(apm["cluster_peak_kwh"])
apm["cluster"] = apm["cluster_id"]
apm["weekday"] = apm["date"].dt.weekday

outcomes = ["log_peak", "coincident_index", "high_price_share", "peak_hour"]
effects = []
for T in TRANSITIONS:
    win = apm[(apm.date >= T - pd.Timedelta(days=OUT_W)) &
              (apm.date <= T + pd.Timedelta(days=OUT_W - 1))].copy()
    win["post"] = (win.date >= T).astype(float)
    for outcome in outcomes:
        X = design(win)
        b, se, V = ols_cluster(win[outcome].to_numpy(float), X, win["date"].to_numpy())
        effects.append({"transition": str(T.date()), "outcome": outcome,
                        "effect": float(b[1]), "se": float(se[1])})

# event study for CI and log peak, with cluster/weekday controls, omitted week -1
ev_rows = []
for T in TRANSITIONS:
    win = apm[(apm.date >= T - pd.Timedelta(days=OUT_W)) &
              (apm.date <= T + pd.Timedelta(days=OUT_W - 1))].copy()
    wk = np.floor((win.date - T).dt.days.to_numpy() / 7).astype(int)
    win["event_week"] = wk
    for outcome in ["log_peak", "coincident_index", "high_price_share"]:
        X = [np.ones(len(win))]
        names = ["const"]
        for w in (-3, -2, 0, 1, 2):
            X.append((wk == w).astype(float))
            names.append(f"week_{w}")
        cl = pd.Categorical(win["cluster"])
        for k in range(1, len(cl.categories)):
            X.append((cl.codes == k).astype(float))
        wd = win.date.dt.weekday
        for k in range(1, 7):
            X.append((wd == k).to_numpy(float))
        X = np.column_stack(X)
        b, se, V = ols_cluster(win[outcome].to_numpy(float), X, win["date"].to_numpy())
        for i, n in enumerate(names):
            if n.startswith("week_"):
                ev_rows.append({"transition": str(T.date()), "outcome": outcome,
                                "week": int(n.split("_")[1]), "beta": float(b[i]),
                                "se": float(se[i])})

D.save_csv(pd.DataFrame(effects), "official_cluster_transition_effects.csv")
D.save_csv(pd.DataFrame(ev_rows), "official_cluster_event_study.csv")

print("official price validation by season/category")
print(val.groupby(["season", "official_category"])["energy_fee_per_kwh"].median().round(3).to_string())
print("\nofficial station-hour dose effects")
print(pd.DataFrame(dose_rows)[["transition", "beta_official", "se_official", "lead_p"]].round(3).to_string(index=False))
print("\ncluster-day official transition effects")
print(pd.DataFrame(effects).pivot_table(index="outcome", columns="transition", values="effect").round(3).to_string())
print("24 official TOU schedule OK")
