# -*- coding: utf-8 -*-
"""TOU missing-dose and pooled-estimate sensitivities.

The transaction-derived effective price is observed only when a station-hour
has transactions. The original design fills missing station-hour doses with
zero. This is not the same as a zero price change: the station-hour may have
no observed transaction price on either side of the transition. We report:

* zero-fill (original);
* drop rows with an undefined dose;
* cluster-hour median-profile imputation (a proxy for a common schedule; it is
  not an independent tariff table).

We also report pooled IVW estimates excluding the December transition, an
equal-weight transition mean, leave-one-transition-out IVW estimates, and the
median-dose pooled estimate. The original event study and lead tests are in
10_tou_response.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

PRICE_W = 45
OUT_W = 21
CHANGE_THRESHOLD = 0.07
ALPHA = 0.15

h = D.load_hourly()
h["unit_price"] = h["电费"] / h["充电量kwh"]
sh = D.build_station_hour_panel()
entry = D.build_station_day_panel()
entry = entry[entry["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
always = sorted(entry[entry == entry.min()].index)
h = h[h["充电站ID"].isin(always)].copy()
sh = sh[sh["充电站ID"].isin(always)].copy()
meta = D.load_metadata().set_index("充电站ID")["cluster"]

daily_prof = h.groupby(["date", "hour"])["unit_price"].mean().unstack()
prof = daily_prof.to_numpy()
dL1 = np.r_[np.nan, np.abs(np.diff(prof, axis=0)).mean(axis=1)]
chg = pd.Series(dL1, index=daily_prof.index)
cand = chg[(chg > CHANGE_THRESHOLD) & (chg.index >= D.ANALYSIS_START + pd.Timedelta(days=7))]
transitions = list(cand.index)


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


def make_dose(T):
    pre_price = pd.date_range(max(D.ANALYSIS_START, T - pd.Timedelta(days=PRICE_W)),
                              T - pd.Timedelta(days=1))
    post_price = pd.date_range(T, min(D.ANALYSIS_END, T + pd.Timedelta(days=PRICE_W - 1)))
    pp = h[h.date.isin(pre_price)].groupby(["充电站ID", "hour"])["unit_price"].mean()
    po = h[h.date.isin(post_price)].groupby(["充电站ID", "hour"])["unit_price"].mean()
    dose = np.log(po / pp).replace([np.inf, -np.inf], np.nan)
    return dose, pp, po


rows, count_rows = [], []
for T in transitions:
    dose, pp, po = make_dose(T)
    win = pd.date_range(T - pd.Timedelta(days=OUT_W), T + pd.Timedelta(days=OUT_W - 1))
    sub = sh[sh.date.isin(win)].copy()
    sub["dose_orig"] = pd.MultiIndex.from_arrays(
        [sub["充电站ID"], sub["hour"]]).map(dose).to_numpy()
    sub["y"] = np.log1p(sub["energy_kwh"].to_numpy())
    sub["post"] = (sub["date"] >= T).astype(float)
    sub["_sh"], n_sh = codes(sub["充电站ID"].astype(str) + "_" + sub["hour"].astype(str))
    sub["_sd"], n_sd = codes(sub["充电站ID"].astype(str) + "_" + sub["date"].astype(str))

    # cluster-hour median of observed doses
    dm = dose.rename("dose").reset_index()
    dm["cluster"] = dm["充电站ID"].map(meta)
    ch_med = dm.groupby(["cluster", "hour"])["dose"].median().rename("dose_med")
    sub["cluster"] = sub["充电站ID"].map(meta)
    sub["dose_med"] = pd.MultiIndex.from_arrays(
        [sub["cluster"], sub["hour"]]).map(ch_med).to_numpy()

    idx = pd.MultiIndex.from_arrays([sub["充电站ID"], sub["hour"]])
    pre_missing = idx.map(pp.isna()).fillna(True).to_numpy()
    post_missing = idx.map(po.isna()).fillna(True).to_numpy()
    counts = {"transition": str(T.date()), "n_rows": int(len(sub)),
              "n_undefined": int(sub["dose_orig"].isna().sum()),
              "n_pre_missing": int(pre_missing.sum()),
              "n_post_missing": int(post_missing.sum()),
              "n_flat_observed": int((sub["dose_orig"].abs() < 0.05).sum())}
    count_rows.append(counts)

    for fill in ["zero", "drop", "cluster_median"]:
        s = sub.copy()
        if fill == "drop":
            s = s[s["dose_orig"].notna()].copy()
            s["dose"] = s["dose_orig"]
        elif fill == "zero":
            s["dose"] = s["dose_orig"].fillna(0.0)
        else:
            s["dose"] = s["dose_orig"].fillna(s["dose_med"]).fillna(0.0)
        # re-code fields after a possible drop
        s["_sh"], nn1 = codes(s["充电站ID"].astype(str) + "_" + s["hour"].astype(str))
        s["_sd"], nn2 = codes(s["充电站ID"].astype(str) + "_" + s["date"].astype(str))
        b, se = two_way_ols(s, s["dose"].to_numpy() * s["post"].to_numpy())
        rows.append({"transition": str(T.date()), "fill": fill,
                     "n_obs": int(len(s)), "n_undefined_filled": int(s["dose_orig"].isna().sum()),
                     "beta": float(b[0]), "se": float(se[0]),
                     "t": float(b[0] / se[0])})

sens = pd.DataFrame(rows)
D.save_csv(sens, "tou_missing_sensitivity.csv")
D.save_csv(pd.DataFrame(count_rows), "tou_missing_counts.csv")

tr = pd.read_csv(D.OUT / "tou_transitions.csv")
med = pd.read_csv(D.OUT / "tou_median_dose.csv")
out = []


def ivw(df, bcol, secol):
    w = 1.0 / df[secol].to_numpy() ** 2
    return float(np.sum(w * df[bcol].to_numpy()) / np.sum(w)), float(1.0 / np.sqrt(np.sum(w)))


b, se = ivw(tr, "beta", "se")
out.append({"estimate": "IVW all transitions", "beta": b, "se": se})
sub = tr[tr["transition"] != "2025-12-01"]
b, se = ivw(sub, "beta", "se")
out.append({"estimate": "IVW excluding December 2025", "beta": b, "se": se})
for _, r in tr.iterrows():
    s = tr[tr["transition"] != r["transition"]]
    b, se = ivw(s, "beta", "se")
    out.append({"estimate": f"IVW excluding {r['transition']}", "beta": b, "se": se})
b, se = ivw(med, "beta_median", "se_median")
out.append({"estimate": "IVW median-dose", "beta": b, "se": se})
D.save_csv(pd.DataFrame(out), "tou_pooled_sensitivity.csv")

print("missing-dose sensitivity")
print(sens.round(3).to_string(index=False))
print("\npooled sensitivity")
print(pd.DataFrame(out).round(3).to_string(index=False))
print("19 TOU missing sensitivity OK")
