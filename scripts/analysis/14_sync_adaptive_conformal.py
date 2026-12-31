# -*- coding: utf-8 -*-
"""14 Synchronisation-aware adaptive one-sided conformal quantile regression.

Proposed method
---------------
SA-ACQR = Synchronisation-Aware Adaptive one-sided Conformalised Quantile
Regression for the daily cluster max-of-sums peak.

  1. Base learner: HistGBDT quantile regression at tau=0.9 for the daily cluster
     peak, using the standard lag/calendar/valley-share features of the
     established comparison PLUS five trailing synchronisation (alignment)
     covariates computed from the station-level hourly panel (peak-hour
     agreement, peak-hour dispersion, cross-station peak CV, coincidence index,
     peak-hour energy share; strictly lagged by one day, 7-day trailing mean).
  2. One-sided conformity: only the upper-tail score e = y - q_hat_0.9(x) is
     used, because the capacity decision is one-sided (under-provisioning).
  3. Online adaptive level (ACI): alpha_t is updated from realised exceedances
     only (alpha_{t+1} = alpha_t + gamma (alpha - err_t), gamma=0.01), and the
     upper bound uses the exact order statistic ceil((1-alpha_t)(n+1)) of the
     calibration scores.  alpha starts at 0.1; alpha_t >= 0.01.

Protocols
---------
* static annual split: fit days 7-229, calibration 256-291, test 292-364
  (73 days x 7 clusters = 511 cases)
* rolling-origin: 140 training days + 20 calibration days, re-estimated on
  every 7th day from day 256 (16 days x 7 clusters = 112 cases)
* every method uses the same splits, alpha = 0.1 and identical HistGBDT
  hyper-parameters (300 iterations, lr 0.05, 31 leaves, seed 0; EnbPI uses its
  established 30 bootstraps x 200 iterations).  Adaptive methods (ACI,
  OS-ACI, SA-ACQR) use realised peaks of preceding test days only.
* model comparison metrics: upper-tail undercoverage, mean upper margin (kWh)
  and the 0.9-pinball loss (kWh), a proper score for the upper quantile.

Outputs: sync_acqr_static_summary.csv, sync_acqr_static_by_cluster.csv,
sync_acqr_rolling_summary.csv, sync_acqr_rolling_by_cluster.csv,
sync_acqr_static_cases.csv, sync_acqr_rolling_cases.csv,
sync_acqr_protocol.json
"""
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "lib"))
import json  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import data as D  # noqa: E402

ALPHA = 0.1
GAMMA = 0.01
SEED = 0
FIT_DAYS = np.arange(7, 230)
CAL_DAYS = np.arange(256, 292)
TEST_DAYS = np.arange(292, 365)
ROLL_DAYS = np.arange(256, 365, 7)
VALLEY = set(D.TOU_VALLEY_HOURS)

panel = D.build_cluster_hour_panel()
sh = D.build_station_hour_panel()
clusters = sorted(panel["cluster"].unique())
meta = D.load_metadata().set_index("充电站ID")["cluster"]


def hgb_q(q, it=300, seed=SEED):
    return HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=it,
                                         learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=seed)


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


def ord_idx(n, alpha):
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return max(0, min(k, n) - 1)


def build_sync_features():
    out = {}
    for c in clusters:
        ids = meta[meta == c].index
        s = sh[sh["充电站ID"].isin(ids)].copy()
        ch = s.groupby(["date", "hour"])["energy_kwh"].sum().unstack(fill_value=0.0)
        hstar = ch.idxmax(axis=1)
        P = ch.max(axis=1)
        act = s[s["energy_kwh"] > 0]
        idx = act.groupby(["date", "充电站ID"])["energy_kwh"].idxmax()
        pm = act.loc[idx, ["date", "充电站ID", "hour"]].rename(columns={"hour": "sp_hour"})
        pe = act.groupby(["date", "充电站ID"])["energy_kwh"].sum().rename("se").reset_index()
        sp = act.groupby(["date", "充电站ID"])["energy_kwh"].max().rename("sp").reset_index()
        pm = pm.merge(pe, on=["date", "充电站ID"]).merge(sp, on=["date", "充电站ID"])
        pm["h_star"] = pm["date"].map(hstar)
        agree = pm.groupby("date").apply(lambda g: (g["sp_hour"] == g["h_star"]).mean())
        hsd = pm.groupby("date")["sp_hour"].std()
        cv = pm.groupby("date")["sp"].apply(lambda x: x.std() / max(x.mean(), 1e-9))
        Ssum = sp.groupby("date")["sp"].sum()
        ci = P / Ssum.replace(0, np.nan)
        tot = ch.sum(axis=1)
        hshare = pd.Series([ch.loc[d, hstar[d]] for d in ch.index], index=ch.index) / tot
        df = pd.DataFrame({"agree": agree, "h_sd": hsd, "cv_peak": cv,
                           "ci": ci, "peakshare": hshare}).sort_index()
        out[c] = df.rolling(7, min_periods=1).mean().shift(1)
    return pd.concat(out, names=["cluster", "date"])


print("building synchronisation covariates ...", flush=True)
sync = build_sync_features()

data = {}
for c in clusters:
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    vals = piv.to_numpy(dtype=float)
    dp = vals.max(axis=1)
    dt = vals.sum(axis=1)
    mu, sd = dp[FIT_DAYS].mean(), dp[FIT_DAYS].std() or 1.0
    X0 = np.array([peak_features(vals, piv.index, dp, dt, d) for d in range(7, 365)])
    Sm = sync.loc[c].reindex(piv.index).to_numpy(dtype=float)[7:365]
    Sm = np.where(np.isfinite(Sm), Sm, np.nanmedian(Sm[FIT_DAYS - 7], axis=0))
    vn = vals.ravel()
    mu_h, sd_h = vn[:256 * 24].mean(), vn[:256 * 24].std() or 1.0
    data[c] = {"dp": dp, "dpn": (dp - mu) / sd, "mu": mu, "sd": sd,
               "X": X0, "XS": np.c_[X0, Sm],
               "vn": (vn - mu_h) / sd_h, "mu_h": mu_h, "sd_h": sd_h}


def fit_static_models(c):
    d = data[c]
    y = d["dpn"]
    xf, yf = d["X"][FIT_DAYS - 7], y[FIT_DAYS]
    xc, yc = d["X"][CAL_DAYS - 7], y[CAL_DAYS]
    xt = d["X"][TEST_DAYS - 7]
    m90 = hgb_q(0.9).fit(xf, yf)
    m10 = hgb_q(0.1).fit(xf, yf)
    m05 = hgb_q(0.5).fit(xf, yf)
    xfs, xcs, xts = (d["XS"][FIT_DAYS - 7], d["XS"][CAL_DAYS - 7],
                     d["XS"][TEST_DAYS - 7])
    ms90 = hgb_q(0.9).fit(xfs, yf)
    ms10 = hgb_q(0.1).fit(xfs, yf)
    mp = hgb_point(300).fit(xf, yf)
    # EnbPI
    rng = np.random.default_rng(SEED)
    pt_t, pt_c = [], []
    for b in range(30):
        idx = rng.choice(len(xf), len(xf), replace=True)
        mb = hgb_point(200, b).fit(xf[idx], yf[idx])
        pt_t.append(mb.predict(xt))
        pt_c.append(mb.predict(xc))
    pt_t, pt_c = np.mean(pt_t, axis=0), np.mean(pt_c, axis=0)
    # vanilla hourly CQR
    vn = d["vn"]
    Xh = np.concatenate([hourly_features(vn, dd) for dd in FIT_DAYS])
    Yh = np.concatenate([vn[dd * 24:(dd + 1) * 24] for dd in FIT_DAYS])
    Xc_h = np.concatenate([hourly_features(vn, dd) for dd in CAL_DAYS])
    Yc_h = np.concatenate([vn[dd * 24:(dd + 1) * 24] for dd in CAL_DAYS])
    Xt_h = np.concatenate([hourly_features(vn, dd) for dd in TEST_DAYS])
    mh10 = hgb_q(0.1).fit(Xh, Yh)
    mh90 = hgb_q(0.9).fit(Xh, Yh)
    Eh = np.maximum(mh10.predict(Xc_h) - Yc_h, Yc_h - mh90.predict(Xc_h))
    qh = np.quantile(Eh, (1 - ALPHA) * (1 + 1 / len(Eh)))
    up_h = (mh90.predict(Xt_h) + qh).reshape(-1, 24) * d["sd_h"] + d["mu_h"]
    vanilla = (up_h.max(axis=1) - d["mu"]) / d["sd"]
    return {"m90": m90, "m10": m10, "m05": m05, "ms90": ms90, "ms10": ms10,
            "mp": mp, "pt_t": pt_t, "pt_c": pt_c, "vanilla": vanilla,
            "xc": xc, "yc": yc, "xt": xt, "xts": xts, "xcs": xcs}


def static_rows(c):
    d = data[c]
    y = d["dpn"]
    mod = fit_static_models(c)
    xc, yc = mod["xc"], mod["yc"]
    xt, xts = mod["xt"], mod["xts"]
    yt = y[TEST_DAYS]
    u = {}
    u["Direct Q90"] = mod["m90"].predict(xt)
    E_cqr = np.maximum(mod["m10"].predict(xc) - yc, yc - mod["m90"].predict(xc))
    u["Peak-targeted CQR"] = mod["m90"].predict(xt) + np.quantile(
        E_cqr, (1 - ALPHA) * (1 + 1 / len(E_cqr)))
    E_os = yc - mod["m90"].predict(xc)
    u["OS-CQR"] = mod["m90"].predict(xt) + np.quantile(
        E_os, (1 - ALPHA) * (1 + 1 / len(E_os)))
    u["OS-CQR+sync"] = mod["ms90"].predict(xts) + np.quantile(
        yc - mod["ms90"].predict(mod["xcs"]),
        (1 - ALPHA) * (1 + 1 / len(yc)))
    u["Peak-targeted CQR+sync"] = mod["ms90"].predict(xts) + np.quantile(
        np.maximum(mod["ms10"].predict(mod["xcs"]) - yc,
                   yc - mod["ms90"].predict(mod["xcs"])),
        (1 - ALPHA) * (1 + 1 / len(yc)))
    res = yc - mod["mp"].predict(xc)
    u["Split conformal (HGB, local)"] = mod["mp"].predict(xt) + np.quantile(
        res, (1 - ALPHA) * (1 + 1 / len(res)))
    u["Bootstrap ensemble + residual calibration"] = mod["pt_t"] + np.quantile(yc - mod["pt_c"], (1 - ALPHA) * (1 + 1 / len(yc)))
    u["Vanilla hourly CQR -> peak"] = mod["vanilla"]
    out = []
    for m, arr in u.items():
        for i, yy in enumerate(yt):
            out.append({"protocol": "static", "method": m, "cluster": c,
                        "day": int(TEST_DAYS[i]), "under": int(arr[i] < yy),
                        "upper": arr[i], "y": yy})
    # adaptive methods: sequential over test days (state is per cluster)
    for name, score_sorted, base_pred in [
        ("ACI", np.sort(yc - mod["m05"].predict(xc)), mod["m05"].predict(xt)),
        ("OS-ACI", np.sort(E_os), mod["m90"].predict(xt)),
    ]:
        a = ALPHA
        for i in range(len(yt)):
            up = base_pred[i] + score_sorted[ord_idx(len(score_sorted), a)]
            out.append({"protocol": "static", "method": name, "cluster": c,
                        "day": int(TEST_DAYS[i]), "under": int(up < yt[i]),
                        "upper": up, "y": yt[i]})
            err = 0.0 if yt[i] <= up else 1.0
            a = max(0.01, a + GAMMA * (ALPHA - err))
    # SA-ACQR (synchronisation features, one-sided, adaptive)
    sc_s = np.sort(yc - mod["ms90"].predict(mod["xcs"]))
    base_s = mod["ms90"].predict(xts)
    a = ALPHA
    for i in range(len(yt)):
        up = base_s[i] + sc_s[ord_idx(len(sc_s), a)]
        out.append({"protocol": "static", "method": "SA-ACQR", "cluster": c,
                    "day": int(TEST_DAYS[i]), "under": int(up < yt[i]),
                    "upper": up, "y": yt[i]})
        err = 0.0 if yt[i] <= up else 1.0
        a = max(0.01, a + GAMMA * (ALPHA - err))
    return out


print("running static protocol ...", flush=True)
all_rows = []
for c in clusters:
    all_rows += static_rows(c)
    print("  static", c, flush=True)
st = pd.DataFrame(all_rows)


def rolling_rows_factory():
    # rolling: sequential adaptive states across ROLL_DAYS per cluster
    states = {c: {"ACI": ALPHA, "OS-ACI": ALPHA, "SA-ACQR": ALPHA} for c in clusters}
    out = []
    for t in ROLL_DAYS:
        for c in clusters:
            d = data[c]
            y = d["dpn"]
            F, FS = d["X"], d["XS"]
            xf, yf = F[t - 140 - 7:t - 20 - 7], y[t - 140:t - 20]
            xc, yc = F[t - 20 - 7:t - 7], y[t - 20:t]
            xt = F[t - 7:t - 6]
            m90 = hgb_q(0.9).fit(xf, yf)
            m10 = hgb_q(0.1).fit(xf, yf)
            m05 = hgb_q(0.5).fit(xf, yf)
            xfs, xcs, xts = (FS[t - 140 - 7:t - 20 - 7],
                             FS[t - 20 - 7:t - 7], FS[t - 7:t - 6])
            ms90 = hgb_q(0.9).fit(xfs, yf)
            ms10 = hgb_q(0.1).fit(xfs, yf)
            mp = hgb_point(300).fit(xf, yf)
            rng = np.random.default_rng(SEED)
            pt_t, pt_c = [], []
            for b in range(30):
                idx = rng.choice(len(xf), len(xf), replace=True)
                mb = hgb_point(200, b).fit(xf[idx], yf[idx])
                pt_t.append(mb.predict(xt))
                pt_c.append(mb.predict(xc))
            # vanilla hourly
            vn = d["vn"]
            Xh = np.concatenate([hourly_features(vn, dd) for dd in range(t - 140, t - 20)])
            Yh = np.concatenate([vn[dd * 24:(dd + 1) * 24] for dd in range(t - 140, t - 20)])
            Xc_h = np.concatenate([hourly_features(vn, dd) for dd in range(t - 20, t)])
            Yc_h = np.concatenate([vn[dd * 24:(dd + 1) * 24] for dd in range(t - 20, t)])
            Xt_h = hourly_features(vn, t)
            mh10 = hgb_q(0.1).fit(Xh, Yh)
            mh90 = hgb_q(0.9).fit(Xh, Yh)
            Eh = np.maximum(mh10.predict(Xc_h) - Yc_h, Yc_h - mh90.predict(Xc_h))
            qh = np.quantile(Eh, (1 - ALPHA) * (1 + 1 / len(Eh)))
            up_h = (mh90.predict(Xt_h) + qh).reshape(-1, 24) * d["sd_h"] + d["mu_h"]
            vanilla = (up_h.max(axis=1) - d["mu"]) / d["sd"]
            u = {}
            u["Direct Q90"] = m90.predict(xt)[0]
            u["Peak-targeted CQR"] = m90.predict(xt)[0] + np.quantile(
                np.maximum(m10.predict(xc) - yc, yc - m90.predict(xc)),
                (1 - ALPHA) * (1 + 1 / len(yc)))
            u["OS-CQR"] = m90.predict(xt)[0] + np.quantile(
                yc - m90.predict(xc), (1 - ALPHA) * (1 + 1 / len(yc)))
            u["OS-CQR+sync"] = ms90.predict(xts)[0] + np.quantile(
                yc - ms90.predict(xcs), (1 - ALPHA) * (1 + 1 / len(yc)))
            u["Peak-targeted CQR+sync"] = ms90.predict(xts)[0] + np.quantile(
                np.maximum(ms10.predict(xcs) - yc, yc - ms90.predict(xcs)),
                (1 - ALPHA) * (1 + 1 / len(yc)))
            res = yc - mp.predict(xc)
            u["Split conformal (HGB, local)"] = mp.predict(xt)[0] + np.quantile(
                res, (1 - ALPHA) * (1 + 1 / len(res)))
            u["Bootstrap ensemble + residual calibration"] = np.mean(pt_t) + np.quantile(
                yc - np.mean(pt_c, axis=0), (1 - ALPHA) * (1 + 1 / len(yc)))
            u["Vanilla hourly CQR -> peak"] = vanilla[0]
            for m, up in u.items():
                out.append({"protocol": "rolling", "method": m, "cluster": c,
                            "day": int(t), "under": int(up < y[t]),
                            "upper": up, "y": y[t]})
            # adaptive
            for name, scores, base_pred in [
                ("ACI", np.sort(yc - m05.predict(xc)), m05.predict(xt)[0]),
                ("OS-ACI", np.sort(yc - m90.predict(xc)), m90.predict(xt)[0]),
            ]:
                a = states[c][name]
                up = base_pred + scores[ord_idx(len(scores), a)]
                out.append({"protocol": "rolling", "method": name, "cluster": c,
                            "day": int(t), "under": int(up < y[t]),
                            "upper": up, "y": y[t]})
                err = 0.0 if y[t] <= up else 1.0
                states[c][name] = max(0.01, a + GAMMA * (ALPHA - err))
            scores = np.sort(yc - ms90.predict(xcs))
            a = states[c]["SA-ACQR"]
            up = ms90.predict(xts)[0] + scores[ord_idx(len(scores), a)]
            out.append({"protocol": "rolling", "method": "SA-ACQR", "cluster": c,
                        "day": int(t), "under": int(up < y[t]),
                        "upper": up, "y": y[t]})
            err = 0.0 if y[t] <= up else 1.0
            states[c]["SA-ACQR"] = max(0.01, a + GAMMA * (ALPHA - err))
        print("  rolling day", int(t), flush=True)
    return out


print("running rolling protocol ...", flush=True)
rl = pd.DataFrame(rolling_rows_factory())


def summarize(df, proto):
    df = df.copy()
    df["pinball"] = np.where(df["y"] > df["upper"],
                             0.9 * (df["y"] - df["upper"]),
                             0.1 * (df["upper"] - df["y"]))
    df["margin"] = df["upper"] - df["y"]
    # convert to kWh for reporting
    kwh = df["cluster"].map({c: data[c]["sd"] for c in clusters})
    mu = df["cluster"].map({c: data[c]["mu"] for c in clusters})
    df["pinball_kwh"] = df["pinball"] * kwh
    df["margin_kwh"] = df["margin"] * kwh
    g = (df.groupby(["method", "cluster"])["under"].mean().reset_index()
         .rename(columns={"under": "under_pct"}))
    g["under_pct"] *= 100
    g.to_csv(D.OUT / f"sync_acqr_{proto}_by_cluster.csv", index=False)
    s = (df.groupby("method").agg(under_pct_mean=("under", lambda x: 100 * x.mean()),
                                  pinball_kwh=("pinball_kwh", "mean"),
                                  margin_kwh=("margin_kwh", "mean"),
                                  n_cases=("under", "size")).reset_index())
    s.to_csv(D.OUT / f"sync_acqr_{proto}_summary.csv", index=False)
    return s


ss = summarize(st, "static")
rs = summarize(rl, "rolling")
D.save_csv(st, "sync_acqr_static_cases.csv")
D.save_csv(rl, "sync_acqr_rolling_cases.csv")
print("\n14 SA-ACQR static summary")
print(ss.round(2).to_string(index=False))
print("\n14 SA-ACQR rolling summary")
print(rs.round(2).to_string(index=False))

with open(D.OUT / "sync_acqr_protocol.json", "w", encoding="utf-8") as f:
    json.dump({
        "alpha": ALPHA, "gamma": GAMMA, "seed": SEED,
        "fit_days": [7, 229], "cal_days": [256, 291], "test_days": [292, 364],
        "rolling_roll_days": [int(x) for x in ROLL_DAYS],
        "rolling_history_days": 140, "rolling_fit_days": 120, "rolling_cal_days": 20,
        "rolling_update": "after each prediction date, using that date's one cluster-day peak per cluster; applied to the next prediction date",
        "hgb": {"max_iter": 300, "lr": 0.05, "leaves": 31, "seed": SEED,
                "bootstrap_ensemble": "30 bootstraps x 200 iterations"},
        "features_base": ("7 lagged peaks + 7 lagged totals + 7 lagged valley "
                          "shares + dow/month sin/cos"),
        "features_sync": ("trailing 7-day mean (lag 1) of peak-hour agreement, "
                          "peak-hour SD, cross-station peak CV, coincidence "
                          "index, peak-hour energy share"),
        "methods": ("Direct Q90; Peak-targeted CQR; Bootstrap ensemble + residual calibration; ACI; Vanilla hourly "
                    "CQR->peak; Split conformal (HGB, local); OS-CQR; OS-CQR+sync; "
                    "Peak-targeted CQR+sync; OS-ACI; SA-ACQR (bounded variant)"),
        "note": ("adaptive methods (ACI, OS-ACI, SA-ACQR) use realised peaks of "
                 "preceding test days only; all methods use identical splits, "
                 "alpha and HGB hyper-parameters; pinball loss is the 0.9-quantile "
                 "pinball loss in kWh"),
    }, f, indent=2)
print("\n14 SA-ACQR OK")
