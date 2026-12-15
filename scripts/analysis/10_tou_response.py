# -*- coding: utf-8 -*-
"""10 TOU price response (reconstructed from the observed effective unit price).

The released hourly aggregate contains 电费 and 充电量, so the effective
electricity unit price (fee / energy) of every station-hour is observed.

Design
------
1. Schedule transitions: dates whose mean 24-h unit-price profile changes by
   more than 0.07 CNY/kWh (mean |log change| across hours is not used; the
   rule is the mean absolute level change) relative to the previous day.
2. For each transition T a station-specific dose is defined as
       dose(s,h) = log( mean price in [T, T+44] / mean price in [T-45, T-1] )
   (wider price window reduces missing station-hours); the outcome window is
   balanced at [T-21, T-20] pre and [T, T+21] post.
3. Outcome: log1p(station-hour energy).  Two-way fixed effects
   (station x hour, station x date), standard errors clustered by date:
       y = alpha(s,h) + gamma(s,d) + beta * dose(s,h) * 1[d >= T] + eps
   beta is the price elasticity of station-hour energy (log-log).
4. Robustness: separate dose for price increases / decreases; dynamic
   event-study coefficients for relative weeks -3..+2 (all six included; the
   station x hour FE absorbs the common level); a lead placebo that applies
   the same dose to a fake transition 21 days earlier inside the pre-period;
   a within-station randomisation test (199 permutations of the dose across
   hours).
5. Pooled estimate: inverse-variance weighted mean of the four transitions.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import data as D  # noqa: E402

PRICE_W = 45          # station-hour price window (either side)
OUT_W = 21            # outcome window (either side)
CHANGE_THRESHOLD = 0.07
DOSE_TOL = 0.05
N_PERM = 199
RNG_SEED = 20261211

h = D.load_hourly()
h["unit_price"] = h["电费"] / h["充电量kwh"]
sh = D.build_station_hour_panel()
# missing-value policy (v3): station-level sample = stations with orders on
# the first day of the window (46); stations opening later are excluded from
# the station-level regression (they remain in cluster aggregates).
_entry = D.build_station_day_panel()
_entry = _entry[_entry["energy_kwh"] > 0].groupby("充电站ID")["date"].min()
_always = sorted(_entry[_entry == _entry.min()].index)
h = h[h["充电站ID"].isin(_always)].copy()
sh = sh[sh["充电站ID"].isin(_always)].copy()
print("TOU station-level sample:", len(_always), "stations")

# ---- 1) detect transitions ----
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


def prepare(T, stat="mean"):
    pre_price = pd.date_range(max(D.ANALYSIS_START, T - pd.Timedelta(days=PRICE_W)),
                              T - pd.Timedelta(days=1))
    post_price = pd.date_range(T, min(D.ANALYSIS_END, T + pd.Timedelta(days=PRICE_W - 1)))
    if stat == "mean":
        pp = h[h.date.isin(pre_price)].groupby(["充电站ID", "hour"])["unit_price"].mean()
        po = h[h.date.isin(post_price)].groupby(["充电站ID", "hour"])["unit_price"].mean()
    else:
        pp = h[h.date.isin(pre_price)].groupby(["充电站ID", "hour"])["unit_price"].median()
        po = h[h.date.isin(post_price)].groupby(["充电站ID", "hour"])["unit_price"].median()
    dose = np.log(po / pp).replace([np.inf, -np.inf], np.nan)

    win = pd.date_range(T - pd.Timedelta(days=OUT_W), T + pd.Timedelta(days=OUT_W - 1))
    sub = sh[sh.date.isin(win)].copy()
    sub["dose"] = pd.MultiIndex.from_arrays([sub["充电站ID"], sub["hour"]]).map(dose).to_numpy()
    undef = int(sub["dose"].isna().sum())
    sub["dose"] = sub["dose"].fillna(0.0)
    sub["y"] = np.log1p(sub["energy_kwh"].to_numpy())
    sub["post"] = (sub["date"] >= T).astype(float)
    sh_id, n_sh = codes(sub["充电站ID"].astype(str) + "_" + sub["hour"].astype(str))
    sd_id, n_sd = codes(sub["充电站ID"].astype(str) + "_" + sub["date"].astype(str))
    sub["_sh"], sub["_sd"] = sh_id, sd_id
    return sub, n_sh, n_sd, undef


def two_way_ols(sub, cols):
    """cols: array (n,) or (n,k). FE-demeaned OLS, cluster-robust by date."""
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


def two_way_ols_v(sub, cols):
    """Same as two_way_ols, also returning the cluster-robust covariance."""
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


rows, ev_rows, lead_tests = [], [], []
for T in transitions:
    sub, n_sh, n_sd, undef = prepare(T)
    d = sub["dose"].to_numpy()
    post = sub["post"].to_numpy()
    dose_cnt = sub[["充电站ID", "hour", "dose"]].drop_duplicates()
    up_mask = dose_cnt["dose"] > DOSE_TOL
    dn_mask = dose_cnt["dose"] < -DOSE_TOL
    flat_st = (dose_cnt.groupby("充电站ID")["dose"].apply(lambda s: s.abs().max() < DOSE_TOL)).sum()

    b, se = two_way_ols(sub, d * post)
    bu, seu = two_way_ols(sub, np.column_stack([np.clip(d, 0, None) * post,
                                                np.clip(d, None, 0) * post]))

    # dynamic event study: omitted base week -1; leads are -3 and -2
    from scipy.stats import chi2 as _chi2
    bins = np.floor((sub["date"] - T).dt.days.to_numpy() / 7).astype(int)
    ev_weeks = (-3, -2, 0, 1, 2)
    Xev = np.column_stack([d * (bins == w) for w in ev_weeks])
    bev, sev, Vev = two_way_ols_v(sub, Xev)
    for w, bb, ss in zip(ev_weeks, bev, sev):
        ev_rows.append({"transition": str(T.date()), "week_bin": int(w),
                        "base_week": -1, "beta": float(bb), "se": float(ss)})
    wald = float(bev[:2] @ np.linalg.pinv(Vev[:2, :2]) @ bev[:2])
    lead_tests.append({"transition": str(T.date()), "chi2": wald,
                       "df": 2, "p": float(_chi2.sf(wald, 2))})

    # lead placebo: same dose, fake transition 21 days earlier, pre-period only
    win_pl = pd.date_range(T - pd.Timedelta(days=2 * OUT_W), T - pd.Timedelta(days=1))
    subp = sh[sh.date.isin(win_pl)].copy()
    dose_map = dose_cnt.set_index(["充电站ID", "hour"])["dose"]
    subp["dose"] = pd.MultiIndex.from_arrays(
        [subp["充电站ID"], subp["hour"]]).map(dose_map).to_numpy()
    subp["dose"] = subp["dose"].fillna(0.0)
    subp["y"] = np.log1p(subp["energy_kwh"].to_numpy())
    sh_p, n_sh_p = codes(subp["充电站ID"].astype(str) + "_" + subp["hour"].astype(str))
    sd_p, n_sd_p = codes(subp["充电站ID"].astype(str) + "_" + subp["date"].astype(str))
    subp["_sh"], subp["_sd"] = sh_p, sd_p
    fake = (subp["date"] >= T - pd.Timedelta(days=OUT_W)).astype(float)
    bpl, sepl = two_way_ols(subp, subp["dose"].to_numpy() * fake.to_numpy())

    rows.append({
        "transition": str(T.date()), "n_obs": int(len(sub)),
        "n_station_hours_up": int(up_mask.sum()), "n_station_hours_down": int(dn_mask.sum()),
        "n_station_hours_flat": int(len(dose_cnt) - up_mask.sum() - dn_mask.sum()),
        "n_flat_stations": int(flat_st), "n_undefined_dose_rows": undef,
        "beta": float(b[0]), "se": float(se[0]), "t": float(b[0] / se[0]),
        "beta_up": float(bu[0]), "se_up": float(seu[0]),
        "beta_down": float(bu[1]), "se_down": float(seu[1]),
        "mean_dose_up": float(d[d > DOSE_TOL].mean()) if (d > DOSE_TOL).any() else np.nan,
        "mean_dose_down": float(d[d < -DOSE_TOL].mean()) if (d < -DOSE_TOL).any() else np.nan,
        "placebo_beta": float(bpl[0]), "placebo_se": float(sepl[0]),
        "placebo_t": float(bpl[0] / sepl[0]),
    })

tr = pd.DataFrame(rows)
D.save_csv(tr, "tou_transitions.csv")

# ---- robustness: dose from median (rather than mean) pre/post unit price ----
med_rows = []
for T in transitions:
    sub_m, n_sh_m, n_sd_m, undef_m = prepare(T, stat="median")
    d_m = sub_m["dose"].to_numpy()
    post_m = sub_m["post"].to_numpy()
    bm, sem = two_way_ols(sub_m, d_m * post_m)
    med_rows.append({"transition": str(T.date()), "n_obs": int(len(sub_m)),
                     "beta_median": float(bm[0]), "se_median": float(sem[0]),
                     "t_median": float(bm[0] / sem[0])})
med = pd.DataFrame(med_rows)
D.save_csv(med, "tou_median_dose.csv")
w_m = 1.0 / med["se_median"].to_numpy() ** 2
beta_med_pool = float(np.sum(w_m * med["beta_median"].to_numpy()) / np.sum(w_m))
se_med_pool = float(1.0 / np.sqrt(np.sum(w_m)))
ev = pd.DataFrame(ev_rows)
D.save_csv(ev, "tou_event_study.csv")
D.save_csv(pd.DataFrame(lead_tests), "tou_lead_tests.csv")

w = 1.0 / tr["se"].to_numpy() ** 2
beta_pool = float(np.sum(w * tr["beta"].to_numpy()) / np.sum(w))
se_pool = float(1.0 / np.sqrt(np.sum(w)))
print("per-transition elasticities:")
print(tr[["transition", "beta", "se", "t", "beta_up", "beta_down",
          "placebo_beta", "placebo_se"]].round(4).to_string(index=False))
print("pooled (IVW) elasticity: %.4f (se %.4f, t %.2f)" % (beta_pool, se_pool, beta_pool / se_pool))

# ---- randomisation: permute dose across hours within station ----
rng = np.random.default_rng(RNG_SEED)
perm_pool = []
per_perm = {}
for T in transitions:
    sub, n_sh, n_sd, undef = prepare(T)
    dose_cnt = sub[["充电站ID", "hour", "dose"]].drop_duplicates().reset_index(drop=True)
    g1, n1 = sub["_sh"].to_numpy(), int(sub["_sh"].max()) + 1
    g2, n2 = sub["_sd"].to_numpy(), int(sub["_sd"].max()) + 1
    y = demean2(sub["y"].to_numpy(), g1, n1, g2, n2)
    post = sub["post"].to_numpy()
    basis = dose_cnt["充电站ID"].to_numpy()
    dose_obs = dose_cnt["dose"].to_numpy()
    # observed beta and its cluster SE for scaling
    b_obs, se_obs = two_way_ols(sub, sub["dose"].to_numpy() * post)
    b_obs = float(np.atleast_1d(b_obs)[0])
    se_obs = float(np.atleast_1d(se_obs)[0])
    stats = np.empty(N_PERM)
    for it in range(N_PERM):
        perm = np.empty_like(dose_obs)
        for s in np.unique(basis):
            idx = np.where(basis == s)[0]
            perm[idx] = rng.permutation(dose_obs[idx])
        pdose = pd.Series(perm, index=pd.MultiIndex.from_arrays(
            [dose_cnt["充电站ID"], dose_cnt["hour"]]))
        dperm = pd.MultiIndex.from_arrays([sub["充电站ID"], sub["hour"]]).map(pdose).to_numpy()
        Dp = demean2(dperm * post, g1, n1, g2, n2)
        stats[it] = float(Dp @ y / (Dp @ Dp))
    per_perm[str(T.date())] = {"observed": float(b_obs), "se": float(se_obs),
                               "perm_mean": float(stats.mean()), "perm_sd": float(stats.std()),
                               "perm_p_two_sided": float((1 + np.sum(np.abs(stats) >= abs(b_obs))) / (N_PERM + 1)),
                               "perm_count_ge_obs": int(np.sum(np.abs(stats) >= abs(b_obs)))}
    print(str(T.date()), "randomisation:", per_perm[str(T.date())])

rand = pd.DataFrame([{"transition": k, **v} for k, v in per_perm.items()])
D.save_csv(rand, "tou_randomization.csv")

D.save_json({"transitions": [str(t.date()) for t in transitions],
             "price_window_days": PRICE_W, "outcome_window_days": OUT_W,
             "pooled_elasticity": beta_pool, "pooled_se": se_pool,
             "pooled_elasticity_median_dose": beta_med_pool,
             "pooled_se_median_dose": se_med_pool,
             "n_permutations": N_PERM, "rng_seed": RNG_SEED},
            "tou_protocol.json")
print("median-dose robustness: pooled %.4f (se %.4f)" % (beta_med_pool, se_med_pool))
print("10 TOU response OK")
