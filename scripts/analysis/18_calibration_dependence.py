# -*- coding: utf-8 -*-
"""Date-blocked and cluster-level diagnostics for the calibration comparison.

The static comparison has 73 dates x 7 clusters = 511 cases. The sparse
rolling comparison has 16 dates x 7 clusters = 112 cases and updates the
adaptive state only after each seven-day block. Cases on the same date are
therefore not independent. This script reports:

* Wilson intervals for the main adaptive methods;
* per-cluster undercoverage for the main comparison;
* date-blocked bootstrap intervals for undercoverage and paired 0.9-pinball
  differences (resampling dates, not individual cluster-days);
* a date-block-level undercoverage summary.

Outputs:
  calibration_dependence_summary.csv
  calibration_dependence_by_cluster.csv
  calibration_dependence_pinball_pairs.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

SEED = 20261215
N_BOOT = 5000
ALPHA = 0.1

panel = D.build_cluster_hour_panel()
clusters = sorted(panel["cluster"].unique())
fit = np.arange(7, 230)
sd = {}
for c in clusters:
    piv = (panel[panel["cluster"] == c]
           .pivot_table(index="date", columns="hour", values="energy_kwh",
                        aggfunc="sum", fill_value=0.0).sort_index())
    dp = piv.to_numpy(float).max(axis=1)
    sd[c] = float(dp[fit].std())


def wilson(k, n, z=1.959963984540054):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def pinball(up, y):
    return np.where(y > up, 0.9 * (y - up), 0.1 * (up - y))


def block_bootstrap(df, value_col, n_boot=N_BOOT):
    """Resample dates; return mean and percentile 95% interval."""
    rng = np.random.default_rng(SEED)
    g = df.groupby("day")[value_col].mean().to_numpy(float)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    vals = g[idx].mean(axis=1)
    return float(g.mean()), float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


out_summary, out_cluster, out_pairs = [], [], []
for protocol in ["static", "rolling"]:
    df = pd.read_csv(D.OUT / f"sync_acqr_{protocol}_cases.csv")
    df["pinball_kwh"] = pinball(df["upper"].to_numpy(), df["y"].to_numpy()) * df["cluster"].map(sd)
    df["margin_kwh"] = (df["upper"] - df["y"]) * df["cluster"].map(sd)
    df["day"] = df["day"].astype(int)
    for method, g in df.groupby("method"):
        n = len(g)
        k = int(g["under"].sum())
        lo, hi = wilson(k, n)
        mean, blo, bhi = block_bootstrap(g, "under")
        out_summary.append({
            "protocol": protocol, "method": method, "n_cases": n,
            "n_dates": g["day"].nunique(), "under_pct": 100 * k / n,
            "wilson_lo": lo, "wilson_hi": hi,
            "date_block_under_pct": 100 * mean,
            "date_block_lo": 100 * blo, "date_block_hi": 100 * bhi,
            "pinball_kwh": float(g["pinball_kwh"].mean()),
            "margin_kwh": float(g["margin_kwh"].mean()),
        })
        if method in ["OS-ACI", "SA-ACQR", "Peak-targeted CQR"]:
            for c, gc in g.groupby("cluster"):
                out_cluster.append({
                    "protocol": protocol, "method": method, "cluster": c,
                    "n_cases": len(gc), "under_pct": 100 * gc["under"].mean(),
                    "pinball_kwh": float(gc["pinball_kwh"].mean()),
                    "margin_kwh": float(gc["margin_kwh"].mean()),
                })

    # paired pinball differences (positive = first method has larger loss)
    pairs = [
        ("OS-ACI", "SA-ACQR"),
        ("OS-ACI", "Peak-targeted CQR"),
        ("SA-ACQR", "Peak-targeted CQR"),
        ("OS-ACI", "ACI"),
        ("OS-ACI", "EnbPI"),
    ]
    for a, b in pairs:
        if a not in set(df["method"]) or b not in set(df["method"]):
            continue
        ga = df[df["method"] == a].set_index(["cluster", "day"])["pinball_kwh"]
        gb = df[df["method"] == b].set_index(["cluster", "day"])["pinball_kwh"]
        common = ga.index.intersection(gb.index)
        if len(common) == 0:
            continue
        diff = (ga.loc[common] - gb.loc[common])
        d = diff.groupby("day").mean().to_frame("diff").reset_index()
        mean, lo, hi = block_bootstrap(d, "diff")
        out_pairs.append({
            "protocol": protocol, "method_a": a, "method_b": b,
            "n_cases": len(common),
            "mean_diff_kwh": mean, "ci_lo": lo, "ci_hi": hi,
        })

summary = pd.DataFrame(out_summary)
summary.to_csv(D.OUT / "calibration_dependence_summary.csv", index=False)
pd.DataFrame(out_cluster).to_csv(D.OUT / "calibration_dependence_by_cluster.csv", index=False)
pd.DataFrame(out_pairs).to_csv(D.OUT / "calibration_dependence_pinball_pairs.csv", index=False)

print("calibration dependence summary")
print(summary[summary.method.isin(["OS-ACI", "SA-ACQR", "Peak-targeted CQR", "ACI"])]
      [["protocol", "method", "n_cases", "n_dates", "under_pct", "wilson_lo",
        "wilson_hi", "date_block_lo", "date_block_hi", "pinball_kwh"]].round(2).to_string(index=False))
print("\npaired pinball differences")
print(pd.DataFrame(out_pairs).round(2).to_string(index=False))
print("\nby-cluster OS-ACI / SA-ACQR")
print(pd.DataFrame(out_cluster)[pd.DataFrame(out_cluster).method.isin(["OS-ACI", "SA-ACQR"])]
      .pivot_table(index="cluster", columns=["protocol", "method"], values="under_pct").round(2).to_string())
print("18 calibration dependence OK")
