# -*- coding: utf-8 -*-
"""Shared data loaders for figure scripts (released aggregates + reproduced outputs)."""
import glob

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from _style import PROJECT

REPRO = PROJECT / "results" / "reproduced"
TABLES = PROJECT / "results" / "tables"
HOUR_DIR = PROJECT / "datasets" / "primary_aggregate" / "小时聚合"
DAY_DIR = PROJECT / "datasets" / "primary_aggregate" / "日聚合"

TOU_VALLEY = {11, 12, 13, 14, 23, 0, 1, 2, 3, 4, 5}  # paper's valley-price window
PEAK_HOUR = 11

SEASON_MAP = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
              5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn",
              10: "autumn", 11: "autumn"}


def load_hourly():
    meta = pd.read_csv(PROJECT / "datasets" / "primary_aggregate" / "station_metadata.csv",
                       dtype={"充电站ID": str}).rename(columns={"簇编号": "cluster"})
    df = pd.concat([pd.read_csv(f, dtype={"充电站ID": str})
                    for f in sorted(glob.glob(str(HOUR_DIR / "*.csv")))], ignore_index=True)
    df = df.merge(meta, on="充电站ID", how="left")
    df["date"] = pd.to_datetime(df["date"])
    df["unit_price"] = df["电费"] / df["充电量kwh"].replace(0, np.nan)
    return df


def load_daily():
    meta = pd.read_csv(PROJECT / "datasets" / "primary_aggregate" / "station_metadata.csv",
                       dtype={"充电站ID": str}).rename(columns={"簇编号": "cluster"})
    df = pd.concat([pd.read_csv(f, dtype={"充电站ID": str})
                    for f in sorted(glob.glob(str(DAY_DIR / "*.csv")))], ignore_index=True)
    df = df.merge(meta, on="充电站ID", how="left")
    df["date"] = pd.to_datetime(df["date"])
    return df


def cluster_hourly():
    """Cluster-hour energy (rows: cluster x date x hour)."""
    return (load_hourly()
            .groupby(["cluster", "date", "hour"])["充电量kwh"]
            .sum().reset_index())


def hourly_unit_price():
    """Mean effective electricity unit price (CNY/kWh) by hour, with P10-P90 band."""
    h = load_hourly()
    g = h.dropna(subset=["unit_price"]).groupby("hour")["unit_price"]
    return pd.DataFrame({"mean": g.mean(), "p10": g.quantile(0.1),
                         "p90": g.quantile(0.9)}).reindex(range(24))


def mean_load_by_hour():
    """Mean cluster-hour energy (kWh) by hour on the complete zero-filled panel."""
    z = np.load(REPRO / "cluster_hour_panel.npz", allow_pickle=True)
    return pd.Series(z["values"].astype(float).mean(axis=(0, 1)), index=range(24))


def pca_by_cluster(daily=None):
    """PC1 variance share and per-station R2 on log1p station-day matrices.

    Matches the paper register: PC1 = 0.461 ... 0.852 across C01..C07.
    """
    daily = load_daily() if daily is None else daily
    rows = []
    for cl, g in daily.groupby("cluster"):
        piv = g.pivot_table(index="date", columns="充电站ID", values="充电量kwh",
                            aggfunc="sum", fill_value=0)
        X = np.log1p(piv.values)
        pc1 = PCA(n_components=1).fit(X).explained_variance_ratio_[0]
        scores = PCA(n_components=1).fit(X).transform(X)[:, 0]
        r2 = np.array([np.corrcoef(X[:, j], scores)[0, 1] ** 2 for j in range(X.shape[1])])
        rows.append({"cluster": cl, "pc1_share": pc1, "n_stations": X.shape[1],
                     "n_days": X.shape[0], "station_r2": r2})
    return pd.DataFrame(rows)


def daily_peak_metrics():
    return pd.read_csv(REPRO / "annual_daily_peak_metrics.csv")


def bootstrap_ci():
    return pd.read_csv(REPRO / "annual_peak_bootstrap_ci.csv")


def capacity_daily():
    return pd.read_csv(REPRO / "capacity_weekly_naive_daily.csv")


def counterfactual_daily():
    return pd.read_csv(REPRO / "policy_counterfactual_daily.csv")


def counterfactual_summary():
    return pd.read_csv(REPRO / "policy_counterfactual_summary.csv")


def jiaxing_shared():
    return pd.read_csv(REPRO / "jiaxing_common_factor.csv")


def calibration_leave_one_cluster():
    return pd.read_csv(REPRO / "calibration_leave_one_cluster.csv")


def calibration_rolling_summary():
    return pd.read_csv(REPRO / "calibration_rolling_primary_summary.csv")


def calibration_split_conformal():
    return pd.read_csv(REPRO / "calibration_split_conformal.csv")


def jiaxing_peak_calibration():
    return pd.read_csv(REPRO / "jiaxing_peak_calibration.csv")


def jiaxing_holdout():
    return pd.read_csv(REPRO / "jiaxing_representative_holdout.csv")

def sync_acqr_static():
    return pd.read_csv(REPRO / "sync_acqr_static_summary.csv")


def sync_acqr_rolling():
    return pd.read_csv(REPRO / "sync_acqr_rolling_summary.csv")
