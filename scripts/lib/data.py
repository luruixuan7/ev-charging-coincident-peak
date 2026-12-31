# -*- coding: utf-8 -*-
"""Shared data layer for the reproducible EV charging analysis pipeline.

Conventions (stated explicitly, enforced by assertions)
-------------------------------------------------------
* The released hourly/daily aggregates contain only station-hours /
  station-days with at least one order.  A station-hour (or station-day) that
  is absent from the released table therefore means "no orders recorded",
  i.e. zero energy.  Every complete panel built here is produced by an explicit
  ``reindex(..., fill_value=0)`` and is validated: no NaN, expected grid size,
  and total energy identical to the raw table.
* The analysis window is the complete calendar year 2024-09-01 .. 2025-08-31
  (365 days).  The two partial edge days of the source (2024-08-30 and
  2024-08-31) are excluded; they are documented in the data audit.
* Never compare values that could be NaN.  Every panel returned by this module
  has passed ``assert_finite`` before downstream code can use it.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "datasets"
PRIMARY = DATA / "primary_aggregate"
HOUR_DIR = PRIMARY / "小时聚合"
DAY_DIR = PRIMARY / "日聚合"
META = PRIMARY / "station_metadata.csv"
JIAXING = DATA / "external" / "jiaxing_aggregate"
DATA6 = DATA / "external" / "data6"
OUT = PROJECT / "results" / "reproduced"
OUT.mkdir(parents=True, exist_ok=True)

ANALYSIS_START = pd.Timestamp("2024-09-01")
ANALYSIS_END = pd.Timestamp("2025-08-31")
HOURS = list(range(24))

SEASON_MAP = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
              5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn",
              10: "autumn", 11: "autumn"}
SEASON_ORDER = ["winter", "spring", "summer", "autumn"]
# Valley-price hours as used in the descriptive metric.
TOU_VALLEY_HOURS = sorted({23, 0, 1, 2, 3, 4, 5, 11, 12, 13, 14})


# ----------------------------------------------------------------- helpers --
def assert_finite(df: pd.DataFrame, what: str):
    """Fail loudly if any value is NaN/None.  No silent NaN can downstream."""
    if isinstance(df, pd.Series):
        bad = int(df.isna().sum())
    else:
        bad = int(df.isna().sum().sum())
    if bad:
        raise AssertionError(f"{what}: {bad} missing/NaN values; refusing to continue")


def assert_close(a: float, b: float, what: str, tol: float = 1e-6):
    if not np.isfinite(a) or not np.isfinite(b):
        raise AssertionError(f"{what}: non-finite value ({a}, {b})")
    if abs(a - b) > tol * max(1.0, abs(a), abs(b)):
        raise AssertionError(f"{what}: {a} != {b}")


def save_csv(df: pd.DataFrame, name: str, check_finite: bool = True) -> Path:
    """Write a CSV only after a NaN check; records the row count."""
    if check_finite:
        assert_finite(df, name)
    path = OUT / name
    df.to_csv(path, index=False)
    return path


def save_json(obj, name: str) -> Path:
    path = OUT / name

    def default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        if isinstance(o, (pd.Timestamp,)):
            return str(o.date() if o.hour == 0 and o.minute == 0 and o.second == 0 else o)
        raise TypeError(type(o))

    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=default),
                    encoding="utf-8")
    return path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------- loaders --
# Released dates are shifted labels. Retain the source calendar phase for
# weekday-sensitive analyses; do not infer weekdays directly from those labels.
PUBLIC_WEEKDAY_PHASE = 1

def calendar_weekday(values):
    if isinstance(values, pd.Series):
        return (pd.to_datetime(values).dt.dayofweek + PUBLIC_WEEKDAY_PHASE) % 7
    if isinstance(values, (pd.Timestamp, __import__('datetime').datetime)):
        return (values.weekday() + PUBLIC_WEEKDAY_PHASE) % 7
    return (pd.DatetimeIndex(values).dayofweek + PUBLIC_WEEKDAY_PHASE) % 7

PRIMARY_COLUMN_MAP = {
    "station_id": "充电站ID", "cluster": "簇编号", "orders": "订单数",
    "energy_kwh": "充电量kwh", "energy_charge_cny": "电费",
    "service_fee_cny": "服务费", "transaction_amount_cny": "交易金额",
    "active_vehicles": "活跃车辆数", "active_guns": "活跃充电枪数"
}
def _read_primary(path):
    frame = pd.read_csv(path, dtype={"station_id": str, "充电站ID": str}).rename(columns=PRIMARY_COLUMN_MAP)
    if "date" in frame:
        labels = pd.to_datetime(frame["date"])
        if labels.min() < pd.Timestamp("2024-08-30") or labels.max() > pd.Timestamp("2025-08-31"):
            raise ValueError("Expected the confidentiality-shifted primary release. Read DATE_CONVENTION.md; do not mix source-calendar and public-label inputs.")
    return frame

def load_metadata() -> pd.DataFrame:
    meta = _read_primary(META).rename(columns={"簇编号": "cluster"})
    assert_finite(meta, "station metadata")
    return meta


def load_hourly() -> pd.DataFrame:
    """Raw station-hour aggregate (only station-hours with orders), all dates."""
    frames = [_read_primary(PRIMARY / "station_hour.csv")] if (PRIMARY / "station_hour.csv").exists() else [_read_primary(f) for f in sorted(HOUR_DIR.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    meta = load_metadata()[["充电站ID", "cluster"]]
    df = df.merge(meta, on="充电站ID", how="left", validate="many_to_one")
    if df["cluster"].isna().any():
        raise AssertionError("hourly rows without a cluster mapping")
    assert_finite(df[["充电量kwh", "订单数", "电费", "服务费", "交易金额"]], "hourly raw")
    return df


def load_daily() -> pd.DataFrame:
    """Raw station-day aggregate (only station-days with orders), all dates."""
    frames = [_read_primary(PRIMARY / "station_day.csv")] if (PRIMARY / "station_day.csv").exists() else [_read_primary(f) for f in sorted(DAY_DIR.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    meta = load_metadata()[["充电站ID", "cluster"]]
    df = df.merge(meta, on="充电站ID", how="left", validate="many_to_one")
    if df["cluster"].isna().any():
        raise AssertionError("daily rows without a cluster mapping")
    assert_finite(df[["充电量kwh", "订单数"]], "daily raw")
    return df


# ------------------------------------------------------------- panel builders --
def _date_range(start, end):
    return pd.date_range(start, end, freq="D")


def build_cluster_hour_panel(start=ANALYSIS_START, end=ANALYSIS_END) -> pd.DataFrame:
    """Complete cluster x date x hour energy panel for the analysis window.

    Missing station-hours are zero energy (no orders).  Validated: no NaN,
    complete 7*365*24 grid, total energy equals the raw hourly table for the
    same window.
    """
    h = load_hourly()
    clusters = sorted(h["cluster"].unique())
    dates = _date_range(start, end)
    hours = HOURS
    base = (h.groupby(["cluster", "date", "hour"], as_index=False)["充电量kwh"].sum()
            .rename(columns={"充电量kwh": "energy_kwh"}))
    raw_window = base[(base["date"] >= start) & (base["date"] <= end)]
    idx = pd.MultiIndex.from_product([clusters, dates, hours], names=["cluster", "date", "hour"])
    panel = base.set_index(["cluster", "date", "hour"]).reindex(idx, fill_value=0.0).reset_index()
    assert_finite(panel, "cluster-hour panel")
    if len(panel) != len(clusters) * len(dates) * len(hours):
        raise AssertionError("cluster-hour panel is not a complete grid")
    assert_close(panel["energy_kwh"].sum(), raw_window["energy_kwh"].sum(),
                 "cluster-hour panel vs raw window energy")
    panel["season"] = panel["date"].dt.month.map(SEASON_MAP)
    panel["day_type"] = np.where(calendar_weekday(panel["date"]) < 5, "weekday", "weekend")
    return panel


def build_station_hour_panel(start=ANALYSIS_START, end=ANALYSIS_END) -> pd.DataFrame:
    """Complete station x date x hour energy panel (53 stations with orders)."""
    h = load_hourly()
    stations = sorted(h["充电站ID"].unique())
    dates = _date_range(start, end)
    base = (h.groupby(["充电站ID", "date", "hour"], as_index=False)["充电量kwh"].sum()
            .rename(columns={"充电量kwh": "energy_kwh"}))
    raw_window = base[(base["date"] >= start) & (base["date"] <= end)]
    idx = pd.MultiIndex.from_product([stations, dates, HOURS],
                                     names=["充电站ID", "date", "hour"])
    panel = base.set_index(["充电站ID", "date", "hour"]).reindex(idx, fill_value=0.0).reset_index()
    assert_finite(panel, "station-hour panel")
    assert_close(panel["energy_kwh"].sum(), raw_window["energy_kwh"].sum(),
                 "station-hour panel vs raw window energy")
    meta = load_metadata()[["充电站ID", "cluster"]]
    panel = panel.merge(meta, on="充电站ID", how="left", validate="many_to_one")
    assert_finite(panel[["cluster"]], "station-hour panel cluster mapping")
    return panel


def build_station_day_panel(start=ANALYSIS_START, end=ANALYSIS_END) -> pd.DataFrame:
    """Complete station x date energy panel, derived from hourly aggregates."""
    sh = build_station_hour_panel(start, end)
    panel = (sh.groupby(["充电站ID", "cluster", "date"], as_index=False)["energy_kwh"].sum()
             .sort_values(["cluster", "充电站ID", "date"]))
    assert_finite(panel, "station-day panel")
    return panel


def cluster_day_metrics(panel: pd.DataFrame) -> pd.DataFrame:
    """Daily coincidence metrics per cluster from the complete cluster-hour panel.

    P(c,d) = max_h sum_s y(s,d,h); S(c,d) = sum_s max_h y(s,d,h);
    CI = P/S; DS = 1 - CI.  Computed from the station-hour panel so the
    sum-of-station-peaks term is exact.
    """
    sh = build_station_hour_panel(panel["date"].min(), panel["date"].max())
    # cluster-hour load (max over hours) from complete panel
    ch_peak = (panel.groupby(["cluster", "date"])["energy_kwh"].max()
               .rename("cluster_peak_kwh"))
    ch_energy = (panel.groupby(["cluster", "date"])["energy_kwh"].sum()
                 .rename("daily_energy_kwh"))
    peak_hour = (panel.loc[panel.groupby(["cluster", "date"])["energy_kwh"].idxmax()]
                 .set_index(["cluster", "date"])["hour"].rename("peak_hour"))
    st_peak = (sh.groupby(["cluster", "充电站ID", "date"])["energy_kwh"].max()
               .groupby(["cluster", "date"]).sum().rename("station_peak_sum_kwh"))
    out = pd.concat([ch_peak, ch_energy, peak_hour, st_peak], axis=1).reset_index()
    assert_finite(out, "cluster-day metrics")
    out["coincident_index"] = out["cluster_peak_kwh"] / out["station_peak_sum_kwh"]
    out["diversity_saving"] = 1.0 - out["coincident_index"]
    out["season"] = out["date"].dt.month.map(SEASON_MAP)
    out["day_type"] = np.where(calendar_weekday(out["date"]) < 5, "weekday", "weekend")
    assert_finite(out, "cluster-day metrics (derived)")
    return out

def complete_weeks(daily_piv):
    """Aggregate a daily date-indexed matrix into complete 7-day blocks.

    The first block starts at the first index date.  The trailing partial week
    (fewer than 7 days) is dropped.  Missing dates inside the span are treated
    as absent and become zero in the block sum.  Returns (weekly, n_weeks).
    """
    start = daily_piv.index.min()
    end = daily_piv.index.max()
    n_weeks = int((end - start).days // 7)
    days = (daily_piv.index - start).days
    keep = days < n_weeks * 7
    part = daily_piv.loc[keep]
    block = ((part.index - start).days // 7).to_numpy()
    weekly = part.groupby(block).sum()
    weekly = weekly.reindex(range(n_weeks), fill_value=0.0)
    return weekly, n_weeks
