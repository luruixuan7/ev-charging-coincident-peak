# -*- coding: utf-8 -*-
"""r01  Build the complete cluster-hour panel on the remote server.

Same conventions as the local pipeline: analysis window 2025-09-01..2026-08-31
(365 days), released aggregates contain only station-hours with orders, an
absent station-hour means zero energy, complete grid via explicit
reindex(fill_value=0), no NaN allowed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/ev_paper")
DATA = ROOT / "data"
OUT = ROOT / "results"
ANALYSIS_START, ANALYSIS_END = "2025-09-01", "2026-08-31"

meta = pd.read_csv(DATA / "station_metadata.csv", dtype={"充电站ID": str})
meta = meta.rename(columns={"簇编号": "cluster"})
frames = [pd.read_csv(f, dtype={"充电站ID": str}) for f in sorted((DATA / "hourly").glob("*.csv"))]
h = pd.concat(frames, ignore_index=True)
h["date"] = pd.to_datetime(h["date"])
h = h.merge(meta[["充电站ID", "cluster"]], on="充电站ID", how="left", validate="many_to_one")
assert h["cluster"].notna().all()

dates = pd.date_range(ANALYSIS_START, ANALYSIS_END, freq="D")
clusters = sorted(h["cluster"].unique())
hw = h[(h["date"] >= dates[0]) & (h["date"] <= dates[-1])]

base = hw.groupby(["cluster", "date", "hour"], as_index=False)["充电量kwh"].sum()
idx = pd.MultiIndex.from_product([clusters, dates, range(24)], names=["cluster", "date", "hour"])
panel = base.set_index(["cluster", "date", "hour"]).reindex(idx, fill_value=0.0).reset_index()
assert not panel["充电量kwh"].isna().any(), "NaN in complete panel"
assert len(panel) == len(clusters) * len(dates) * 24
assert abs(panel["充电量kwh"].sum() - hw["充电量kwh"].sum()) < 1e-6

arr = panel["充电量kwh"].to_numpy().reshape(len(clusters), len(dates), 24)
np.savez_compressed(OUT / "cluster_hour_panel.npz",
                    values=arr.astype(np.float64),
                    clusters=np.array(clusters),
                    dates=np.array([d.strftime("%Y-%m-%d") for d in dates]))
summary = {
    "clusters": clusters, "days": len(dates),
    "date_min": str(dates[0].date()), "date_max": str(dates[-1].date()),
    "total_energy_kwh": float(panel["充电量kwh"].sum()),
    "raw_window_energy_kwh": float(hw["充电量kwh"].sum()),
    "release_energy_kwh": float(h["充电量kwh"].sum()),
    "release_rows": int(len(h)),
    "window_rows": int(len(hw)),
    "stations_with_orders": int(h["充电站ID"].nunique()),
    "convention": "absent station-hour = zero energy; explicit reindex(fill_value=0); validated",
}
(OUT / "panel_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("r01 OK", summary["total_energy_kwh"], arr.shape)
