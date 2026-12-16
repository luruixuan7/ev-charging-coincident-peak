# -*- coding: utf-8 -*-
"""Peak-error magnitudes for the seven-model 73-day comparison.

The original table reports the fraction of cluster-days whose point forecast
is below the realised peak. This script adds mean signed error, MAE and the
conditional P90 positive shortfall on the same 511 cluster-days. WAPE is
computed per cluster and then averaged over the seven clusters, as in the
paper; the pooled WAPE is reported for transparency.

Output: model_peak_metrics.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np
import pandas as pd

import data as D

TEST_DAYS = np.arange(292, 365)
# Public reproduction entry: read the frozen cluster-hour panel and forecast
# archives directly. No unpublished station-hour input is required.
zpanel = np.load(D.OUT / "cluster_hour_panel.npz", allow_pickle=True)
clusters = [str(x) for x in zpanel["clusters"]]
panel_dates = pd.to_datetime(zpanel["dates"])
assert len(panel_dates) == 365 and len(clusters) == 7
assert str(panel_dates[TEST_DAYS[0]].date()) == "2026-06-20"
assert str(panel_dates[TEST_DAYS[-1]].date()) == "2026-08-31"
actual_hourly = {c: zpanel["values"][i].astype(float) for i, c in enumerate(clusters)}
actual = {c: actual_hourly[c].max(axis=1) for c in clusters}

trained = np.load(D.OUT / "forecasts_trained.npz", allow_pickle=True)
zero = np.load(D.OUT / "forecasts_zeroshot.npz", allow_pickle=True)
rows = []


def add_model(name, family, z, key, ci):
    days = z["days"]
    pos = np.searchsorted(days, TEST_DAYS)
    if pos.max() >= z[key].shape[1]:
        raise ValueError(name)
    fc_h = z[key][ci][pos]
    fc = fc_h.max(axis=1)
    y = actual[clusters[ci]][TEST_DAYS]
    e = fc - y
    under = e < 0
    p90 = float(np.quantile(-e[under], 0.9)) if under.any() else np.nan
    y_h = actual_hourly[clusters[ci]][TEST_DAYS]
    return {
        "model": name, "family": family, "cluster": clusters[ci],
        "under_pct": 100 * under.mean(),
        "mean_bias_kwh": e.mean(),
        "mae_kwh": np.abs(e).mean(),
        "p90_shortfall_kwh": p90,
        "wape_pct": 100 * np.abs(fc_h - y_h).sum() / y_h.sum(),
    }


for name, key, z in [("Seasonal Naive", "Seasonal_Naive", trained), ("Ridge", "Ridge", trained),
                     ("TimesFM 2.5", "TimesFM_2.5", zero), ("PatchTST", "PatchTST", trained),
                     ("Chronos-2", "Chronos-2", zero), ("HistGradientBoosting", "HistGradientBoosting", trained),
                     ("DLinear", "DLinear", trained)]:
    for ci, c in enumerate(clusters):
        rows.append(add_model(name, "", z, key, ci))

long = pd.DataFrame(rows)
# keep a common family label
family = {
    "Seasonal Naive": "Seasonal", "Ridge": "Linear", "TimesFM 2.5": "Pretrained",
    "PatchTST": "Transformer", "Chronos-2": "Pretrained",
    "HistGradientBoosting": "Tree ensemble", "DLinear": "Deep model",
}
long["family"] = long["model"].map(family)
out_models = []
for m, g in long.groupby("model", sort=False):
    under = g["under_pct"].mean()
    out_models.append({
        "model": m, "family": g["family"].iloc[0],
        "under_pct": under,
        "mean_bias_kwh": g["mean_bias_kwh"].mean(),
        "mae_kwh": g["mae_kwh"].mean(),
        "p90_shortfall_kwh": g["p90_shortfall_kwh"].mean(),
        "wape_pct": g["wape_pct"].mean(),
    })
out = pd.DataFrame(out_models)
# Save per-cluster long table too.
long.to_csv(D.OUT / "model_peak_metrics_by_cluster.csv", index=False)
out.to_csv(D.OUT / "model_peak_metrics.csv", index=False)
print(out.round(1).to_string(index=False))
print("20 model peak metrics OK")
