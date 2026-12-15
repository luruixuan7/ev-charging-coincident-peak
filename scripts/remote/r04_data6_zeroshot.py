# -*- coding: utf-8 -*-
"""r04  Zero-shot pretrained models on the public single-series benchmarks.

Protocol: for each of the 10 public hourly series, the last 20% of days is the
evaluation block; consecutive non-overlapping 24-hour windows are forecast from
the previous 168 hours (z-normalised by the first 80% mean/std).  A window is
"peak-underestimated" when the forecast daily max is below the actual daily max.
Reports per-dataset rates and the mean over the 10 series for Chronos-2 and
TimesFM 2.5 (the two pretrained models that need a GPU).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/ev_paper")
DATA = ROOT / "data" / "data6"
OUT = ROOT / "results"
DATASETS = sorted(d.name for d in DATA.iterdir() if d.is_dir())
print("datasets:", DATASETS, flush=True)

series = {}
contexts, meta = [], []
for ds in DATASETS:
    y = pd.read_csv(DATA / ds / "hourly_total.csv")["energy_kwh"].astype(float).to_numpy()
    n = len(y)
    start = int(n * 0.80)
    start = start - (start % 24)                       # align to whole days
    mu, sd = y[:start].mean(), y[:start].std() or 1.0
    series[ds] = (y, start, mu, sd)
    for i in range(start, n - 24 + 1, 24):             # non-overlapping daily windows
        contexts.append(((y[i - 168:i] - mu) / sd).astype(np.float32))
        meta.append((ds, i))
print("windows:", len(contexts), flush=True)

result_rows = []

# ---- Chronos-2 ----
try:
    from chronos import Chronos2Pipeline
    LOCAL_CHRONOS = "/root/models/chronos-2"
    ckpt = LOCAL_CHRONOS if os.path.isdir(LOCAL_CHRONOS) and os.path.exists(os.path.join(LOCAL_CHRONOS, "model.safetensors")) else "amazon/chronos-2"
    print("Chronos-2 checkpoint:", ckpt, flush=True)
    pipe = Chronos2Pipeline.from_pretrained(ckpt, device_map="cuda")
    rows = []
    for k, ctx in enumerate(contexts):
        ts = pd.date_range(end=pd.Timestamp("2021-01-01") - pd.Timedelta(hours=1),
                           periods=168, freq="h")
        rows.append(pd.DataFrame({"id": f"s{k}", "timestamp": ts, "target": ctx}))
    ctx_df = pd.concat(rows, ignore_index=True)
    pred = pipe.predict_df(ctx_df, prediction_length=24, quantile_levels=[0.5],
                           id_column="id", timestamp_column="timestamp", target="target")
    qcol = "0.5" if "0.5" in pred.columns else "predictions"
    med = pred.pivot(index="timestamp", columns="id", values=qcol)
    med = med[[f"s{i}" for i in range(len(contexts))]].values.T
    # regroup by dataset
    idx = {}
    for k, (ds, i) in enumerate(meta):
        idx.setdefault(ds, []).append(k)
    for ds in DATASETS:
        y, start, mu, sd = series[ds]
        rows_k = idx[ds]
        pr = med[rows_k] * sd + mu
        act = np.stack([y[meta[k][1]:meta[k][1] + 24] for k in rows_k])
        under = (pr.max(1) < act.max(1)).mean()
        result_rows.append({"dataset": ds, "model": "Chronos-2", "windows": len(rows_k),
                            "peak_underestimation_percent": round(float(under) * 100, 2)})
    print("Chronos-2 OK", flush=True)
except Exception as e:
    print("Chronos-2 FAILED:", type(e).__name__, str(e)[:400], flush=True)

# ---- TimesFM 2.5 ----
try:
    from timesfm import TimesFM_2p5_200M_torch, configs
    LOCAL_TF = "/root/models/timesfm-2.5-200m-pytorch"
    tfckpt = LOCAL_TF if os.path.isdir(LOCAL_TF) and os.path.exists(os.path.join(LOCAL_TF, "model.safetensors")) else "google/timesfm-2.5-200m-pytorch"
    print("TimesFM checkpoint:", tfckpt, flush=True)
    model = TimesFM_2p5_200M_torch.from_pretrained(tfckpt)
    fc_cfg = configs.ForecastConfig(max_context=168, max_horizon=24, per_core_batch_size=32)
    model.compile(fc_cfg)
    mean, _ = model.forecast(24, [np.asarray(c) for c in contexts])
    if hasattr(mean, "detach"):
        mean = mean.detach().cpu().numpy()
    tf = np.asarray(mean, dtype=np.float64)
    idx = {}
    for k, (ds, i) in enumerate(meta):
        idx.setdefault(ds, []).append(k)
    for ds in DATASETS:
        y, start, mu, sd = series[ds]
        rows_k = idx[ds]
        pr = tf[rows_k] * sd + mu
        act = np.stack([y[meta[k][1]:meta[k][1] + 24] for k in rows_k])
        under = (pr.max(1) < act.max(1)).mean()
        result_rows.append({"dataset": ds, "model": "TimesFM 2.5", "windows": len(rows_k),
                            "peak_underestimation_percent": round(float(under) * 100, 2)})
    print("TimesFM 2.5 OK", flush=True)
except Exception as e:
    print("TimesFM 2.5 FAILED:", type(e).__name__, str(e)[:400], flush=True)

df = pd.DataFrame(result_rows)
df.to_csv(OUT / "data6_zeroshot_results.csv", index=False)
if len(df):
    summary = df.groupby("model")["peak_underestimation_percent"].mean().round(2)
    print(summary.to_string())
print("r04 done")
