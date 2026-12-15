# -*- coding: utf-8 -*-
"""r02  Cross-family forecast comparison on the cluster daily-peak target.

Unified protocol (identical for all seven models):
  * cluster-hour load panel, 365 days (2025-09-01..2026-08-31);
  * context = previous 168 hours, horizon = 24 hours;
  * target-day split (0-based day index):
        fit            7..229   (223 days)
        early-stop val 230..255 (26 days, torch early stopping only)
        calibration    256..291 (36 days, used later for split conformal)
        test           292..364 (73 days)
  * daily peak = max over the 24 forecast hours; a day is "underestimated"
    when forecast peak < actual peak;
  * performance = mean over the 7 clusters of the per-cluster rate.

Models: Seasonal Naive, Ridge, HistGradientBoosting (sklearn), DLinear,
PatchTST (torch, 3 seeds averaged, MSE + early stopping), Chronos-2 and
TimesFM 2.5 (zero-shot pretrained; median / mean point forecast).
Inputs of trained models are z-normalised by the days 0..255 mean/std.
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

ROOT = Path("/root/ev_paper")
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
L, H = 168, 24
FIT_DAYS = np.arange(7, 230)
VAL_DAYS = np.arange(230, 256)
CAL_DAYS = np.arange(256, 292)
TEST_DAYS = np.arange(292, 365)
ALL_DAYS = np.arange(7, 365)
ZS_DAYS = np.concatenate([CAL_DAYS, TEST_DAYS])
SEEDS = (11, 22, 33)

_z = np.load(OUT / "cluster_hour_panel.npz", allow_pickle=True)
VALUES = _z["values"]                                  # (7, 365, 24)
CLUSTERS = [str(c) for c in _z["clusters"]]
DATES = [str(d) for d in _z["dates"]]
assert VALUES.shape == (7, 365, 24) and not np.isnan(VALUES).any()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "clusters:", CLUSTERS, flush=True)

TEST_POS = np.searchsorted(ALL_DAYS, TEST_DAYS)        # positions inside ALL_DAYS
ZS_POS = np.searchsorted(ALL_DAYS, ZS_DAYS)


# ------------------------------------------------------------------ models --
class DLinear(nn.Module):
    def __init__(self, L=168, H=24, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.lin_t = nn.Linear(L, H)
        self.lin_s = nn.Linear(L, H)

    def forward(self, x):                   # x: (B, L)
        pad = self.kernel // 2
        trend = F.avg_pool1d(x.unsqueeze(1), self.kernel, stride=1, padding=pad).squeeze(1)[:, :x.shape[1]]
        seasonal = x - trend
        return self.lin_t(trend) + self.lin_s(seasonal)


class PatchTST(nn.Module):
    def __init__(self, L=168, H=24, patch_len=16, stride=8, d_model=128, nhead=4, layers=2, dropout=0.1):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        n_patch = (L - patch_len) // stride + 1
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.zeros(1, n_patch, d_model))
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                         dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(n_patch * d_model, H)

    def forward(self, x):                   # x: (B, L)
        x = x.unfold(1, self.patch_len, self.stride)
        x = self.proj(x) + self.pos[:, :x.shape[1]]
        x = self.enc(x)
        return self.head(x.flatten(1))


def windows(z, days):
    X = np.stack([z[d - 7:d].ravel() for d in days])
    Y = np.stack([z[d] for d in days])
    return X.astype(np.float32), Y.astype(np.float32)


def train_torch(model_fn, Xtr, Ytr, Xva, Yva, seed, epochs=100, patience=10, batch=64, lr=1e-3):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_fn().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    Xtr = torch.tensor(Xtr, device=device)
    Ytr = torch.tensor(Ytr, device=device)
    Xva = torch.tensor(Xva, device=device)
    Yva = torch.tensor(Yva, device=device)
    best, best_state, pat = float("inf"), None, 0
    n = len(Xtr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for b in range(0, n, batch):
            idx = perm[b:b + batch]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = lossf(model(Xva), Yva).item()
        if v < best - 1e-6:
            best = v
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def predict_torch(model, X):
    with torch.no_grad():
        return model(torch.tensor(X, device=device)).cpu().numpy()


# ------------------------------------------------------------ trained models --
results = {}          # model -> {cluster: [under_rate, wape]}
fc_all = {}           # model -> list over clusters of (len(ALL_DAYS), 24) raw kWh
fc_zs = {}            # pretrained models -> (7, len(ZS_DAYS), 24)
t0 = time.time()

for ci, c in enumerate(CLUSTERS):
    y = VALUES[ci]
    mu, sd = float(y[:256].mean()), float(y[:256].std() or 1.0)
    z = (y - mu) / sd
    Xall, Yall = windows(z, ALL_DAYS)
    Xfit, Yfit = windows(z, FIT_DAYS)
    Xv, Yv = windows(z, VAL_DAYS)

    # 1) Seasonal Naive: previous week same hour
    fc_all.setdefault("Seasonal Naive", []).append(y[ALL_DAYS - 7].copy())

    # 2) Ridge
    r = Ridge(alpha=1.0).fit(Xfit, Yfit)
    fc_all.setdefault("Ridge", []).append(r.predict(Xall) * sd + mu)

    # 3) HistGradientBoosting (one regressor per horizon)
    p = np.empty((len(ALL_DAYS), H))
    for h in range(H):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=31, random_state=0)
        m.fit(Xfit, Yfit[:, h])
        p[:, h] = m.predict(Xall)
    fc_all.setdefault("HistGradientBoosting", []).append(p * sd + mu)

    # 4) DLinear (3 seeds averaged)
    preds = []
    for seed in SEEDS:
        m = train_torch(lambda: DLinear(L, H), Xfit, Yfit, Xv, Yv, seed)
        preds.append(predict_torch(m, Xall))
    fc_all.setdefault("DLinear", []).append(np.mean(preds, axis=0) * sd + mu)

    # 5) PatchTST (3 seeds averaged)
    preds = []
    for seed in SEEDS:
        m = train_torch(lambda: PatchTST(L, H), Xfit, Yfit, Xv, Yv, seed)
        preds.append(predict_torch(m, Xall))
    fc_all.setdefault("PatchTST", []).append(np.mean(preds, axis=0) * sd + mu)
    print(f"  [{c}] trained models done ({time.time() - t0:.0f}s)", flush=True)

# evaluate trained/statistical models on the test days
for model, pieces in fc_all.items():
    fc = np.stack(pieces)                              # (7, 358, 24)
    pr = fc[:, TEST_POS, :]
    act = VALUES[:, TEST_DAYS]
    per = {}
    for ci, c in enumerate(CLUSTERS):
        per[c] = [float((pr[ci].max(1) < act[ci].max(1)).mean()),
                  float(np.abs(pr[ci] - act[ci]).sum() / act[ci].sum())]
    results[model] = per

np.savez_compressed(OUT / "forecasts_trained.npz",
                    days=ALL_DAYS, **{k.replace(" ", "_"): np.stack(v) for k, v in fc_all.items()})

# ---------------------------------------------------------- pretrained models --
ctxs = []
for ci in range(len(CLUSTERS)):
    for d in ZS_DAYS:
        ctxs.append(VALUES[ci][d - 7:d].ravel())

# ---- Chronos-2 (amazon/chronos-2, median quantile) ----
try:
    from chronos import Chronos2Pipeline
    LOCAL_CHRONOS = "/root/models/chronos-2"
    ckpt = LOCAL_CHRONOS if os.path.isdir(LOCAL_CHRONOS) and os.path.exists(os.path.join(LOCAL_CHRONOS, "model.safetensors")) else "amazon/chronos-2"
    print("Chronos-2 checkpoint:", ckpt, flush=True)
    pipe = Chronos2Pipeline.from_pretrained(ckpt, device_map="cuda")
    rows = []
    for i, ctx in enumerate(ctxs):
        d = int(ZS_DAYS[i % len(ZS_DAYS)])
        end = pd.Timestamp(DATES[0]) + pd.Timedelta(days=d) - pd.Timedelta(hours=1)
        ts = pd.date_range(end=end, periods=168, freq="h")
        rows.append(pd.DataFrame({"id": f"s{i}", "timestamp": ts, "target": ctx}))
    ctx_df = pd.concat(rows, ignore_index=True)
    pred = pipe.predict_df(ctx_df, prediction_length=24, quantile_levels=[0.5],
                           id_column="id", timestamp_column="timestamp", target="target")
    qcol = "0.5" if "0.5" in pred.columns else "predictions"
    pred["id_num"] = pred["id"].str[1:].astype(int)
    pred = pred.sort_values(["id_num", "timestamp"])
    med = pred[qcol].to_numpy().reshape(len(ctxs), 24)
    med = med.reshape(len(CLUSTERS), len(ZS_DAYS), 24)
    fc_zs["Chronos-2"] = med
    print("Chronos-2 OK", flush=True)
except Exception as e:
    print("Chronos-2 FAILED:", type(e).__name__, str(e)[:400], flush=True)

# ---- TimesFM 2.5 (point forecast) ----
try:
    from timesfm import TimesFM_2p5_200M_torch, configs
    LOCAL_TF = "/root/models/timesfm-2.5-200m-pytorch"
    tfckpt = LOCAL_TF if os.path.isdir(LOCAL_TF) and os.path.exists(os.path.join(LOCAL_TF, "model.safetensors")) and os.path.getsize(os.path.join(LOCAL_TF, "model.safetensors")) == 925181104 else None
    if tfckpt is None:
        raise RuntimeError("TimesFM local model not ready; skip (rerun later)")
    print("TimesFM checkpoint:", tfckpt, flush=True)
    model = TimesFM_2p5_200M_torch.from_pretrained(tfckpt)
    fc_cfg = configs.ForecastConfig(max_context=168, max_horizon=24, per_core_batch_size=32)
    model.compile(fc_cfg)
    mean, _ = model.forecast(24, [np.asarray(c, dtype=np.float32) for c in ctxs])
    if hasattr(mean, "detach"):
        mean = mean.detach().cpu().numpy()
    tf = np.asarray(mean, dtype=np.float64).reshape(len(CLUSTERS), len(ZS_DAYS), 24)
    fc_zs["TimesFM 2.5"] = tf
    print("TimesFM 2.5 OK", flush=True)
except Exception as e:
    print("TimesFM 2.5 FAILED:", type(e).__name__, str(e)[:400], flush=True)

# evaluate pretrained models on test days (positions after the calibration block)
ncal = len(CAL_DAYS)
for model, fc in fc_zs.items():
    per = {}
    pr_all = fc[:, ncal:, :]
    for ci, c in enumerate(CLUSTERS):
        act = VALUES[ci][TEST_DAYS]
        pr = pr_all[ci]
        per[c] = [float((pr.max(1) < act.max(1)).mean()),
                  float(np.abs(pr - act).sum() / act.sum())]
    results[model] = per

if fc_zs:
    np.savez_compressed(OUT / "forecasts_zeroshot.npz", days=ZS_DAYS,
                        **{k.replace(" ", "_"): v for k, v in fc_zs.items()})

# ------------------------------------------------------------------- outputs --
fam = {"Seasonal Naive": "seasonal", "Ridge": "linear", "HistGradientBoosting": "tree",
       "DLinear": "deep", "PatchTST": "transformer",
       "Chronos-2": "pretrained", "TimesFM 2.5": "pretrained"}
long_rows, agg_rows = [], []
for model, per in results.items():
    for c in CLUSTERS:
        long_rows.append({"model": model, "family": fam[model], "cluster_id": c,
                          "n_test_days": len(TEST_DAYS),
                          "underestimation_percent": round(per[c][0] * 100, 2),
                          "wape_percent": round(per[c][1] * 100, 2)})
    agg_rows.append({"model": model, "family": fam[model],
                     "underestimation_percent": round(np.mean([per[c][0] for c in CLUSTERS]) * 100, 2),
                     "wape_percent": round(np.mean([per[c][1] for c in CLUSTERS]) * 100, 2)})
pd.DataFrame(long_rows).to_csv(OUT / "forecast_models_by_cluster.csv", index=False)
pd.DataFrame(agg_rows).sort_values("underestimation_percent").to_csv(
    OUT / "model_peak_underestimation.csv", index=False)

protocol = {
    "context_length_hours": L, "horizon_hours": H,
    "days_total": 365, "date_start": DATES[0], "date_end": DATES[-1],
    "fit_days": [int(FIT_DAYS[0]), int(FIT_DAYS[-1])],
    "val_days": [int(VAL_DAYS[0]), int(VAL_DAYS[-1])],
    "cal_days": [int(CAL_DAYS[0]), int(CAL_DAYS[-1])],
    "test_days": [int(TEST_DAYS[0]), int(TEST_DAYS[-1])],
    "n_test_days": int(len(TEST_DAYS)),
    "normalisation": "z-score by days 0..255 mean/std",
    "torch_seeds": list(SEEDS), "torch_loss": "MSE", "torch_epochs_max": 100,
    "torch_patience": 10, "torch_lr": 1e-3, "torch_batch": 64,
    "chronos_checkpoint": "amazon/chronos-2 (median q0.5, zero-shot)",
    "timesfm_checkpoint": "google/timesfm-2.5-200m-pytorch (mean, zero-shot)",
    "underestimation_definition": "forecast daily peak < actual daily peak",
}
(OUT / "forecast_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
print(pd.DataFrame(agg_rows).sort_values("underestimation_percent").to_string(index=False))
print("r02 OK in", round(time.time() - t0), "s")
