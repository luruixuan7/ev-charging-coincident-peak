# -*- coding: utf-8 -*-
"""09 Data6 public single-series validation with local CPU models.

Protocol (same as remote r04, so the pretrained models can be merged):
  * last 20% of days = evaluation block, consecutive non-overlapping 24-hour
    windows; context = previous 168 hours; z-normalised by the first 80%;
  * peak underestimation: forecast daily max < actual daily max;
  * models: Seasonal Naive (previous week same hour), Ridge, HistGBDT
    (168 -> 24 windows, one HGB per horizon).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402

import data as D  # noqa: E402

rows = []
for ds in sorted(p.name for p in D.DATA6.iterdir() if p.is_dir()):
    y = pd.read_csv(D.DATA6 / ds / "hourly_total.csv")["energy_kwh"].astype(float).to_numpy()
    n = len(y)
    start = int(n * 0.80)
    start -= start % 24
    mu, sd = y[:start].mean(), y[:start].std() or 1.0
    z = (y - mu) / sd
    fit_days = np.arange(7, start // 24)
    test_starts = np.arange(start, n - 24 + 1, 24)
    Xf = np.stack([z[d * 24 - 168:d * 24] for d in fit_days])
    Yf = np.stack([z[d * 24:(d + 1) * 24] for d in fit_days])
    Xt = np.stack([z[i - 168:i] for i in test_starts])
    act = np.stack([y[i:i + 24] for i in test_starts])

    sn = np.stack([y[i - 168:i - 144] for i in test_starts])
    rows.append({"dataset": ds, "model": "Seasonal Naive", "windows": len(test_starts),
                 "peak_underestimation_percent": float((sn.max(1) < act.max(1)).mean() * 100)})

    r = Ridge(alpha=1.0).fit(Xf, Yf)
    pr = r.predict(Xt) * sd + mu
    rows.append({"dataset": ds, "model": "Ridge", "windows": len(test_starts),
                 "peak_underestimation_percent": float((pr.max(1) < act.max(1)).mean() * 100)})

    pg = np.empty((len(Xt), 24))
    for h in range(24):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          max_leaf_nodes=31, random_state=0)
        m.fit(Xf, Yf[:, h])
        pg[:, h] = m.predict(Xt)
    pg = pg * sd + mu
    rows.append({"dataset": ds, "model": "HistGradientBoosting", "windows": len(test_starts),
                 "peak_underestimation_percent": float((pg.max(1) < act.max(1)).mean() * 100)})
    print(" ", ds, "done")

df = pd.DataFrame(rows)
D.save_csv(df, "data6_local_results.csv")
sm = df.groupby("model", as_index=False)["peak_underestimation_percent"].mean().round(2)
D.save_csv(sm, "data6_local_summary.csv")
print("09 data6 OK")
print(sm.to_string(index=False))
