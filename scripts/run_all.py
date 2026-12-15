# -*- coding: utf-8 -*-
"""Run the local reproduction pipeline in order (CPU only).

Requires the frozen artifact results/reproduced/forecasts_trained.npz for the
split-conformal part of 06; everything else is self-contained. Audit scripts are intentionally not included; see
scripts/audit/.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "analysis/01_data_audit.py",
    "analysis/02_common_factor.py",
    "analysis/03_coincident_peak.py",
    "analysis/04_capacity_benchmark.py",
    "analysis/06_conformal_calibration.py",
    "analysis/07_load_shifting.py",
    "analysis/08_jiaxing_external.py",
    "analysis/09_data6_single_series.py",
    "analysis/10_tou_response.py",
    "analysis/11_station_heterogeneity.py",
    "analysis/12_utilisation_comovement.py",
    "analysis/13_activity_intensity.py",
    "analysis/14_sync_adaptive_conformal.py",
    "analysis/17_twosided_interval_diagnostics.py",
]

for s in SCRIPTS:
    t0 = time.time()
    print(f"\n===== {s} =====", flush=True)
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{s} failed with exit {r.returncode}")
    print(f"----- {s} OK in {time.time() - t0:.0f}s -----", flush=True)
print("\nAll local analyses finished.")

