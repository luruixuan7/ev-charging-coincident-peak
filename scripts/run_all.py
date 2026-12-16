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
    "analysis/18_calibration_dependence.py",
    "analysis/19_tou_missing_sensitivity.py",
    "analysis/20_model_peak_metrics.py",
    "analysis/21_load_shift_boundary.py",
    "analysis/22_multi_station_proxy.py",
    "analysis/23_rank_rule_sensitivity.py",
    "analysis/24_official_tou_schedule.py",
    "analysis/25_causal_robustness.py",
    "analysis/26_cluster_ancillary.py",
]

for s in SCRIPTS:
    t0 = time.time()
    print(f"\n===== {s} =====", flush=True)
    r = subprocess.run([sys.executable, str(HERE / s)], cwd=HERE.parent)
    if r.returncode != 0:
        raise SystemExit(f"{s} failed with exit {r.returncode}")
    print(f"----- {s} OK in {time.time() - t0:.0f}s -----", flush=True)
print("\nAll local analyses finished.")

