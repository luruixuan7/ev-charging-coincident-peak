# EV Charging Coincident-Peak Analysis

Analysis code, input data, and result files for the EV charging coincident-peak study.

## Contents

- `scripts/analysis`: analysis scripts
- `scripts/lib/data.py`: reads the released aggregate tables, builds cluster-hour and station-day panels, applies the missing-value convention, and checks panel completeness
- `scripts/run_all.py`: runs the analysis scripts in order
- `datasets`: de-identified aggregate input data (not included in this release)
- `results/reproduced`: result tables and data files

## Analysis scripts

All scripts below are in `scripts/analysis/`.

- `01_data_audit.py`: checks date coverage, station and cluster coverage, order and energy totals, and consistency between the hourly and daily tables.
- `02_common_factor.py`: computes weekly principal components, station-level R², pairwise weekly correlations, and the rank-one null residual-correlation test; also reports the 48-station robustness sample.
- `03_coincident_peak.py`: computes within-cluster coincidence, peak-hour agreement, diversity saving, valley-price energy share, and the aggregation premium from summing station peaks, with bootstrap confidence intervals.
- `04_capacity_benchmark.py`: weekly seasonal-naive capacity benchmark; reports the peak underprediction rate and gap distribution.
- `06_conformal_calibration.py`: compares direct quantile, EnbPI, ACI, CQR, peak-targeted CQR, and split conformal calibration, including a rolling-origin check.
- `07_load_shifting.py`: energy-conserving load shifting; computes peak reductions for different shift fractions and time offsets.
- `08_jiaxing_external.py`: Jiaxing external validation: common-factor analysis, single-station holdout tests, and peak calibration.
- `09_data6_single_series.py`: daily peak forecasting on 10 public single series using seasonal naive, Ridge, and HistGradientBoosting, with underprediction checks.
- `10_tou_response.py`: TOU dose-response design: station-hour dose, two-way fixed effects, event study, lead placebo, randomization test, and median-dose robustness.
- `11_station_heterogeneity.py`: within-cluster station heterogeneity, single-station holdout tests, and the relation between weekly correlation and coincidence.
- `12_utilisation_comovement.py`: compares station load co-movement on high- and low-utilisation days to test whether stations divert load when busy.
- `13_activity_intensity.py`: builds station-day activity intensity, active vehicle count, effective price, temporal flexibility, and valley energy share.
- `14_sync_adaptive_conformal.py`: implements SA-ACQR, one-sided adaptive conformal quantile regression with trailing 7-day synchronisation features; includes static and rolling protocols, ablations, pinball loss, and margin.
- `17_twosided_interval_diagnostics.py`: builds central two-sided intervals for peak-targeted CQR and split conformal, reporting coverage, width, WIS and, for split conformal, CRPS; this is a separate diagnostic from the one-sided calibration comparison.

## Running

Requires Python 3.9 or newer with numpy, pandas, and scikit-learn. From the repository root:

    python scripts/run_all.py

Results are written to `results/reproduced`. The de-identified aggregate
input data are not included in this release; place the released tables under
`datasets/` to reproduce the full pipeline. The analysis scripts and processed
result files are available in this repository.
