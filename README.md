# EV Charging Coincident-Peak Analysis

Code and processed numerical data for the study
**"Coincident Peaks in Public EV Charging: Measurement, Forecast Undercoverage,
and Calibration for Capacity Risk"**.

Repository: https://github.com/luruixuan7/ev-charging-coincident-peak

## What is included

- `scripts/analysis`: the analysis pipeline (01–04, 06–14, 17–26);
- `scripts/lib/data.py`: reads the released aggregate tables, builds the
  cluster-hour and station-day panels, and applies the missing-value rules;
- `scripts/remote`: provenance scripts for the seven-model comparison and the
  public-series benchmarks (frozen forecast artifacts are in
  `results/reproduced`);
- `scripts/figures`: scripts for the five core figures;
- `results/reproduced`: result tables, JSON protocols and frozen forecast
  artifacts;
- `REPRODUCIBILITY.md`: table/figure-to-script-to-output map and commands.

The de-identified aggregate input data are **not included in this release**.
Download station_hour.csv, station_day.csv and station_metadata.csv using the unchanged manuscript link https://figshare.com/s/eb4552a43f5b1e2217fa and place them under `datasets/primary_aggregate/`. English headers are read directly. Public primary dates are shifted labels; see DATE_CONVENTION.md for the preserved weekday phase.
The scripts document the expected inputs; the repository currently supports
reproduction from the frozen forecast files and processed panels.

## Running

Requires Python 3.9 or newer with `numpy`, `pandas`, `scikit-learn`, `scipy`
and `matplotlib`. The primary price analysis uses the released regulated TOU schedule; the release separates the regulated energy charge
from the market-set charging-service fee. The July transition shows a schedule-based association with lower load in
hours with larger rate increases; cluster peak effects remain mixed. SA-ACQR
is a bounded synchronisation-aware calibration variant, not the title or lead
contribution. From the repository root:

```bash
python scripts/run_all.py
```

Results are written to `results/reproduced`.

The seven-model comparison uses frozen forecast archives
(`forecasts_trained.npz`, `forecasts_zeroshot.npz`). The remote provenance
scripts are included, but the model checkpoints themselves are external
resources: Chronos-2 (`amazon/chronos-2`, median q0.5, zero-shot) and TimesFM
2.5 (`google/timesfm-2.5-200m-pytorch`, mean, zero-shot). DLinear and PatchTST
use seeds 11/22/33 with MSE loss and early stopping; HistGradientBoosting uses
300 iterations, learning rate 0.05, 31 leaves and seed 0. The exact model
checkpoints and package versions are recorded in
`results/reproduced/forecast_protocol.json` and the remote scripts.

## Data availability

The analysis scripts and processed numerical files are available in this repository. Manuscript PDFs and rendered figures are excluded from the current code-and-data release. Figure-generation scripts are retained. The de-identified aggregate input
data are not included in the current release. The data are required to rerun
some raw-input analyses; the frozen forecast and processed panels are included
for verification of the reported results.
