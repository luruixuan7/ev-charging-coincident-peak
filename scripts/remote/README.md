# Remote GPU provenance scripts

`r01_build_panel.py`, `r02_forecast_models.py` and `r04_data6_zeroshot.py`
are the provenance scripts for the frozen GPU artifacts used by the paper:

- `results/reproduced/forecasts_trained.npz`
- `results/reproduced/forecasts_zeroshot.npz`
- `results/reproduced/model_peak_underestimation.csv`
- `results/reproduced/model_peak_underestimation_by_cluster.csv`
- `results/reproduced/forecast_models_by_cluster.csv`
- `results/reproduced/forecast_protocol.json`
- `results/reproduced/data6_zeroshot_results.csv`

They are **not needed** to reproduce the local analysis pipeline: the local
`scripts/run_all.py` reads the frozen artifacts directly. Re-running these
scripts requires a CUDA GPU environment and the four-week/24-hour protocols
described in `results/RUN_MANIFEST.md`. The remote paths (`/root/ev_paper`)
are execution-environment paths, not credentials. No passwords, keys or tokens
are stored in this repository.
