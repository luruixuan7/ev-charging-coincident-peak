# Figures — EV Charging Coincident-Peak Study (Energy Policy)

The paper uses **five core main figures** in `figures/core/`. The detailed
diagnostic set is retained separately: supplementary figures are in
`figures/supplementary/`, and the earlier 15-figure working library remains in
the root `figures/` directory.

All figures are generated from the released aggregates and the reproduced
result files in `results/reproduced/`. Core scripts are in
`scripts/figures/core/`; detailed-library scripts are in
`scripts/figures/`.

## Core main figures

| File | Paper | Content | Main data source |
|---|---|---|---|
| `core/fig01_aggregation` | Fig. 1 | (a) weekly PC1 shares; (b) sum-of-station-peaks overstatement by cluster | `common_factor_pc1.csv`, `aggregation_premium.csv` |
| `core/fig02_price_response` | Fig. 2 | (a) hourly price/load; (b) TOU event-study paths | hourly aggregates, `tou_event_study.csv`, `tou_protocol.json` |
| `core/fig03_forecast_calibration` | Fig. 3 | (a) seven-model peak underestimation; (b) upper-tail calibration | `model_peak_underestimation.csv`, `sync_acqr_static_summary.csv`, `sync_acqr_rolling_summary.csv` |
| `core/fig04_capacity_policy` | Fig. 4 | (a) weekly-benchmark miss rate and P90 gap; (b) load-shifting heatmap | `capacity_weekly_naive_summary.csv`, `policy_counterfactual_summary.csv` |
| `core/fig05_causal_robustness` | Fig. 5 | (a) actual vs placebo transitions; (b) clean-July window sensitivity | `official_tou_transition_effects.csv`, `schedule_placebo_transitions.csv`, `schedule_window_robustness.csv` |

Core preview: `core/_preview_montage.png`.

## Supplementary figures

| File | Supplement | Content | Main data source |
|---|---|---|---|
| `supplementary/S01_data_construction` | S1 | Detailed data pipeline and privacy boundary | register constants |
| `supplementary/S02_external_validation` | S2 | External-district PC1 and representative-site holdout | `jiaxing_common_factor.csv`, `jiaxing_representative_holdout.csv` |
| `supplementary/S03_daily_coincidence` | S3 | Daily coincidence-index distributions | `annual_daily_peak_metrics.csv`, `annual_peak_bootstrap_ci.csv` |
| `supplementary/S04_seasonal_weekday` | S4 | Seasonal and weekday/weekend heterogeneity | `annual_daily_peak_metrics.csv` |
| `supplementary/S05_capacity_diversity` | S5 | Mean coincidence index vs P90 peak | `annual_peak_policy_metrics.csv`, `annual_peak_bootstrap_ci.csv` |
| `supplementary/S06_model_leave_one_detail` | S6 | Model and leave-one-cluster calibration detail | `model_peak_underestimation.csv`, `calibration_leave_one_cluster.csv` |
| `supplementary/S07_cluster_method_heatmap` | S7 | Cluster-by-method underestimation heatmap | capacity and calibration outputs |
| `supplementary/S08_actual_vs_forecast_ecdf` | S8 | Actual vs forecast daily peak distributions | `capacity_weekly_naive_daily.csv` |
| `supplementary/S09_calibration_detail` | S9 | Rolling-origin, split conformal and external-district calibration detail | calibration outputs |
| `supplementary/S10_load_shift_daily_bands` | S10 | Load-shifting daily P10–P90 bands | `policy_counterfactual_daily.csv` |
| `supplementary/S11_3d_seasonal_coincidence` | S11 | Optional 3D seasonal coincidence view | `annual_daily_peak_metrics.csv` |
| `supplementary/S12_weekly_pc1_r2_detail` | S12 | Weekly PC1 and station-level R2 detail | `common_factor_pc1.csv`, `common_factor_station_r2.csv` |

## Detailed diagnostic library (not main)

The root `figures/fig01…fig15` files and `figures/figS1…` were the earlier
15-figure working set. They remain available for reproducibility, but the
manuscript now uses the four core figures and the supplementary set above.
Scripts: `scripts/figures/fig*.py`. The root preview
`figures/_preview_montage.png` shows that detailed library.

### Detailed-library file stems

`fig01_conceptual_framework`, `fig02_data_pipeline`,
`fig03_common_temporal_demand`, `fig04_external_common_factor_holdout`,
`fig05_price_state_and_load_profiles`, `fig06_coincidence_distribution`,
`fig07_seasonal_weekday_heterogeneity`, `fig08_capacity_diversity_relationship`,
`fig09_model_underestimation`, `fig10_cluster_method_heatmap`,
`fig11_forecast_vs_actual_peaks`, `fig12_calibration_comparison`,
`fig13_capacity_benchmark`, `fig14_load_shifting_scenarios`,
`fig15_sync_adaptive_conformal`, `figS1_3d_seasonal_coincidence`.

## Notes and caveats

- All data-driven figures read `results/reproduced/*.csv` files written by the
  analysis scripts (see `results/RUN_MANIFEST.md`).
- Missing station-days are zero-energy days (the released aggregates contain
  only station-hours/days with orders). Complete panels use explicit
  `reindex(..., fill_value=0)` and assertions in `scripts/lib/data.py`.
- Core Fig. 3 uses the seven-method selection in `sync_acqr_*_summary.csv`.
  Full calibration detail is in Supplementary Fig. S9.
- The 3D view is confined to Supplementary Fig. S11 (optional). The four main
  figures remain two-dimensional for readability and for consistency with the
  mostly 2D map/bar/line style of Energy Policy papers.
- All PDFs are vector and font-embedded; heatmap cells and colorbars are
  rendered as vector objects, not embedded raster images.
- Figures use no Chinese labels (journal submission in English).

## Rebuilding

```bash
python scripts/figures/core/fig01_aggregation.py
python scripts/figures/core/fig02_price_response.py
python scripts/figures/core/fig03_forecast_calibration.py
python scripts/figures/core/fig04_capacity_policy.py
python scripts/figures/core/fig05_causal_robustness.py
python scripts/figures/core/make_preview.py
```

The supplementary set S01–S12 is a copy of the relevant detailed-library
outputs, serving the supplementary figure sequence. The detailed scripts remain
in `scripts/figures/` and produce the root library.
