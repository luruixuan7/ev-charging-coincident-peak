# Released TOU schedule: source, applicability and verification

The analysis uses the four-period, three-block schedule encoded in the
released energy-charge field. It is **not** a separately downloaded external
tariff table. The release does not distribute a machine-readable tariff
file, so the compact period/multiplier table is encoded in
`scripts/analysis/24_official_tou_schedule.py`; Supplementary Table S5 reports
the same periods, multipliers and applicability.

## Source and effective boundaries

- Source: the release's energy-charge field (`电费`), which is separate from the
  market-set charging-service fee (`服务费`).
- Effective boundaries: four transitions observed in the release,
  2025-10-01, 2025-12-01, 2026-02-01 and 2026-07-01.
- Applicability: the base rule is used for the 46-station station-hour
  regression sample over 2025-09-01 to 2026-08-31; the cluster-day analyses use
  all 53 stations with any recorded order.
- Base schedule used: high 1.740 / 1.843, valley 0.382, flat 1.000. The
  Capacity-specific and holiday-specific provisions are not applied
  because the required station metadata are not in the release.
- Validation: median observed energy charges across the four transitions are
  0.298--0.355 CNY/kWh in valley hours, 0.614--0.674 in flat hours and
  1.038--1.108 in high-price hours (Table S3), which validates the period
  ordering.

## Design

The station-hour design is a schedule-based exposure regression with
station-by-hour and station-by-date fixed effects and date-clustered standard
errors. It is not an instrumental-variable two-stage design. The identifying
variation is the differential schedule exposure across hours; common
station-date shocks are absorbed. The July transition has a pre-period lead
p-value of 0.805, but the design cannot rule out hour-specific seasonality at
a seasonal boundary.

## Note for reproduction

`results/reproduced/released_cluster_ancillary.csv` and
`released_cluster_peak_circular.csv` hold the fixed-window high-price shares and
circular peak-hour summaries reported in Supplementary Table S4. The main
Table 10 reports only log peak and coincidence-index changes; the current
high-price window changes at the transition and is not a migration measure.
