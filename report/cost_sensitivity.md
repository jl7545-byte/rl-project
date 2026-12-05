# Supplement: sensitivity to wear and terminal energy values

We repriced the same 1,500 frozen base days and fixed rule trajectories
used in Figure 3. We crossed the wear proxy \(w\) at $0, $0.02 and $0.04
per kWh of throughput with the terminal energy value \(v\) at $0.10,
$0.20 and $0.30 per kWh. This is a post-hoc check around the nominal
assumptions, not a calibration to any particular household or battery.
No rules were retuned, no SARSA policies were retrained, and the oracle
was not re-optimized for the alternative accounting.

For each fixed tariff/forced-alert reserve pair, the operating-cost
saving is the raw meter bill difference (tariff minus reserve), plus
\(w\) times the throughput difference (tariff minus reserve), plus
\(v\) times the final stored energy difference (reserve minus tariff).
The initial energy is identical for the two rules and cancels. Without
an alert the rules coincide, so we multiply the forced-alert contrast
by the alert probability in the day's latent regime. All settings use
the same 10,000 whole-day bootstrap resamples as Figure 3. The 95%
intervals are pointwise. The one-cent/day band is a descriptive
threshold in the simulator, not an adoption threshold.

## Results

Savings below are in cents/day, with pointwise 95% intervals in
brackets. “Above benefit band” counts cells whose interval lies
entirely above +1 cent/day, out of 30 per accounting setting.

| \(w\) ($/kWh) | \(v\) ($/kWh) | 3.5 kWh: original alert | 3.5 kWh: gain over random alert | 4.5 kWh: original alert | Above benefit band |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.10 | 3.81 [3.23, 4.41] | 2.08 [1.77, 2.40] | 0.70 [0.47, 0.94] | 8 |
| 0.00 | 0.20 | 4.24 [3.68, 4.84] | 2.00 [1.69, 2.32] | 1.13 [0.93, 1.36] | 11 |
| 0.00 | 0.30 | 4.67 [4.12, 5.26] | 1.92 [1.61, 2.24] | 1.57 [1.37, 1.77] | 14 |
| 0.02 | 0.10 | 3.89 [3.32, 4.50] | 2.06 [1.76, 2.38] | 0.79 [0.57, 1.03] | 9 |
| **0.02** | **0.20** | **4.33 [3.77, 4.92]** | **1.98 [1.68, 2.30]** | **1.22 [1.02, 1.44]** | **12** |
| 0.02 | 0.30 | 4.76 [4.20, 5.35] | 1.90 [1.59, 2.23] | 1.65 [1.46, 1.86] | 14 |
| 0.04 | 0.10 | 3.98 [3.41, 4.58] | 2.05 [1.74, 2.36] | 0.88 [0.65, 1.11] | 9 |
| 0.04 | 0.20 | 4.41 [3.85, 5.00] | 1.97 [1.66, 2.29] | 1.31 [1.11, 1.52] | 12 |
| 0.04 | 0.30 | 4.84 [4.29, 5.43] | 1.89 [1.57, 2.21] | 1.74 [1.55, 1.95] | 15 |

- At 3.5 kWh, all five signal levels, including the random alert, clear
  the benefit band in every accounting setting. The additional savings
  from the original alert over random are positive throughout.
- At 4.5 kWh, the original signal clears the band in five of nine
  settings. It is within the band at the lowest \(w,v\), and
  inconclusive in the other three settings. The 4 kWh classification
  also varies for the least informative alerts.
- At 5–6 kWh, every interval is within the band in all nine settings.
  No tested cell has an interval entirely below −1 cent/day.

The small-capacity result persists over the tested cost assumptions,
but the transition around intermediate capacities is sensitive to
accounting. Neither result evaluates the acquisition or deployment
cost of a forecasting system, and neither is a real-world payback estimate.

Reproduce the full 270-cell output with `python -B -m src.cost_sensitivity`.
See [`results/cost_sensitivity.json`](../results/cost_sensitivity.json) for all
estimates and intervals. The nominal row matches the original grid to
floating-point precision.
