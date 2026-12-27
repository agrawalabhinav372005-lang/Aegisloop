# Forecasting results

## Development validation

Each method issued 1,052 forecasts for each of four clients. The 4,208 client-target pairs span 12 April to 26 May 2013. The table reports normalized CRPS. Lower values indicate better probabilistic forecasts. The macro column gives each client equal weight.

| Method | MT_313 | MT_306 | MT_161 | MT_131 | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fitted constant | 0.07758 | 0.07372 | 0.27965 | 0.18091 | **0.15297** |
| Frozen gate | 0.07940 | 0.07377 | 0.29322 | 0.17204 | 0.15461 |
| Inner constant | 0.07785 | 0.07372 | 0.28974 | 0.18092 | 0.15556 |
| Ridge | 0.07801 | 0.08761 | 0.27817 | 0.19820 | 0.16050 |
| Uniform mixture | 0.07873 | 0.07716 | 0.36864 | 0.18123 | 0.17644 |
| Persistence | 0.18177 | 0.17296 | 0.28311 | 0.23390 | 0.21793 |
| Calibrated MLP | 0.08665 | 0.07372 | 0.57031 | 0.18976 | 0.23011 |
| Seasonal naive | 0.10044 | 0.11207 | 0.62916 | 0.34715 | 0.29721 |

[Full client metrics](results/client_metrics.csv) · [Macro metrics](results/macro.csv) · [Gate weights](results/gate_health.csv)

I compared the dynamic gate with two constant mixtures. The inner constant used the same 1,667 training examples as the gate. The fitted constant also used the 714 selection examples. The gate reduced CRPS by 0.61% against the inner constant and increased it by 1.07% against the fitted constant. The gate also had a higher normalized NLL than both constants. Excluding MT_131, gate CRPS was 0.14879 against 0.14711 for the inner constant and 0.14365 for the fitted constant.

| Client | Ridge penalty | MLP scale multiplier | Fitted Ridge share | Gate architecture | Mean gate Ridge share |
| --- | ---: | ---: | ---: | --- | ---: |
| MT_313 | 100 | 1.0593 | 0.70 | Linear | 0.549 |
| MT_306 | 10 | 1.1381 | 0.00 | Nonlinear | 0.043 |
| MT_161 | 0.001 | 1.1717 | 0.98 | Nonlinear | 0.871 |
| MT_131 | 1,000 | 1.5600 | 0.44 | Nonlinear | 0.488 |

[Constant weights](results/constant_weights.csv) · [Selected gates and checkpoint fingerprints](results/gate_selection.csv)

The signed errors of the experts had correlations between 0.735 and 0.911. Their shared errors limit the benefit of combining them. On MT_306 the gate put at least 99% weight on the MLP for 262 forecasts. On MT_161, MLP CRPS rose from 0.34169 in development fit to 0.57031 in validation. This change is consistent with a shift in demand. The data alone cannot establish the cause.

### Intermittent demand

![MT_131 validation week, prediction intervals, gate weights and rolling scores](figures/MT_131_evaluation.png)

On MT_131, the gate improved on both constants. Its central 90% interval covered 91.06% of targets overall. After zero demand, only 19 of 44 positive restarts fell inside that interval. The fitted constant covered 20. This subgroup uses the realized target for retrospective analysis. The gate has no restart label at prediction time. [Conditional metrics](results/conditional_metrics.csv)

### Frozen replay

The no-update replay evaluated the gate one row at a time. All 4,208 forecasts, timestamps and scores matched the frozen reference within absolute and relative tolerances of 1e-10. The largest absolute discrepancy in per-row CRPS or NLL was 1.78 × 10⁻¹⁵. No adaptive parameters changed.

## Synthetic gate updates

The synthetic experts were fixed Gaussians with means −1 and +1 and SD 0.4. Demand followed a daily sinusoid of amplitude 0.2 around a stable level of zero or shifted between the two expert means at observation 73. Both policies started from the same gate and history. A0 waited. A1 took three Adam steps at observations 48, 72, 96 and 120. The request at 144 exhausted the budget.

| Stream | A0 CRPS | Linear A1 | Nonlinear A1 |
| --- | ---: | ---: | ---: |
| Stable | 0.38970 | 0.38998 | 0.39009 |
| Shift favoring Ridge | 0.55655 | 0.56451 | 0.56212 |
| Shift favoring MLP | 0.55655 | 0.56715 | 0.56781 |

The scores cover forecasts 49–144. A1 reduced its historical objective in 21 of 24 updates, yet every subsequent comparison favored A0. The first update after each transition used a history containing observations from both regimes. These controlled examples illustrate a risk of lagging adaptation. They provide no estimate of A1 performance on electricity demand.

[Forecast records](results/synthetic_forecasts.csv) · [Update decisions](results/synthetic_decisions.csv) · [Summary](results/synthetic_summary.csv) · [File origins and SHA-256](results/sources.csv)
