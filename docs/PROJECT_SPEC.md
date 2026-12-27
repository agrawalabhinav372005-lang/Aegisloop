# AegisLoop project specification

Does a learned controller that chooses when and how to adapt improve probabilistic forecasts under distribution shift compared with fixed, scheduled, and error-triggered policies under comparable update budgets?

PRIME is the forecasting subsystem. AegisLoop is the closed loop that issues forecasts, observes outcomes, measures errors, and decides whether to adapt. The reference environment is Python 3.12, CPU-first PyTorch, and scikit-learn.

## Forecasting

- One univariate hourly series per forecast run and a one-hour-ahead target.
- The default input is the preceding 48 completed hourly observations.
- The initial experts are probabilistic Ridge autoregression and a heteroscedastic probabilistic MLP. A GRU is optional after the core experiments.
- Each expert produces a Gaussian mean and a positive scale. The gate uses compact causal regime features and softmax weights to produce a Gaussian mixture.
- Forecast intervals come from the mixture CDF. Exact Gaussian-mixture CRPS is the primary score. Secondary measures include MAE, RMSE, NLL, coverage, width, update cost, and harmful-update rates.

## Controller research plan

| Action | Behavior |
| --- | --- |
| A0 Wait | Preserve all adaptive state. |
| A1 Gate update | Optimize the gate using recent completed observations. |
| A2 Component spread recalibration | Update the component spread calibration while keeping component means and gate weights fixed. |

Both experts stay frozen during online evaluation. The default adaptation history is 32 completed observations, update work is three optimization steps, decisions occur every 24 completed observations, and a decision's counterfactual horizon is the next 24 observations. These settings are independently configurable.

The current experiments cover fixed forecasts, the frozen dynamic gate, A0 replay and synthetic A1 updates. A2 and the learned policy remain research goals. [Evaluation protocol](EVALUATION_PROTOCOL.md) · [Architecture](ARCHITECTURE.md) · [Results](RESULTS.md)
