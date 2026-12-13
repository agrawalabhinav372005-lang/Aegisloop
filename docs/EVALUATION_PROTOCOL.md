# Evaluation protocol

This protocol governs later forecasting and controller phases. Phase 1 checks research infrastructure using seeded CPU draws.

1. Sort by timestamp and reserve chronological partitions for model fitting, controller development, policy selection, and final testing. Fit scalers on the training partition. Keep the final test set out of policy design and tuning.
2. At time \(t\), use observations through \(t\) to issue and save the one-hour-ahead mixture forecast for \(t+1\). Once the target arrives, score the saved forecast and record the completed observation. At a scheduled decision point, any adaptation affects forecasts issued after the decision.
3. Fork each eligible counterfactual from identical state, including relevant optimizer state, random state, history, and remaining budget. Apply each feasible action and compare the next 24 observations by default. Skip decision points whose label horizon would cross the permitted chronological partition boundary.
4. Compare learned, fixed, scheduled, and error-triggered policies on the same observations with the same budget caps. Report realized update counts and optimization steps alongside forecast scores. Establish budget accounting and the definition of a harmful update before evaluating the final test set.
5. Report exact Gaussian-mixture CRPS as the primary metric. Also report MAE, RMSE, mixture NLL, interval coverage and width, update cost, and harmful-update rates. Preserve issued predictions and record seeds, package versions, policy settings, and data identifiers. Record negative and failed runs.
