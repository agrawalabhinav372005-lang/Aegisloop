# Evaluation protocol

## Chronology

The split uses the nominal hour-ending grid before cleaning. The first half is expert development, divided into 70% fitting, 15% selection and 15% calibration. The remaining blocks occupy 10%, 15%, 10% and 15% of the full grid. Cumulative cut indices round down. Model-ready offsets count accepted targets after excluding invalid windows.

| Purpose | First hour | Exclusive end | Rows per client |
| --- | --- | --- | --- |
| Expert fit | 2011-01-01 01:00 | 2012-05-26 09:00 | 12,005 |
| Expert selection | 2012-05-26 09:00 | 2012-09-12 23:00 | 2,630 |
| Calibration | 2012-09-12 23:00 | 2012-12-31 13:00 | 2,557 |
| Gate training | 2012-12-31 13:00 | 2013-03-11 00:00 | 1,667 |
| Gate selection | 2013-03-11 00:00 | 2013-04-12 19:00 | 714 |
| Development validation | 2013-04-12 19:00 | 2013-05-26 15:00 | 1,052 |
| Controller training | 2013-05-26 15:00 | 2013-12-31 19:00 | Reserved |
| Policy validation | 2013-12-31 19:00 | 2014-05-26 21:00 | Reserved |
| Final test | 2014-05-26 21:00 | 2015-01-01 01:00 | Reserved |

The gate block contains a gap of 73 hourly targets in inner selection. Calendar plots preserve gaps. The last three blocks are outside the reported experiments. Development preparation can store controller-training and policy-validation windows locally. Final-test measurements require an explicit loader and activation state. The scoring readers stop at the development-validation boundary.

## Fitting and selection

I fit each expert on its own client's training block. Ridge uses an unpenalized intercept and an SVD solution. I select the positive penalty with the lowest normalized validation RMSE on the grid from 0.001 to 10,000 in powers of ten. Ordinary least squares is a diagnostic comparator.

The MLP uses two ReLU layers of widths 64 and 32, with Gaussian mean and scale outputs. Training minimizes Gaussian negative log likelihood (NLL). I use the earliest minimum validation CRPS for checkpoint selection. The deployed models use seed 7. The intermittent series uses a larger scale floor. [MLP settings](../configs/mlp_initial.yaml) · [Candidate screen](../configs/mlp_screen.yaml)

The calibration block fixes a residual RMS scale for Ridge, persistence and seasonal naive. For the MLP I fit one positive scale multiplier per client by Gaussian NLL. The point means remain fixed. Calibration scores measure fit on the calibration period.

For each constant mixture I search Ridge shares from 0 to 1 in increments of 0.01, minimizing mean normalized CRPS. Near-ties favor the share closest to 0.5 and then the smaller share. The inner constant uses 1,667 rows. The full constant uses all 2,381 gate fitting and selection rows.

The gate search covers linear and nonlinear networks, two learning rates, two decay values and three seeds. I select the configuration by mean inner-selection CRPS across seeds and deploy its seed-7 checkpoint without refitting. The feature scaler uses only rows [17192, 18859). The selection block is [18859, 19573). [Gate settings](../configs/gate_training.yaml)

## Matched comparison

Verify the trained gate, frozen experts, source fingerprints and issued predictions before loading development-validation targets. The authorized range is [19573, 20625) per client. The bounded reader limits decompression at the exclusive stop. Compare methods on identical origins, target timestamps and actual values.

The primary score is the arithmetic mean of the four client means of normalized CRPS. Secondary measures include NLL, point errors, coverage and width for central 50% and 90% intervals. Use the mixture CDF for interval bounds. Rolling 168-hour diagnostics have 885 full-count windows and 167 shorter initial windows per client. Full-period scores include all 1,052 targets.

Development validation has already informed analysis. It supplies development evidence. Final testing remains independent only if future policy choices exclude final-test outcomes.

## Online decisions

At each hour, save the forecast, release the matching observation, score the original prediction and complete the history. Any update affects only subsequent forecasts. The synthetic A1 protocol requires 32 completed examples and checks eligibility every 24 observations. The first eligible count is 48. Four attempts and twelve optimizer steps cap the work per branch. [Synthetic settings](../configs/online.json)

Future policy comparisons need equal budgets, matched observations and a predeclared harmful-update criterion. Counterfactual branches must start with identical history, model, optimizer, random state and remaining budget. Their label horizons must end within the authorized partition.
