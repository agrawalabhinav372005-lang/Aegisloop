# Phase 2B.2 model-ready development dataset

I standardized the input histories and targets of 116,980 one-hour forecasting samples from the verified stratified Phase 2B.1 cohort. Each of the four client archives contains 29,245 samples in chronological order. All calculations used local development artifacts. The final-test holdout stayed sealed.

## Fitting population

I used the hourly table because sliding windows repeat most hours up to 48 times and underrepresent observations near gaps. Every valid expert-fit hour, including genuine zero demand, contributed once per client. Each fit used 12,197 distinct hours from 2011-01-01 01:00 through 2012-05-26 08:00 inclusive on the nominal Portuguese local hour-ending grid. The hourly CSV SHA-256 was `b1d270bf7c2ff3e0066523e80b752fb4b39e47376abc17f40313b113d69ed736`.

| Client | Training mean (kW) | Population SD (kW) |
| --- | ---: | ---: |
| MT_313 | 248.7936549362 | 81.7131584700 |
| MT_306 | 89.4384539412 | 31.6985623534 |
| MT_161 | 2064.0766754019 | 225.3334223701 |
| MT_131 | 100.0053804214 | 128.6256464126 |

For client mean m and population SD s, both the history and the target use z = (y - m) / s. Point predictions and Gaussian means return to kW as m + s z. Gaussian SD uses s times the normalized SD. Gaussian variance uses s squared times the normalized variance and has units of kW squared. A fit stops when s is at or below 1e-12 times max(1 kW, |m|). The manifest retains full-precision scaler parameters.

## Dimensions and representation

The following dimensions apply individually to each of the four clients. Both versions of X and y have the listed shapes. Each timestamp vector has shape (N,).

| Target partition | X | y | Gate features |
| --- | --- | --- | --- |
| expert_fit | (12005, 48) | (12005,) | (12005, 7) |
| expert_validation | (2630, 48) | (2630,) | (2630, 7) |
| expert_calibration | (2557, 48) | (2557,) | (2557, 7) |
| gate_development | (3433, 48) | (3433,) | (3433, 7) |
| controller_training | (5187, 48) | (5187,) | (5187, 7) |
| policy_validation | (3433, 48) | (3433,) | (3433, 7) |

Each archive contains float64 raw kW, float32 normalized X and y, float32 gate features, and second-resolution origin and target timestamps. Normalization and feature calculations use float64 before serialization. The manifest records target-time split bounds and half-open row offsets per client. Histories retain the original 48 completed observations in oldest-first order, including available hours from earlier partitions.

## Feature schema and worked example

The seven columns summarize one normalized historical window. In order they are the mean, population SD, least-squares slope against hours 0 through 47, lag-1 Pearson correlation (47 pairs), lag-24 Pearson correlation (24 pairs), latest minus previous value, and last-six population SD divided by (48-hour population SD + 1e-8). Pearson correlation centers the two overlapping slices separately. A constant slice makes its correlation undefined and the stored value is zero. A constant history has zero trend, difference and variability ratio. Client identity is a lookup key only.

The first accepted MT_313 example forecasts 2011-01-03 01:00 using information through 00:00. Its physical and standardized targets are 106.766623 kW and -1.738117. The following arrays show the saved history and features rounded for display.

~~~text
X_raw [109.374185 107.744459 108.722295 101.874185  99.915254 107.092568
 106.114733 131.887223 129.602347 135.149935 131.883963 132.865059
 129.605606 133.846154 127.317471 126.01043  121.121252 127.972621
 133.191004 132.539113 127.969361 128.621252 131.883963 126.342894
 117.535854 117.85854  111.985007 108.399609 108.722295 112.962842
 212.190352 303.8103   305.77249  299.559974 335.83442  331.600391
 323.086701 330.250978 319.16558  295.961538 311.971969 302.5
 311.985007 312.310952 292.037158 282.232725 282.884615 171.926336]
y_raw 106.76662320730125
X_normalized [-1.706206 -1.72615  -1.714184 -1.79799  -1.821964 -1.734128 -1.746095
 -1.430693 -1.458655 -1.390764 -1.430733 -1.418726 -1.458615 -1.40672
 -1.486617 -1.502613 -1.562446 -1.478599 -1.414737 -1.422715 -1.478639
 -1.470662 -1.430733 -1.498544 -1.606324 -1.602375 -1.674255 -1.718133
 -1.714184 -1.662288 -0.447949  0.67329   0.697303  0.621275  1.065199
  1.013383  0.909193  0.996869  0.861207  0.577237  0.773172  0.657255
  0.773331  0.77732   0.529211  0.409225  0.417203 -0.940697]
y_normalized -1.738117
gate_features [-0.762551  1.084841  0.062245  0.953551  0.90277  -1.3579    0.540756]
~~~

## Files and verification

[Published manifest and source fingerprints](../../../runs/data-model-ready-20261216T195050Z-ea8b5854fd594026acac83284ae09ce6/results/manifest.json)

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| MT_313.npz | 1471186 | `d94287d610ba142d780e91e68fe49549c748d0ea68b1f6f86e90575ed1c21ce7` |
| MT_306.npz | 1474710 | `0f7701e243cdb6b1eabd0e5e96690952ce107e2af888c9aad8fe9189a02926d9` |
| MT_161.npz | 1389109 | `d8b23136d5f69c53ca4e94472fb67838bc2a02e041a981741efcd3fe80488261` |
| MT_131.npz | 980498 | `7edc47f628009611d9489fdd5bb200777d5ed4e847ea430fd222181657fa553c` |
| manifest.json | 6451 | `c1f5d035a8edc88547239a530d9ecc4675c39f70414091484568392617762783` |

I reloaded all 24 client-partition pairs and compared every raw history, target and timestamp with the Phase 2B.1 NPZ. The float32 normalized arrays matched independent standardization exactly. An independent feature calculation agreed for all 116,980 rows at relative tolerance 1e-6 and absolute tolerance 1e-7. Recounting valid expert-fit observations from the hourly CSV reproduced all four fitted means and SDs.

## Reproduction

From the repository root, with the preserved Phase 2A directory and Phase 2B.1 run in place, run the following in PowerShell. Each successful generation logs its new results directory. Python 3.12.10 and NumPy 2.5.5 were used. This transformation has no random draws.

~~~powershell
$windows = "runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results"
& .\.venv\Scripts\python.exe -m aegisloop data model-ready --config configs/base.yaml --windows-dir $windows
& .\.venv\Scripts\python.exe -m pytest tests/unit/test_model_ready.py tests/integration/test_model_ready_cli.py
& .\.venv\Scripts\python.exe -m pytest
~~~

~~~python
from pathlib import Path
from aegisloop.model_ready import load_partition

directory = Path("runs/data-model-ready-20261216T195050Z-ea8b5854fd594026acac83284ae09ce6/results")
batch = load_partition(directory, "MT_131", "expert_validation")
assert batch["gate_features"].shape == (2630, 7)
~~~

The implementation is in `src/aegisloop/model_ready.py`, with dispatch in `src/aegisloop/cli.py`. The focused suite passed all 5 tests in 2.04 seconds. The full suite passed all 81 tests in 55.99 seconds. The focused unit and integration tests cover known moments, Gaussian conversions, feature definitions, degenerate variance, post-fit mutations, deterministic archives and corruption detection. Local verification transcripts are under `runs/phase2b2-verification/`.

## Scientific limitations

The fitted moments describe this training period. A later demand shift can produce large normalized values. Genuine intermittent demand can produce long constant histories, for which zero correlation is a convention shared with an observed correlation of zero. The 48-hour history contains only 24 aligned daily-lag pairs. These features have different numerical ranges. Any further gate-feature scaling belongs in Phase 4 and must use only its permitted gate-training data. Model accuracy and calibration remain unmeasured.
