# Phase 2B.1 — Expert-fit EDA and supervised windows

The revised Phase 2A cohort produced **116,980 development windows** from 119,216 candidate target labels. The combined array dimensions are **X (116,980, 48)** and **y (116,980,)**. All partition labels came from the existing Phase 2A manifest. The first accepted target is 2011-01-03 01:00 and the last is 2014-05-26 20:00, immediately before the first final-test target. [Dataset attribution and provenance](../../DATA_SOURCES.md)

## Expert-fit observations

All four clients have 12,197 valid expert-fit hours and 75 unavailable hours on the nominal Portuguese local hour-ending grid. Valid zeros enter every applicable statistic. SD is population standard deviation, CV is SD divided by mean, and skewness is the third standardized central moment. The percentiles use linear interpolation between ordered **valid** readings. The underlying time series retains its gaps.

| Client | Mean kW | Median kW | SD kW | CV | Valid zeros | Zero fraction | Skewness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MT_313 | 248.794 | 271.444 | 81.713 | 0.328 | 0 | 0.000 | -0.415 |
| MT_306 | 89.438 | 98.013 | 31.699 | 0.354 | 0 | 0.000 | -0.282 |
| MT_161 | 2,064.077 | 2,084.105 | 225.333 | 0.109 | 0 | 0.000 | -0.719 |
| MT_131 | 100.005 | 31.250 | 128.626 | 1.286 | 5,623 | 0.461 | 0.946 |

| Client | P05 kW | P25 kW | P75 kW | P95 kW | Lag 1 | Lag 24 | Lag 48 | Lag 168 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MT_313 | 112.311 | 170.994 | 314.586 | 355.825 | 0.923 | 0.960 | 0.950 | 0.955 |
| MT_306 | 37.257 | 58.071 | 113.343 | 130.963 | 0.921 | 0.938 | 0.911 | 0.904 |
| MT_161 | 1,669.753 | 1,929.784 | 2,224.537 | 2,391.975 | 0.874 | 0.699 | 0.591 | 0.773 |
| MT_131 | 0.000 | 0.000 | 247.396 | 356.771 | 0.888 | 0.541 | 0.232 | 0.754 |

Each lag correlation pairs measurements at exact nominal-hour offsets from 1 to 168 and drops a pair when either value is unavailable. Calendar means use the hour and weekday of the hour-ending label. Representative weeks begin on Monday. The rule maximizes valid samples within the 168-hour week, then chooses the weekly mean closest to the overall fitting mean, breaking ties by earliest date. The example weeks illustrate each client and the full-period panels show how the series changes outside them.

Trailing variability uses the current observation and the previous 23 or 167 hourly observations. It is defined only for complete valid windows. Full-period traces and trailing curves break at unavailable points. Histograms include the mass at zero and label its exact count. The heatmap uses same-hour Pearson correlations over shared valid expert-fit labels.

| Client | Full period, seven days and variability | Histogram, calendar means and lags |
| --- | --- | --- |
| MT_313 | [Time series](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_313_series.png) | [Profiles](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_313_profiles.png) |
| MT_306 | [Time series](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_306_series.png) | [Profiles](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_306_profiles.png) |
| MT_161 | [Time series](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_161_series.png) | [Profiles](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_161_profiles.png) |
| MT_131 | [Time series](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_131_series.png) | [Profiles](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/MT_131_profiles.png) |

[Aligned client heatmap](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/client_correlation.png)

MT_313 and MT_306 show pronounced daily recurrence and correlate at r = 0.910 at the same hours. MT_161 has weaker daily recurrence, sharp dips, and changes in variability over the fit period. MT_131 combines frequent genuine zeros, a right tail, and stronger weekly than daily recurrence. A 48-hour input cannot directly include last week's matching hour. Capturing transitions between zero and positive demand, peak demand, and changing variability will be useful checks in later forecast evaluations.

## From an hourly series to supervised data

For one client, slide a lookback window one hour at a time. At target hour `t`, place demand from `t−48` through `t−1` in the input vector in that order. Its label is demand at `t` and its forecast origin is `t−1`. A two-hour illustration with readings 10, 20, 30, and 40 kW produces input `[10, 20]` with target 30 and then input `[20, 30]` with target 40. The same construction yields 48 inputs per row here.

Every candidate is assigned by target time. Inputs can precede its partition boundary because they are available at the forecast origin. For example, the first accepted validation target can use the end of expert fit. Samples contain one client's history, retain raw kW and are stored in chronological target order with client ID breaking ties. For a longer configured horizon, the history ends that many hours before the target. Exact timestamp continuity is required through the target, and measurement validity is required for the inputs and target.

The accounting assigns each candidate one outcome. An unavailable target takes precedence, followed by insufficient leading history and then invalid history. Invalid history includes an unavailable input or a timestamp discontinuity. A missing or excluded hour can thus remove its own target and later otherwise-valid targets whose histories include it. The default input is the verified development CSV. The loader rejects any record labeled final test or at or beyond the recorded holdout boundary before parsing its demand.

## Actual array dimensions and accounting

The underlying quality masks are identical across the four clients for this run. **Each row below applies separately to MT_313, MT_306, MT_161, and MT_131**. The count CSV expands this into all 24 client-partition rows.

| Target partition | Candidates | Invalid target | Invalid history | Insufficient history | Accepted | X shape | y shape |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Expert fit | 12,272 | 75 | 144 | 48 | 12,005 | (12,005, 48) | (12,005,) |
| Expert validation | 2,630 | 0 | 0 | 0 | 2,630 | (2,630, 48) | (2,630,) |
| Expert calibration | 2,630 | 25 | 48 | 0 | 2,557 | (2,557, 48) | (2,557,) |
| Gate development | 3,506 | 25 | 48 | 0 | 3,433 | (3,433, 48) | (3,433,) |
| Controller training | 5,260 | 25 | 48 | 0 | 5,187 | (5,187, 48) | (5,187,) |
| Policy validation | 3,506 | 25 | 48 | 0 | 3,433 | (3,433, 48) | (3,433,) |
| **Per client** | **29,804** | **175** | **336** | **48** | **29,245** | **(29,245, 48)** | **(29,245,)** |
| **All four** | **119,216** | **700** | **1,344** | **192** | **116,980** | **(116,980, 48)** | **(116,980,)** |

## Reproduction and checks

~~~powershell
& .\.venv\Scripts\python.exe -m aegisloop data windows --config configs/base.yaml --prepared-dir data/processed/uci-321-phase2a-cd11e4fcbe9fe89d6042
& .\.venv\Scripts\python.exe -m pytest
~~~

The real run took 9.66 seconds with Python 3.12.10, NumPy 2.5.5, and Matplotlib 3.11.2 on Windows. It uses no random sampling. The focused suite passed **7 tests in 2.26 seconds** and the full suite passed **76 tests in 21.05 seconds**. An independent array check matched every saved target and all 48 lag values per sample against the Phase 2A source, confirmed the recorded target partitions and hourly alignment, and verified the output fingerprints. Command transcripts are in `runs/phase2b1-verification/`.

[Run manifest](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/manifest.json) · [Window counts](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/window_counts.csv) · [Windows NPZ](../../../runs/data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb/results/windows.npz)

The compressed NPZ is 1,767,058 bytes. It stores `X` and `y` as float64 and metadata as fixed-width strings and second-resolution nominal timestamps. The same directory contains the nine PNG figures and five EDA CSV tables, including captions. `manifest.json` records shapes, input and output SHA-256 fingerprints, and package versions. Implementation lives in `src/aegisloop/windows.py` and `src/aegisloop/eda.py`, with the entry point in `src/aegisloop/cli.py`. Tests live in `tests/unit/test_windows.py` and `tests/integration/test_windows_cli.py`.
