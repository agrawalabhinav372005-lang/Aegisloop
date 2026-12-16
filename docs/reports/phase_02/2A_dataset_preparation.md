# Phase 2A — Chronological dataset preparation

## Scientific audit revision

The stratified configuration selected **MT_313, MT_306, MT_161 and MT_131** from the same 158 eligible expert-fit profiles. Eligibility still requires at least 95% non-DST fit coverage, activation within 30 days, population standard deviation of at least 0.001 kW, coefficient of variation of at least 0.001, and a defined lag-24 correlation with at least 48 pairs.

Clients with a post-activation zero fraction of at least 0.10 are intermittent regardless of lag-24. For the other clients, lag-24 of at least 0.95 is strong, at least 0.90 and below 0.95 is moderate, and below 0.90 is weak. Seasonal groups sort by lag-24 then client ID. The intermittent group sorts by zero fraction then client ID. Each group contributes its lower median. Any empty group stops preparation and reports the eligible population of every stratum.

| Stratum | Client | Eligible population | Chosen rank | Mean kW | Std. dev. kW | CV | Lag-24 | Zero fraction | Activation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Strong | MT_313 | 70 | 35 | 248.794 | 81.713 | 0.328437 | 0.960315 | 0.000000 | 2011-01-01 00:15 |
| Moderate | MT_306 | 77 | 39 | 89.438 | 31.699 | 0.354418 | 0.938110 | 0.000000 | 2011-01-01 00:15 |
| Weak | MT_161 | 9 | 5 | 2,064.077 | 225.333 | 0.109169 | 0.699481 | 0.000000 | 2011-01-01 00:15 |
| Intermittent | MT_131 | 2 | 1 | 100.005 | 128.626 | 1.286187 | 0.540672 | 0.461015 | 2011-01-01 00:15 |

Each client had 12,197 valid expert-fit hours out of 12,197 non-DST labels and 12,101 lag-24 pairs. The intermittent stratum contained only two eligible clients, so the selected series represents a narrow part of the eligible population.

### Pairwise correlation on expert fit

Pearson correlation measures same-hour linear association. For each pair the calculation used the 12,197 expert-fit hour labels valid for both clients. These correlations are descriptive and were computed from the selected cohorts.

| Stratified pair | Pearson r | Original rank-quartile pair | Pearson r |
| --- | ---: | --- | ---: |
| MT_313 / MT_306 | 0.910186 | MT_238 / MT_251 | 0.847544 |
| MT_313 / MT_161 | 0.001719 | MT_238 / MT_215 | 0.857108 |
| MT_313 / MT_131 | -0.324569 | MT_238 / MT_208 | 0.810382 |
| MT_306 / MT_161 | -0.010035 | MT_251 / MT_215 | 0.841038 |
| MT_306 / MT_131 | -0.265609 | MT_251 / MT_208 | 0.809868 |
| MT_161 / MT_131 | 0.024754 | MT_215 / MT_208 | 0.912222 |

The original cohort's lag-24 autocorrelation ranged from 0.9240 to 0.9668 and all four clients had zero post-activation zero fraction. The stratified cohort spans 0.5407 to 0.9603, with a 46.1% zero fraction for MT_131. Five of its six pairwise correlations have magnitude below 0.325. The strong and moderate representatives still move together closely at r = 0.9102.

### Published output and activation handoff

The stratified run published `data/processed/uci-321-phase2a-cd11e4fcbe9fe89d6042/` in 138.00 seconds. The CSV has 119,216 client-hour rows, with 118,516 valid and 700 unavailable due to the same DST mask. The per-block counts match the original quality table below. The stratified CSV SHA-256 is `b1d270bf7c2ff3e0066523e80b752fb4b39e47376abc17f40313b113d69ed736`. `selected_clients.json` stores both correlation tables and all selected profile statistics.

`activation_state.json` records one timestamp or null per selected client in selection order, as observed through 2014-05-26 20:00. The first final-test hour ends at 21:00. The explicit final-test loader checks client order, array length, cutoff and activation timestamps when given this artifact. The synthetic handoff test confirms that an already active client's zero remains valid and an inactive client's zero stays unavailable until the first positive reading. Normal preparation performs only byte-level integrity and structural checks over final-test rows. The CLI fixture fails the test if a final-test token reaches numeric parsing.

~~~powershell
& .\.venv\Scripts\python.exe -m aegisloop data prepare --config configs/base.yaml
& .\.venv\Scripts\python.exe -m aegisloop data prepare --config configs/phase2a_rank_quartile.yaml
& .\.venv\Scripts\python.exe -m pytest
~~~

The focused suite passed **35 tests in 3.90 seconds** and the full suite passed **69 tests in 48.96 seconds** on Python 3.12.10 and pytest 9.2.0. Tests cover threshold boundaries, exclusive strata, empty strata, deterministic ties, corruption detection for prepared files, and invariance of fitting profiles, selections and correlations under post-fit value changes. Transcripts are under `runs/phase2a-audit/`. The revision changes `src/aegisloop/preprocessing.py`, `src/aegisloop/config.py`, `configs/base.yaml`, `configs/phase2a_rank_quartile.yaml`, the preparation tests and research documentation.

The archived configuration published `data/processed/uci-321-phase2a-a5beb0733790ac701cc8/` in 119.27 seconds. Its development CSV matches the original artifact byte-for-byte. The original, stratified and archived runs have identical split manifests. All three artifact inventories passed fingerprint verification. See `compare-artifacts.txt` in the transcript directory.

## Original Phase 2A results

The original rank-quartile run selected **MT_238, MT_251, MT_215, and MT_208** from 158 eligible clients. Its development CSV contains **119,216 client-hour rows**, of which 118,516 are valid. The 700 unavailable rows are planned clock-change exclusions. Source verification reused the Phase 2.1 manifest and pinned SHA-256 fingerprints.

## Observed source schema

The verified file contains 140,256 data rows, plus a header, and 371 fields per row. The first field has a blank heading and contains the timestamp. The remaining unique headers are MT_001 through MT_370. The parser uses semicolon delimiters, CSV quoting, and decimal commas. Labels run from 2011-01-01 00:15:00 to 2015-01-01 00:00:00 and are strictly increasing, unique, and aligned to quarter hours. The structural scan found zero missing quarter-hour labels. Duplicate, out-of-order, unaligned, or wrong-width rows fail validation. For an aligned source with a gap, the nominal label stays on the grid and its hour gets a missing-quarter flag.

UCI describes power readings in kW for each quarter-hour and timestamp labels in Portuguese local time. We use a naive nominal clock grid with 24 labels per day. The first and last labels support interpreting each quarter-hour as ending at its timestamp. UCI's public description does not explicitly resolve interval start versus end for every label, so this remains a documented convention. [UCI dataset documentation](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014)

## Exact chronological boundaries

These are half-open intervals over **hour-ending** labels. The start label belongs to its block and the end label belongs to the next block. The full grid has 35,064 hourly labels. Outer cuts use the floor of cumulative percentages 50, 60, 75, and 85. Inside expert development, the first 17,532 labels, the cuts use the floor of 70% and 85% of that block. Cleaning never changes these boundaries.

| Block | First label, included | End label, excluded | Grid hours |
| --- | --- | --- | ---: |
| Expert fit | 2011-01-01 01:00 | 2012-05-26 09:00 | 12,272 |
| Expert hyperparameter validation | 2012-05-26 09:00 | 2012-09-12 23:00 | 2,630 |
| Expert probabilistic calibration | 2012-09-12 23:00 | 2012-12-31 13:00 | 2,630 |
| Gate development | 2012-12-31 13:00 | 2013-05-26 15:00 | 3,506 |
| Controller training | 2013-05-26 15:00 | 2013-12-31 19:00 | 5,260 |
| Policy validation | 2013-12-31 19:00 | 2014-05-26 21:00 | 3,506 |
| Final test | 2014-05-26 21:00 | 2015-01-01 01:00 | 5,260 |

The last nominal hour ends at 2015-01-01 00:00. The exclusive end one hour later is a boundary marker. Preparation reads final-test rows only as bytes for integrity and structural checks. It never decodes their measurement tokens or exports their values. The separate Python entry point `load_final_hours` requires the frozen final block, selected clients, development activation state, and explicit `allow_final_test=True`. The preparation command does not call this path.

## Cleaning and hourly power

- For an hour ending at `H`, use quarter-hour labels `H−45 min`, `H−30 min`, `H−15 min`, and `H`. All four must exist and be valid. Each reading covers equal time, so their sum divided by four gives average power in kW. For example, 100, 120, 110, and 130 kW average to **115 kW**.
- UCI describes a zero-filled March clock-change interval and a combined October interval. Mask the entire last Sunday of March and October. Include both the 00:00 label at its start and the 00:00 label of the following day. Under the end-label convention, the latter includes three quarter hours from the affected evening. The former adds a conservative boundary exclusion in case midnight ownership is ambiguous. Together these are 25 masked labels per transition. [UCI anomaly description](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [Portuguese clock rules](https://oal.ul.pt/documentos/2013/12/hora-legal-2014.pdf/)
- The first usable positive quarter-hour is the operational activation proxy. A valid zero before that observation makes its hour unavailable. Positive readings on masked clock-change days cannot trigger activation. Once active, the client can have valid zeros. The proxy cannot distinguish genuine zeros from inactivity before the first positive observation.
- Blank, malformed, negative, and non-finite measurements receive distinct reason codes. A missing quarter or any invalid reading makes the hourly demand unavailable. Retain the label, leave demand blank, and record the reasons. Multiple quality reasons may apply to one hour. DST takes precedence because masked readings are skipped. Downstream consumers should honor `is_valid` and keep gaps on the time grid.

## Original eligibility and rank-quartile selection

All 370 profiles use only the first 12,272 expert-fit hour labels. Minimum coverage is 95% after excluding 75 planned DST labels from the denominator. Activation must occur within 30 days of the fit block's first represented interval start. Minimum population standard deviation is 0.001 kW, minimum coefficient of variation is 0.001, and the lag-24 estimate requires at least 48 valid pairs. A client with undefined lag-24 correlation is ineligible. These thresholds are in the `preparation` section of `configs/base.yaml`.

Coverage counts the valid hours as a fraction of the non-DST labels. Missing or invalid fraction is one minus coverage. The post-activation zero fraction counts zero-demand hours among valid hours. The mean gives the usual hourly level. Population standard deviation measures how far valid hours typically vary from that mean. Dividing it by the mean gives the coefficient of variation so clients with different power levels can be compared. Lag-24 Pearson correlation measures linear similarity between valid values exactly 24 nominal grid positions apart. Any pair missing either value is skipped. The procedure retains the original positions across gaps.

The eligible clients were sorted by increasing lag-24 correlation, breaking ties by ascending ID. Rank ranges were formed by flooring cumulative quartile cuts. The lower median rank from each range was selected. The choice uses no random seed. Fewer than four eligible clients causes preparation to fail.

| Quartile | Rank range | Picked rank | Client | Valid fit hours | Mean kW | Std. dev. kW | CV | Lag-24 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 1–39 | 20 | MT_238 | 12,197 | 426.337 | 107.520 | 0.252194 | 0.924029 |
| 2 | 40–79 | 59 | MT_251 | 12,197 | 80.295 | 22.323 | 0.278016 | 0.940543 |
| 3 | 80–118 | 99 | MT_215 | 12,197 | 428.445 | 130.326 | 0.304183 | 0.953737 |
| 4 | 119–158 | 138 | MT_208 | 12,197 | 7,115.436 | 2,367.298 | 0.332699 | 0.966765 |

All four activated at 2011-01-01 00:15 and each had 12,101 valid lag-24 pairs, 100% non-DST fit coverage, zero missing or invalid fraction on that denominator, and zero post-activation zero fraction within valid fit hours.

## Original development quality

Counts were identical for each selected client. Every unavailable hour below carries the `dst_exclusion` reason. The report describes only development quality.

| Block | Valid per client | Invalid per client | Valid across 4 | Invalid across 4 |
| --- | ---: | ---: | ---: | ---: |
| Expert fit | 12,197 | 75 | 48,788 | 300 |
| Expert validation | 2,630 | 0 | 10,520 | 0 |
| Expert calibration | 2,605 | 25 | 10,420 | 100 |
| Gate development | 3,481 | 25 | 13,924 | 100 |
| Controller training | 5,235 | 25 | 20,940 | 100 |
| Policy validation | 3,481 | 25 | 13,924 | 100 |

## Original artifacts and reproduction

~~~powershell
& .\.venv\Scripts\python.exe -m pytest tests/unit/test_preprocessing.py tests/integration/test_prepare_cli.py
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\python.exe -m aegisloop data prepare --config configs/phase2a_rank_quartile.yaml
~~~

The original source run took **29.39 seconds** between its start and success events. The prepare manifest measured 29.18 seconds through quality reporting before final publication. Python 3.12.10 and NumPy 2.5.5 ran on Windows. The working-set probe measured only the virtual environment launcher, so peak memory for the actual worker is unavailable. Preparation retains timestamps and file offsets plus fitting-block hourly arrays, and streams raw readings one row at a time. The raw measurement matrix is never loaded in full.

Output directory `data/processed/uci-321-phase2a-056ded0d363f1df6e90f/` is Git-ignored. It contains `development_hourly.csv` with timestamp, client ID, demand, validity, reasons and partition, plus `client_profiles.csv`, `selected_clients.json`, `splits.json`, `preprocessing.json` and `data_quality.json`. `artifact_fingerprints.json` records SHA-256 and size for each of those files. The recorded SHA-256 for `development_hourly.csv` is `b6c4f9f51f4ce31da34224c3ddd313a70b3898f1a84ee6b12e4277c38fbd77f2`. The directory key depends on the preparation version, settings and source fingerprints. A rerun validates published digests before reusing them. The runtime field in the quality report can vary across clean builds.

Implementation files are `src/aegisloop/preprocessing.py`, `src/aegisloop/cli.py`, `src/aegisloop/config.py` and `configs/base.yaml`. Test files are `tests/unit/test_preprocessing.py` and `tests/integration/test_prepare_cli.py`. CLI and scientific decisions are recorded in the project documentation. Command transcripts are under `runs/phase2a-verification/`.

## Original test and reuse results

The final focused suite passed **11 tests in 3.47 seconds**. The full suite passed **66 tests in 19.46 seconds** under pytest 9.2.0. The adversarial fixture replaces every post-fit measurement with an invalid sentinel and checks that the fitting profiles, client eligibility, selections and split boundaries match exactly. The CLI integration test checks that the final-test sentinel never reaches numeric parsing, that the development artifact stops at the holdout boundary, and that tampering prevents reuse. An earlier integration fixture provided 46 lag-24 pairs and correctly failed the 48-pair threshold. The final fixture spans more hours and keeps the same threshold.

The real rerun `data-prepare-20261216T185636Z-efd9c6482fdc41fc87e0c88f8936f805` verified and reused the existing directory in about 1.16 seconds. Its output is in `reuse.txt`. The final test transcripts are `targeted-final.txt` and `pytest-final.txt`.
