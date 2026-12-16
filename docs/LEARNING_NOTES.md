# Learning notes

## Phase 2B.1

For readings of 10, 20, 30 and 40 kW, a two-hour lookback turns the first two values into inputs for target 30 kW. The next example uses 20 and 30 to predict 40 kW. The forecast origin is the hour ending at the last input. The target timestamp assigns the example to its partition.

Review questions include why a validation window may use earlier fitting observations, why a missing hourly label cannot be skipped when building a window, and why a valid zero carries different information from an unavailable reading. [Observed examples and diagnostics](reports/phase_02/2B_1_windows_and_eda.md)

## Phase 2A

The audit revision samples one client per stratum. The lower median is the earlier of the two middle entries for an even-sized group. For the pairwise comparison, first intersect the valid hourly labels of the two clients, then compute Pearson correlation on the matched values. Lag-24 autocorrelation measures daily recurrence within a client, while pairwise correlation measures same-hour movement between clients.

Review questions include why intermittency is assigned first, why a small stratum limits generalization, and how an activation timestamp carried from development determines whether a zero at the start of final test is valid. [Audit results and reproducible configuration](reports/phase_02/2A_dataset_preparation.md)

An hour ending at 01:00 uses 00:15, 00:30, 00:45, and 01:00. For values of 100, 120, 110 and 130 kW, the mean is 115 kW. A missing quarter leaves the hourly label in place and the demand unavailable. Keeping the gap preserves the meaning of a 24-hour lag.

Review questions include why client profiles stop at expert fit, why the same clock time on consecutive nominal days is 24 grid positions apart, and why a clock-change mask includes the following midnight. [Examples, implementation and test evidence](reports/phase_02/2A_dataset_preparation.md)

## Phase 2.1

The audit fixtures corrupt the bytes inside otherwise readable ZIP containers. LZMA raises a codec exception and BZIP2 raises an `OSError` without a system error number. The acquisition command reports each as an invalid ZIP and records a `data_failed` event. A retriable HTTP 503 with missing headers uses the same bounded backoff as a response without `Retry-After`.

Review questions for the audit fixes include why the socket timeout applies to blocking operations, how to tell from the event log whether a ZIP was rejected, and how many retries remain after a retriable response. [Verification evidence](reports/phase_02/2_1_data_acquisition.md)

SHA-256 maps an ordered sequence of bytes to a fixed-length fingerprint. Updating the hash one block at a time gives the same result as hashing all the bytes at once and uses bounded memory. ZIP CRC checks detect damaged members during decompression. The recorded SHA-256 values also let a later researcher check that both files match the project copy.

Review questions: Why can two ZIP files unpack to identical text but have different fingerprints? What does a successful offline verification establish about the bytes? Which claims in the manifest come from UCI and which come from local inspection? [Commands, results and limitations](reports/phase_02/2_1_data_acquisition.md)

## Phase 1

An editable install makes the code in `src/aegisloop/` importable and creates the `aegisloop` command. When running `aegisloop smoke --config configs/smoke.yaml`, Python reads the YAML overrides, fills in the defaults, and checks the values before creating a run directory.

A seed is the starting state for pseudorandom draws. The check starts Python, NumPy, and CPU PyTorch with seed `7`, draws one number from each, and starts them again to confirm each sequence repeats. For example, Python returned `0.32383276483316237` in both verification runs. The two runs used distinct IDs because the ID identifies an invocation and the seed controls the draws.

Read `events.jsonl` to see what happened and `metadata.json` to see the settings and environment. A misspelled setting such as `sead` fails before a run is created, and a file used as an output directory causes an execution error. A matching smoke sample establishes repeatability for these generators in this environment. The same seed can produce different results across library versions or platforms, and separate generator objects need their own seeds.

The three future actions operate on different parts of the mixture. Waiting preserves adaptive state, gate updates change how the experts are weighted, and spread recalibration changes component scales while preserving means and weights. [Mathematics](MATHEMATICS.md) defines the mixture and forecast score. [Progress](PROGRESS.md), [Decisions](DECISIONS.md), and the [Experiment log](EXPERIMENT_LOG.md) cover implementation, rationale, reproduction, and observed results.

## Questions to be able to answer

1. Where does a setting come from if the smoke YAML leaves it out?
2. Why can two runs share a seed but use different run IDs?
3. Which artifact records the exact settings and package versions used?
4. Which forecast parameters does each of the three controller actions change?
5. Why must the forecast be saved before observing its target?
6. Why must a counterfactual label horizon end within its own data partition?

## Phase 2B.2

For MT_313, 109.374185 kW becomes -1.706206 training SDs relative to its 248.793655 kW training mean. Adding that mean restores the level of a point forecast. It would give an incorrect physical spread if applied to a Gaussian SD. The worked example follows a complete physical-unit history through standardization and feature extraction. [Phase 2B.2 report](reports/phase_02/2B_2_model_ready_dataset.md)

Why are there 12,197 fitted hours but only 12,005 accepted expert-fit windows per client? Why does a variance require squaring the scale factor? How does changing a validation target affect its own features and the features for subsequent hours?
