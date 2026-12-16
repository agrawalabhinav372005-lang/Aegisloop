# Decisions

## Phase 2B.1 exploratory analysis and windows

Keep exploratory calculations within expert fit. Display valid zeros in the distribution and retain gaps in every time-based calculation. Report trailing population SD only where all 24 or 168 hourly observations are valid.

Use targets to assign windows to the existing partitions. Inputs from earlier partitions can be used when their timestamps precede the forecast origin or equal it. Reject missing targets first, then insufficient leading history, then gaps or unavailable observations in the input history. Store raw kW and nominal timestamps in compressed NumPy arrays so later model code can load and group samples directly. [Dimensions, accounting, and validation](reports/phase_02/2B_1_windows_and_eda.md)

## Phase 2A selection after scientific audit

Use four disjoint strata with the original expert-fit eligibility criteria. Assign intermittency first at a post-activation zero fraction of at least 0.10. Divide the remaining clients at lag-24 autocorrelations of 0.90 and 0.95. Select the lower median by the metric that defines each stratum, with client ID breaking ties. An empty stratum stops preparation. Keep rank quartiles as an archived comparison.

Persist each selected client's activation timestamp as observed through the last development hour, in the same order as the selected client manifest. This carries genuine post-activation zeros across the test boundary. Compute pairwise Pearson correlations on shared valid expert-fit labels as a descriptive check. Selection uses the stratum metrics and client IDs. [Results](reports/phase_02/2A_dataset_preparation.md)

## Phase 2A data preparation

Use nominal local hour-ending labels and preserve all grid positions. Four exact quarter-hour observations make one average-power value. Mask both midnights bounding each clock-change date to cover interval ownership uncertainty. Apply the first positive usable reading as a causal activation proxy, with genuine zeros preserved after activation.

Freeze splits from the source timestamp grid and select clients exclusively within expert fit. Use fixed eligibility thresholds and the lower median in each lag-24 rank quartile. Persist original source identity, preparation settings and output fingerprints. CSV keeps the hourly artifact portable with the existing dependencies. The [Phase 2A report](reports/phase_02/2A_dataset_preparation.md) records the observed effects, assumptions and verification.

## Phase 2.1 audit follow-up

Normalize corrupt LZMA and BZIP2 member errors at the archive reader so acquisition reports an invalid ZIP through the existing CLI and run log. A retriable HTTP error without headers uses the existing exponential backoff and attempt limit.

Further engineering suggestions are deferred beyond this checkpoint. The review handoff identified the two defects above. It did not include an itemized list of the remaining suggestions. Potential follow-ups visible in the current implementation include a whole-transfer deadline, support for HTTP-date `Retry-After` values, and recovery tooling for staging directories left by hard termination.

## Phase 2.1 raw-data identity

Pin the compressed and uncompressed SHA-256 values separately in a package resource. A repackaged ZIP can have identical text and a different archive digest. Treat any change as a different source artifact requiring review. The reference represents a measurement by this project. Source attribution and license come from UCI.

Stage acquisition on the destination volume, validate all accepted ZIP members, and publish the directory in a single rename. Each rerun checks both stored files against the reference and original manifest. Manual imports record browser origin when available and otherwise leave the actual download URL unknown. See the [checkpoint report](reports/phase_02/2_1_data_acquisition.md).

## Phase 1 foundation

| Decision | Reason | Limit or failure mode |
| --- | --- | --- |
| Use a `src` layout, setuptools, and editable installation for development. | Tests exercise the importable package and both entry points share one parser. | Run tests in the environment where the package was installed. |
| Let YAML override immutable built-in defaults. | A small profile can change just the seed or output folder. A test checks that `base.yaml` mirrors the built-in settings. | Invalid values, duplicate keys, and misspelled settings cause configuration errors. |
| Set one integer seed for three random generators and enable PyTorch deterministic algorithms by default. | The smoke check can verify that each generator repeats its own CPU draw. | New NumPy generator objects need their own explicit seed. Reproducibility can vary across versions and platforms. |
| Give each invocation an independent run ID and save JSON Lines events and JSON metadata. | Runs with identical seeds can be compared without overwriting one another. | The configured output directory must be writable. Generated run data is local and Git-ignored. |
| Reserve future CLI names with explicit errors for execution. | Help documents the planned workflow while automation gets a failure status for unavailable commands. | Phase 1 verification covers infrastructure. Forecast quality and controller behavior are future experiments. |

The smoke profile uses seed `7` and writes under `runs/smoke/`. The base profile uses seed `42` and writes under `runs/`. See [Progress](PROGRESS.md) for the file inventory and commands, [Experiment log](EXPERIMENT_LOG.md) for actual output and package versions, and [Learning notes](LEARNING_NOTES.md) for the math and review questions.

## Phase 2B.2 scale and feature conventions

I fit each client scaler on the hourly expert-fit grid so that observations adjacent to missing hours receive the same weight as observations in long uninterrupted periods. A degenerate fitted scale stops generation. A flat historical window is still a valid input. Undefined lag correlations take the value zero. The variability ratio uses a fixed 1e-8 in standardized units. Raw float64 demand remains alongside float32 model inputs for physical-unit scoring. Further feature scaling is deferred to Phase 4. [Definitions and verified examples](reports/phase_02/2B_2_model_ready_dataset.md)
