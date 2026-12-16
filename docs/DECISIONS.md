# Decisions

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
