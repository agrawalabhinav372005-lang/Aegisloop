# Learning notes

## Phase 2.1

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
