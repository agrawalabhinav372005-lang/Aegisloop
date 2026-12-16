# Experiment log

## Phase 2B.1 on 2026-12-17 IST

Run `data-windows-20261216T193823Z-c2afc2c3eddd4b89a474300a4c38adeb` produced 116,980 windows in 9.66 seconds. The focused suite passed seven tests and the full suite passed 76. An independent comparison verified every target and lag against Phase 2A. [Results and run files](reports/phase_02/2B_1_windows_and_eda.md)

## Phase 2A scientific audit revision on 2026-12-17 IST

Run `data-prepare-20261216T191916Z-8978cb2c232b40c0afbf6c14a56c1fa5` published the stratified cohort and its activation state. The original eligibility pool contained 158 clients. The focused suite passed 35 tests and the full suite passed 69. [Client statistics, correlations and commands](reports/phase_02/2A_dataset_preparation.md)

## Phase 2A UCI preparation on 2026-12-17 IST

Run `data-prepare-20261216T185259Z-2983a98ded004176aca3300baf736e47` published the default development artifacts in 29.39 seconds. The run used Python 3.12.10, NumPy 2.5.5 and deterministic rank-based client selection. [Observed statistics, artifact fingerprints and verification](reports/phase_02/2A_dataset_preparation.md)

## Phase 2.1 audit follow-up on 2026-12-17 IST

Four regression cases reproduced the audit failures before the fixes. The full suite passed 55 tests after the fixes, and the local dataset passed offline SHA-256 verification. [Commands and transcripts](reports/phase_02/2_1_data_acquisition.md)

## Phase 2.1 verification on 2026-12-14 IST

The UCI dataset acquisition, offline verification and repeat acquisition succeeded. The targeted suite passed 14 tests and the complete suite passed 51. [Run identifiers, transcripts, byte counts and SHA-256 values](reports/phase_02/2_1_data_acquisition.md)

## Phase 1 verification on 2026-12-12 IST

Used Windows with Python `3.12.10`, AegisLoop `0.1.0`, NumPy `2.5.5`, PyYAML `6.0.4`, scikit-learn `1.10.0`, PyTorch `2.15.0+cpu`, pytest `9.2.0`, and setuptools `78.1.0`. The shell sandbox could not access the base Python executable referenced by `.venv`. Running the existing environment with that access enabled allowed installation and verification.

| Command | Actual outcome | Local transcript under `runs/phase1-verification/` |
| --- | --- | --- |
| `python -m pip install --no-build-isolation --no-index -r requirements.txt` | Installed `aegisloop-0.1.0` in editable mode | `install.txt` |
| `python -m pytest tests/unit` | 27 passed in 7.79 seconds | `unit.txt` |
| `python -m pytest` | 38 passed in 12.68 seconds | `pytest.txt` |
| `aegisloop smoke --config configs/smoke.yaml` | Exit 0 and `smoke_passed` | `smoke.txt` |
| `python -m aegisloop smoke --config configs/smoke.yaml` | Exit 0 and `smoke_passed` | `smoke-module.txt` |
| `python -m aegisloop smoke` | Exit 0 and `smoke_passed` with the built-in seed `42` | `smoke-default.txt` |
| `aegisloop --help` | Exit 0 and all nine commands listed | `help.txt` |
| `python -m pip check` | No broken requirements found | `pip-check.txt` |
| `python -m pip freeze --exclude-editable` | Saved the installed dependency versions | `dependencies.txt` |

The initial `pip freeze` reported a warning when it tried to resolve a Git revision for the editable package in the checkout, which has no commits. The dependency-only snapshot completed successfully and the smoke metadata separately records the local package version.

The two explicit profile runs under `runs/smoke/` had IDs `smoke-20261211T185643Z-e8674eedd5804c3d9517f5bcb34b8425` and `smoke-20261211T185650Z-071207be203b40e7b29f8c72a1a4f6e2`. The timestamps in the IDs use UTC. Both runs saved `events.jsonl` and `metadata.json`. With seed `7` they recorded the same three draws.

~~~json
{"python": 0.32383276483316237, "numpy": 0.07630828937395717, "torch": 0.5349225401878357}
~~~

These results verify the setup, command dispatch, and repeatability of CPU random draws. Forecast scores are deferred to the evaluation phase.
