# Experiment log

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
