# Architecture

Reusable Python code lives in `src/aegisloop`. Editable installation registers the package with the environment so it can be imported from any working directory. Unit and integration tests live under `tests`.

| Module | Responsibility |
| --- | --- |
| `config` | Load YAML overrides into immutable, validated settings. |
| `reproducibility` | Seed Python, NumPy's global generator, and PyTorch. Set PyTorch's deterministic algorithm mode. |
| `run_logging` | Create unique run directories and route structured events to stdout and a JSON Lines file. |
| `smoke` | Check repeated CPU random draws and save run metadata. |
| `data` | Acquire and verify UCI dataset 321, preserve the original ZIP and text, and write a provenance manifest. |
| `preprocessing` | Validate chronology, prepare development-only hourly observations and publish split, profile and provenance artifacts. |
| `cli` and `__main__` | Provide the same argparse interface through the console script and Python module. |

## CLI conventions

Use `aegisloop <command> [options]` or `python -m aegisloop <command> [options]`. Use `--help` on the top-level CLI or a subcommand. Put a command's configuration option after its name, as in `aegisloop smoke --config configs/smoke.yaml`. Relative paths are resolved from the working directory.

| Command | Purpose | Status |
| --- | --- | --- |
| `smoke` | Validate settings, check CPU seeding, and write run artifacts. | Available |
| `data acquire`, `data verify` | Acquire or verify original UCI files. Supply `--archive PATH` to acquire from a local ZIP. | Available |
| `data prepare` | Prepare development data from the locally verified UCI source. | Available |
| `data windows --prepared-dir PATH` | Generate expert-fit plots and development-only supervised windows from verified Phase 2A artifacts. | Available |
| `train-experts` | Fit probabilistic forecasting experts. | Reserved |
| `train-gate` | Fit the mixture gate. | Reserved |
| `backtest` | Replay forecasts and policy decisions in chronological order. | Reserved |
| `counterfactuals` | Measure the outcomes of alternative actions from common states. | Reserved |
| `train-controller` | Fit an action policy on eligible counterfactual labels. | Reserved |
| `evaluate` | Score registered policies on evaluation data. | Reserved |
| `report` | Summarize metrics, budgets, and run metadata. | Reserved |

Exit status `0` indicates success. Status `1` indicates an execution failure, including failed acquisition, failed dataset verification, or failed smoke checks. Status `2` indicates invalid arguments or configuration, including attempts to run reserved commands. The run's `events.jsonl` records console events. A successful smoke run also writes `metadata.json` with the resolved configuration, package versions, and example draws. A UTC timestamp and a UUID identify each run. The base defaults are available without a config file. A supplied YAML file overrides individual settings without requiring a complete configuration.
