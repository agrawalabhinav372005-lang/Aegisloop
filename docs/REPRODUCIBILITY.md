# Reproducing the results

## Installation

Use Python 3.12 from the repository root. On Linux or macOS, create a virtual environment and install the package with its test dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two commands. [CPU PyTorch installation and reference versions](DEPENDENCIES.md)

## Public checks

These commands run without the UCI dataset or saved checkpoints.

```bash
python -m aegisloop smoke --config configs/smoke.yaml
python scripts/verify_results.py --figures runs/plots
python -m aegisloop.online_experiment
python -m pytest -q -rs
python -m pip check
```

The verification script checks the SHA-256 of ten published evidence files, recomputes the macro metrics from the client tables and recalculates the six synthetic comparisons from paired records. The two summary figures are redrawn under `runs/plots/`. [Source manifest](results/sources.csv)

The synthetic command runs both gates on three streams, checks deterministic continuation and writes a new `runs/synthetic-online-*/` directory. Compare its `forecasts.csv`, `decisions.csv` and `summary.csv` with the corresponding `synthetic_*.csv` files in [the results directory](results/). Timing and run IDs vary. Byte-level equality depends on the environment.

Without the original datasets and checkpoints, pytest skips the 11 artifact-dependent cases. The synthetic authorization, replay and optimization tests still run. Reconstructing the real forecasts requires the local artifact archive.

## Prepare the UCI data

```bash
python -m aegisloop data acquire
python -m aegisloop data verify
python -m aegisloop data prepare --config configs/base.yaml
```

For an offline import use `python -m aegisloop data acquire --archive PATH_TO_ORIGINAL_ZIP`. The commands verify the source and log the output paths. Use the prepared directory reported by `preparation_verified` in the following command. Replace `PREPARED` and `WINDOWS` with the actual directories. The second path must end in `results`.

```bash
python -m aegisloop data windows --prepared-dir PREPARED
python -m aegisloop data model-ready --windows-dir WINDOWS
```

The standard preparation workflow publishes development windows locally, including reserved controller and policy blocks. It keeps final-test values out of numerical preparation. The forecasting experiments restrict numerical reads to their authorized ranges. [Data conventions](DATA_SOURCES.md) · [Split definitions](EVALUATION_PROTOCOL.md)

## Historical model runs

The original workflow binds specific runs and hashes. A new preparation has a new run ID and may produce a different manifest even when the underlying values agree. The expert commands require the accepted model-ready manifest with SHA-256 `c1f5d035a8edc88547239a530d9ecc4675c39f70414084568392617762783`. Do not bypass this check by renaming a new run or changing a reference hash.

The following PowerShell example documents the original expert workflow for an installation with the required inputs. Each command writes to a new directory. Use the reported baseline and Ridge run directories in place of `BASE`, `NAIVE` and `RIDGE`. The initial MLP command trains the reference configuration. The subsequent screening and calibration modules use pinned inputs.

```powershell
$data = "runs/data-model-ready-20261216T195050Z-ea8b5854fd594026acac83284ae09ce6/results"
python -m aegisloop train-experts baselines --model-ready-dir $data
python -m aegisloop train-experts calibrate-baselines --model-ready-dir $data
python -m aegisloop train-experts ridge-training --model-ready-dir $data --baseline-dir BASE
python -m aegisloop train-experts calibrate-ridge --model-ready-dir $data --ridge-dir RIDGE --baseline-dir NAIVE
python -m aegisloop train-experts mlp-initial --model-ready-dir $data --ridge-dir RIDGE
python -m aegisloop.mlp_screen
python -m aegisloop.mlp_seeds
python -m aegisloop.mlp_calibration
python -m aegisloop.complementarity
python -m aegisloop train-gate --settings configs/gate_training.yaml
```

The static mixture and gate experiments depend on the accepted expert, calibration and forecast bundles. The freeze verifier also checks the entire training inventory and pinned source bytes. Some recorded provenance paths depend on the original Windows environment. A fresh checkout alone cannot reproduce this chain.

With the accepted local files in place, the following commands verify the existing gate, evaluate the frozen forecasts and run the no-update replay. The first command verifies the freeze without reading targets. The two scoring commands use only the authorized development-validation rows.

```powershell
$env:OMP_NUM_THREADS = "1"
python -m aegisloop.gate_freeze --verify runs/gate-freeze-20261226T172728Z-7ebbae81863740cba958d4d13448e43f
python -m aegisloop.gate_evaluation
python -m aegisloop.replay_a0
```

The [evaluation configuration](../configs/gate_evaluation.json) identifies the accepted freeze and its hash. These commands require the original artifacts, which stay outside Git. The repository includes no real online adaptation experiment.
