# Progress

## Phase 2B.2 complete

Generated and independently verified 116,980 normalized development samples and seven causal gate features per sample. Each of the four scalers used 12,197 distinct valid expert-fit hours. All 81 tests passed. [Scaler parameters, array dimensions, fingerprints and reproduction](reports/phase_02/2B_2_model_ready_dataset.md)

## Phase 2B.1 complete

Explored the four revised Phase 2A clients using expert-fit hours only. Generated nine figures and 116,980 supervised development samples with 48 raw hourly lags. Independently checked the saved arrays against the development CSV. All 76 tests passed. [Phase 2B.1 report and artifacts](reports/phase_02/2B_1_windows_and_eda.md)

## Phase 2A complete

The scientific audit revision selected MT_313, MT_306, MT_161 and MT_131 from the same 158 eligible expert-fit profiles. It published a separate versioned development dataset and its end-of-development activation state. The original rank-quartile cohort remains available for comparison. All 69 tests passed. [Results and verification](reports/phase_02/2A_dataset_preparation.md)

## Phase 2.1 complete

Independent review accepted the checkpoint. The 17 December 2026 IST follow-up fixed corrupt LZMA and BZIP2 error reporting and retries for HTTP errors without headers. The full suite passed 55 tests, and the preserved dataset passed offline verification. [Audit regression and verification evidence](reports/phase_02/2_1_data_acquisition.md)

Acquired and verified UCI dataset 321, preserving the original ZIP and extracted text with a local provenance manifest. The new `data acquire` and `data verify` commands support network acquisition, local ZIP import, and offline checks against separate SHA-256 fingerprints. The four-record inspection identified 371 fields, semicolons, and decimal commas. The targeted suite passed 14 tests and the full suite passed 51. [File inventory, reproduction commands, observed properties and limitations](reports/phase_02/2_1_data_acquisition.md)

## Phase 1 complete

The initial working tree contained `AGENTS.md` and `.gitignore` alongside ignored local tooling. The Git history had no commits and inspection found no forecasting pilot. The existing Python 3.12 environment was reused for editable installation and verification.

The package now validates configuration, implements three-library seeding and PyTorch determinism, assigns unique run IDs, and records structured events and metadata. The CLI implements `smoke` and explicitly rejects execution of the eight reserved commands. Forecast models, data preparation, and policy experiments are outside Phase 1.

| Area | Files |
| --- | --- |
| Packaging and repository hygiene | `pyproject.toml`, `requirements.txt`, `.gitignore` |
| Settings | `configs/base.yaml`, `configs/smoke.yaml` |
| Package | `src/aegisloop/{__init__,__main__,cli,config,reproducibility,run_logging,smoke}.py` |
| Tests | `tests/unit/{test_config,test_reproducibility}.py`, `tests/integration/test_cli.py` |
| Documentation | `docs/{PROJECT_SPEC,ARCHITECTURE,MATHEMATICS,EVALUATION_PROTOCOL,DATA_SOURCES,DEPENDENCIES,DECISIONS,LEARNING_NOTES,PROGRESS,EXPERIMENT_LOG}.md` |

## Reproduce from PowerShell

Use the [dependency setup](DEPENDENCIES.md) for a fresh environment. From the repository root with the verified Python 3.12 environment and dependencies already present, run the following.

~~~powershell
& .\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-index -r requirements.txt
& .\.venv\Scripts\python.exe -m pytest tests/unit
& .\.venv\Scripts\python.exe -m pytest
& .\.venv\Scripts\aegisloop.exe smoke --config configs/smoke.yaml
& .\.venv\Scripts\python.exe -m aegisloop smoke --config configs/smoke.yaml
& .\.venv\Scripts\python.exe -m pip check
~~~

The unit suite passed all 27 tests and the full suite passed all 38. The smoke profile produced `smoke_passed` through both entry points, with the same draws under different run IDs. See the [Experiment log](EXPERIMENT_LOG.md) for the actual seed, versions, and saved command output paths.

[Decisions](DECISIONS.md) records the design reasoning, limitations, and failure modes. [Learning notes](LEARNING_NOTES.md) explains the smoke check and includes review questions. [Mathematics](MATHEMATICS.md) describes pseudorandom seeding and the planned Gaussian-mixture scoring.
