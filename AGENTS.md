
# AegisLoop — Project Development Instructions

## Project objective

Develop a reproducible research system for adaptive
probabilistic time-series forecasting under distribution
shift.

The forecasting subsystem is called PRIME.
The complete closed-loop system is called AegisLoop.

## Research question

Does a learned controller that selectively chooses between
waiting, gate adaptation, and uncertainty recalibration
outperform fixed, scheduled, and error-triggered policies
under comparable update budgets?

## Core specifications

- Python 3.12, PyTorch and scikit-learn.
- CPU-first implementation.
- Univariate hourly time series.
- Forecast horizon: one hour.
- Input lookback: 48 hours.
- Expert 1: probabilistic Ridge autoregression.
- Expert 2: heteroscedastic probabilistic MLP.
- Optional expert 3: GRU, only after core experiments.
- Experts produce Gaussian means and positive scales.
- Gate produces normalized softmax mixture weights.
- Gate inputs are compact causal regime features.
- Forecast distribution is a genuine Gaussian mixture.
- Prediction intervals use mixture CDF quantiles.
- Primary evaluation metric: exact Gaussian-mixture CRPS.
- Additional metrics: MAE, RMSE, NLL, interval coverage,
  interval width, update costs and harmful-update rates.

## Controller

A0: Wait, preserving all adaptive state.
A1: Update gate parameters using recent observed history.
A2: Update component spread calibration while keeping
    component means and gate weights fixed.

The experts remain frozen during online evaluation.

Default online history window: 32 completed observations.
Default update work: 3 optimization steps.
Default decision cadence: every 24 completed observations.
Counterfactual evaluation horizon: next 24 observations.

Expose these as configuration values.

## Scientific integrity

- Never use future observations for forecast inputs.
- Never randomly split time-series observations.
- Never fit scalers on validation or test targets.
- Always issue and save a forecast before seeing its target.
- Score original issued predictions, not updated predictions.
- Do not tune policies using the final test set.
- Controller training labels must end inside their own
  permitted chronological data partition.
- Counterfactual branches must start from identical state.
- Use the same observations and budget caps for comparisons.
- Never fabricate results, references or passing tests.
- Report negative results and failed experiments honestly.
- Cite external methods and dataset sources accurately.

## Engineering requirements

- Read docs/PROJECT_SPEC.md and docs/PROGRESS.md first,
  when these files exist.
- Work only on the requested phase.
- Inspect existing code before replacing anything.
- Keep reusable logic in src/aegisloop.
- Use notebooks for analysis, not core implementations.
- Use type hints, docstrings and clear mathematical notation.
- Prefer simple, testable functions over excessive abstraction.
- Add unit and integration tests for new functionality.
- Do not weaken or delete tests just to make them pass.
- Run relevant tests and the full regression suite.
- Save actual command outputs and experiment metadata.
- Record random seeds and package versions.
- Preserve earlier working functionality.
- Do not add unnecessary external services or AI APIs.
- Do not include unnecessary product branding in the
  research software.
- Respect dataset licenses and applicable AI-use disclosure
  requirements.
- Do not commit or push changes without user approval.

## Repository writing and documentation style

AegisLoop is an individual academic ML research project.

- Use concise, natural and technically precise writing.
- Use first-person singular in the README, research motivation and experiment reflections where appropriate.
- Use neutral technical language for API documentation, mathematical definitions and source code comments.
- Explain actual research decisions. Avoid promotional language, unnecessary AI-tool branding, conversation transcripts, repetitive summaries and boilerplate.
- Describe only work that was performed. Never fabricate authorship, experimental evidence, citations, timestamps or commit history.
- Preserve required attribution and AI-use disclosures.
- Keep code readable enough for the project owner to understand, modify and explain independently. Prefer scientifically meaningful implementations over unnecessary software abstractions.
- Use concise Git commit messages that describe actual changes. Never commit or push without approval.

## End-of-phase deliverables

Update docs/PROGRESS.md, docs/DECISIONS.md and
docs/LEARNING_NOTES.md with:

1. What was implemented.
2. Files created or modified.
3. Mathematical concepts used.
4. Why the implementation was chosen.
5. Input and output examples.
6. Tests actually executed and their results.
7. Known limitations.
8. Reproduction commands.
9. Potential failure modes.
10. Questions the project owner should be able to answer.

Stop when the requested phase is complete.
