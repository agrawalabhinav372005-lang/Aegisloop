# AegisLoop

**Probabilistic electricity demand forecasting under changing conditions**

AegisLoop forecasts the next hour of electricity demand from the previous 48 hours. It combines two forecasts of uncertainty, one from a linear model and one from a neural network. I use it to study when changing the combination helps and when an update makes the next forecast worse.

The strongest result so far is a **fixed mixture fitted separately for each client**. Its normalized CRPS was **0.15297**, compared with **0.15461** for a learned gate that changed the weights every hour. Both forecasts were evaluated on the same 4,208 development-validation targets.

## Motivation

An hour of zero demand can signal a quiet period or precede a sudden restart. A point estimate alone gives little information about that risk. I wanted to compare full predictive distributions and test whether recent forecast errors justify changing a model. The longer-term question is whether a controller can decide when to update under a fixed computational budget.

## How the forecast works

```mermaid
flowchart LR
    H["48 completed hours"] --> R["Ridge + calibrated SD"]
    H --> M["MLP + calibrated SD"]
    H --> F["7 causal features"]
    F --> G["Softmax gate"]
    C["Fixed client weights"] --> P["Gaussian mixture"]
    G --> P
    R --> P
    M --> P
    P --> I["Save forecast"]
    I --> O["Release target"]
    O --> S["Score issued forecast"]
    S --> B["Completed history"]
    B --> A["Wait or update gate"]
    A -. next forecast .-> G
```

Each client has its own pair of experts. Ridge uses a regularized linear combination of the 48 lags and a constant residual scale. The multilayer perceptron (MLP) predicts a mean and a history-dependent standard deviation. A separate calibration period sets the Ridge scale and the MLP scale multiplier.

The static ensemble uses one Ridge weight per client. The dynamic gate uses seven features describing level, variability, trend, autocorrelation and recent changes. Both approaches combine the two Gaussian distributions directly. Prediction intervals use quantiles of the mixture CDF.

The replay saves each forecast before releasing its observation. It scores that original distribution and then adds the completed example to history. **A0** leaves the model unchanged. **A1** can update only the gate and has been evaluated on synthetic streams. [Architecture](docs/ARCHITECTURE.md) · [Mathematics](docs/MATHEMATICS.md)

## Data and preprocessing

The UCI ElectricityLoadDiagrams20112014 dataset contains quarter-hour power readings for 370 clients. I average four valid readings into hourly kW, mask clock-change periods and keep gaps on the original time grid. A window requires 48 consecutive valid inputs and a valid target. Each client's scaler uses unique training hours so overlapping windows do not give some hours extra weight.

I selected four clients using only the expert fitting period. MT_313, MT_306 and MT_161 represent strong, moderate and weak daily seasonality. MT_131 represents intermittent demand. Its post-activation zero fraction was 46.1% during fitting. [Data and selection rules](docs/DATA_SOURCES.md)

## Results

The continuous ranked probability score (CRPS) measures how well a predictive distribution fits the observed value. Lower is better. I normalized demand using each client's training scale and averaged the four client scores equally.

![Development-validation CRPS for eight methods. The fitted constant mixture scored 0.15297, the frozen gate 0.15461, Ridge 0.16050 and calibrated MLP 0.23011.](docs/figures/development_crps.png)

The gate improved on the constant fitted to the same 1,667 training examples. The strongest constant used 2,381 examples, including the gate's selection period. This difference in fitting exposure matters. The gate's gain over the smaller constant came from MT_131. On MT_161, Ridge alone performed better than either mixture.

The real A0 replay reproduced all 4,208 forecasts. In the separate synthetic experiment, A1 lowered its historical objective in 21 of 24 updates but **increased subsequent forecast CRPS in all six comparisons**. The two gates had learned from the previous regime just before the synthetic shifts.

![A1 minus A0 CRPS for linear and nonlinear gates on stable demand and two regime shifts. Every difference is positive.](docs/figures/synthetic_crps.png)

[Per-client results and interpretation](docs/RESULTS.md) · [MT_131 forecast intervals and weights](docs/figures/MT_131_evaluation.png) · [Evaluation protocol](docs/EVALUATION_PROTOCOL.md)

## Run locally

Use Python 3.12 from the repository root. The commands below work without the dataset or saved checkpoints. For a CPU-specific PyTorch wheel, see the [installation notes](docs/DEPENDENCIES.md).

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m aegisloop smoke --config configs/smoke.yaml
python scripts/verify_results.py --figures runs/plots
python -m aegisloop.online_experiment
python -m pytest -q -rs
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines.

The verification script checks the published tables and redraws both figures. The synthetic experiment creates a new run under `runs/`. Tests that require the private research artifacts report skips in a clean checkout. The [reproduction guide](docs/REPRODUCIBILITY.md) covers data preparation, model commands and the exact artifact requirements for real replay.

## Limitations and future work

The development period has already been inspected. Four selected clients and a single chronological comparison provide limited evidence about generalization. The experts often make errors in the same direction. On MT_131, the gate's nominal 90% interval covered only 19 of 44 restarts.

The next step is to verify live feature and expert-output parity before evaluating real gate updates. Spread recalibration and a learned controller remain future work. Controller training, policy validation and final testing are reserved for later experiments.

## References and attribution

- Artur Trindade (2015). *ElectricityLoadDiagrams20112014*. UCI Machine Learning Repository. The project aggregates the original readings into hourly demand and derives features and scores. [Dataset and DOI](https://doi.org/10.24432/C58C86) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Gneiting and Raftery (2007). *Strictly Proper Scoring Rules, Prediction, and Estimation*. [DOI](https://doi.org/10.1198/016214506000001437)
- Grimit et al. (2006). *The continuous ranked probability score for circular variables and its application to mesoscale forecast ensemble verification*. [DOI](https://doi.org/10.1256/qj.05.235)

**AI assistance.** I used OpenAI Codex to help implement and test the software, run experiments and draft documentation. The reported numbers come from saved experiment outputs.
