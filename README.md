# AegisLoop

I use AegisLoop to study when a forecaster should adapt to changing electricity demand. After an hour of zero demand, a client might stay idle or restart abruptly. How much uncertainty should the forecast allow, and when do recent errors justify an update?

AegisLoop predicts a distribution for the next hour from the previous 48 hours. On **4,208 development-validation forecasts**, a fixed mixture fitted separately for each client achieved the lowest mean normalized CRPS (**0.15297**). A gate that changed the weights hourly scored **0.15461**.

[Installation, execution and experiment reproduction](docs/REPRODUCIBILITY.md)

## Forecasting approach

Each client has two Gaussian forecasting models. Ridge regression predicts demand from 48 lags and uses a constant residual scale. A multilayer perceptron (MLP) predicts both the mean and a history-dependent standard deviation. I calibrate their scales on a separate period.

The mixture uses either fixed weights or a gate that computes weights from seven features of recent demand, including trend, variability and autocorrelation. Prediction intervals come from the mixture’s cumulative distribution.

```mermaid
flowchart LR
    H["48 completed hours"] --> R["Ridge forecast"]
    H --> M["MLP forecast"]
    H --> F["7 causal features"] --> G["Softmax gate"]
    C["Fixed client weights"] --> P["Gaussian mixture"]
    G --> P
    R --> P
    M --> P
    P --> I["Save forecast"] --> O["Observe demand"]
    O --> S["Score saved forecast"] --> B["Completed history"]
    B --> A["Wait or update gate"]
    A -. next forecast .-> G
```

The replay scores the saved forecast before any update. Waiting (A0) preserves the model. Gate adaptation (A1) updates only the gate parameters, starting with the next forecast. I tested A1 on synthetic streams. [Architecture](docs/ARCHITECTURE.md) · [Mathematics](docs/MATHEMATICS.md)

## Data

The UCI dataset contains quarter-hour power readings for 370 clients. I averaged four valid readings into hourly demand in kW, masked clock changes and kept gaps in the time grid. Each client’s scaler uses unique training hours.

I selected four clients using their training data. MT_313, MT_306 and MT_161 represent strong, moderate and weak daily seasonality. MT_131 represents intermittent demand, with zero consumption in 46.1% of its post-activation fitting hours. [Selection and preprocessing](docs/DATA_SOURCES.md)

## Results

The continuous ranked probability score (CRPS) measures how well a forecast distribution fits the observation. Lower is better. I standardized demand using each client’s training mean and standard deviation, then averaged the four client scores equally.

![Mean normalized CRPS for eight methods. The fitted constant scored 0.15297, the frozen gate 0.15461, Ridge 0.16050 and calibrated MLP 0.23011.](docs/figures/development_crps.png)

The gate beat the constant fitted to the same 1,667 training examples. MT_131 accounted for that gain. The strongest constant also used the 714 examples reserved for gate selection. On MT_161, Ridge alone beat both mixtures.

The A0 replay reproduced all 4,208 forecasts. In synthetic experiments, A1 lowered CRPS on the history used for training in 21 of 24 updates, yet **subsequent forecasts scored worse than A0 in all six comparisons**.

![A1 minus A0 CRPS for two gate architectures on stable demand and two regime shifts. All six differences are positive.](docs/figures/synthetic_crps.png)

[Per-client results](docs/RESULTS.md) · [MT_131 forecast intervals and weights](docs/figures/MT_131_evaluation.png) · [Evaluation protocol](docs/EVALUATION_PROTOCOL.md)

## Limitations and future work

The results cover four clients and one development period. The gate’s nominal 90% interval covered only 19 of 44 restarts on MT_131. Final testing remains reserved.

Before testing adaptation on real demand, I need to verify that live features and expert forecasts match the saved inputs. I then plan to compare policies that wait, update the gate or recalibrate uncertainty under equal budgets. Whether a learned controller improves those decisions remains open.

## Attribution

Data from Artur Trindade (2015), *ElectricityLoadDiagrams20112014*, UCI Machine Learning Repository. [Dataset](https://doi.org/10.24432/C58C86) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Scoring methods follow Gneiting and Raftery (2007) and Grimit et al. (2006). [Proper scoring rules](https://doi.org/10.1198/016214506000001437) · [Gaussian mixture CRPS](https://doi.org/10.1256/qj.05.235)

I used AI assistance for implementation, testing, running experiments and drafting documentation.
