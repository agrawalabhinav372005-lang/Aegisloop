# Architecture

PRIME produces one-hour-ahead probability distributions. AegisLoop manages the sequence of forecasts, observations, scores and decisions. Each client has an independent history and gate.

```mermaid
sequenceDiagram
    participant H as Completed history
    participant P as PRIME
    participant L as Forecast ledger
    participant O as Observation source
    participant A as Policy
    H->>P: 48 hours ending at t
    P->>L: Save distribution for t+1 and version v
    L->>O: Confirm issuance
    O->>H: Release matching observation
    H->>L: Score original distribution
    H->>A: Completed examples only
    A->>P: Wait or commit a gate update for the next forecast
```

## Data and model boundaries

| Responsibility | Modules | Contract |
| --- | --- | --- |
| Acquisition and preparation | `data`, `preprocessing`, `windows` | Verify the source, preserve gaps and assign windows by target time. |
| Scaling and features | `model_ready`, `live` | Use frozen client moments and seven features from 48 completed hours. |
| Experts | `ridge`, `mlp`, `ridge_calibration`, `mlp_calibration` | Return Gaussian means and positive scales in normalized units or kW. |
| Reference forecasts | `baselines`, `calibration`, `complementarity` | Match persistence, seasonal naive and fixed expert mixtures by timestamp. |
| Mixture calculations | `gaussian`, `mixture`, `torch_mixture` | Compute moments, log scores and exact CRPS. The PyTorch path differentiates through logits. |
| Gate | `gate_data`, `gate`, `gate_training` | Fit the feature transform on inner training and select one gate per client. |
| Verification and scoring | `npz_rows`, `gate_freeze`, `gate_evaluation` | Check provenance and issued distributions before bounded target access. |
| Replay and adaptation | `replay`, `replay_a0`, `online`, `online_experiment` | Preserve issued predictions, track work and isolate branches. |

## Forecast and observation state

The replay accepts one event at a time. Each event identifies a client, an origin and a target exactly one hour later. Missing hours, duplicates and mismatched observations raise errors. The issued record contains immutable tuples of features, expert parameters, logits, probabilities and quantiles. It also stores mixture moments, model version and provenance references.

The real A0 runner uses verified, precomputed predictor rows. It flushes the forecast record before releasing its observation. The source can decode the authorized block once, then release individual values. Neither the predictor nor the policy receives the block. The full forecast and score ledgers are separate from the bounded history.

The synthetic live adapter warms up on 48 consecutive hours. After scoring, it drops the oldest hour and appends the observed demand. The next feature vector can then reflect the new value.

## Gate updates

A0 keeps the adaptive state fixed. A1 copies the gate and its Adam optimizer together, recomputes weights over completed examples and takes a fixed number of steps. Only a complete, finite update commits. The gate version increases once and the next forecast uses that state. Rejected candidates leave the previous parameters and moments intact. The budget still counts spent work.

In-memory checkpoints require a healthy completed boundary. They preserve history, context, configuration, counters and model state. Restoration creates independent tensor storage. The current policies are deterministic and stateless. A future stateful policy would need to preserve its own state as well.

[Evaluation protocol](EVALUATION_PROTOCOL.md) · [Run instructions](REPRODUCIBILITY.md)
