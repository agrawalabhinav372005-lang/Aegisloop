# Data and preprocessing

Artur Trindade (2015). *ElectricityLoadDiagrams20112014*. UCI Machine Learning Repository, dataset 321. The source is licensed under CC BY 4.0. The project derives hourly averages, supervised windows, features and evaluation summaries. [Dataset](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [DOI](https://doi.org/10.24432/C58C86) · [License](https://creativecommons.org/licenses/by/4.0/)

The acquisition command verifies the [official archive](https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip) and extracted text against [locally measured sizes and SHA-256 values](../src/aegisloop/uci_321_reference.json). It checks ZIP integrity, extracts only the intended member and keeps a local manifest. Raw files stay under `data/raw/`.

## Hourly demand

The verified source has 140,256 quarter-hour rows and 370 clients. The text uses semicolons and decimal commas. The first timestamp is 2011-01-01 00:15 and the last is 2015-01-01 00:00. I interpret the timestamps as interval endings on a nominal Portuguese local clock. For the hour ending at $H$, average the readings at $H-45$, $H-30$, $H-15$ minutes and $H$ in kW.

I mask the last Sunday in March and October and the following midnight to account for clock changes and the hour-ending convention. Invalid quarters make the whole hour unavailable. I use the first usable positive reading as a proxy for activation. Zero demand after activation is valid. The proxy can mistake early genuine zeros for inactivity.

## Client selection

Selection uses expert-fit observations only. Eligibility requires at least 95% coverage outside masked periods, activation within 30 days, population SD and coefficient of variation of at least 0.001, and at least 48 valid lag-24 pairs. The 158 eligible clients form four strata.

| Stratum | Eligible | Selected | Lag-24 correlation | Zero fraction |
| --- | ---: | --- | ---: | ---: |
| Strong daily seasonality | 70 | MT_313 | 0.9603 | 0 |
| Moderate daily seasonality | 77 | MT_306 | 0.9381 | 0 |
| Weak daily seasonality | 9 | MT_161 | 0.6995 | 0 |
| Intermittent | 2 | MT_131 | 0.5407 | 0.4610 |

A zero fraction of at least 0.10 takes priority. The remaining clients are split at lag-24 correlations of 0.90 and 0.95. Each stratum contributes its lower median, ordered by correlation or, for intermittent demand, zero fraction. Client ID breaks ties. The intermittent stratum contains only two eligible clients.

## Windows and scaling

For target hour $t$, the inputs are $y_{t-48},\ldots,y_{t-1}$ in chronological order. Reject incomplete histories and invalid targets. Histories can cross an earlier split boundary. The target timestamp determines the partition.

Each client scaler uses 12,197 unique valid fitting hours. The transform subtracts the fitting mean and divides by the population SD. The seven gate features are the mean, population SD, least-squares slope, lag-1 and lag-24 Pearson correlations, last difference and the last-six-hour SD divided by the full-window SD plus $10^{-8}$. Undefined correlations become zero. The gate standardizes these features using inner-training rows only.

[Chronological splits](EVALUATION_PROTOCOL.md) · [Preparation commands](REPRODUCIBILITY.md)
