# Data sources

## ElectricityLoadDiagrams20112014

Trindade, A. (2015). *ElectricityLoadDiagrams20112014*. UCI Machine Learning Repository, dataset 321. License CC BY 4.0. [Dataset record](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) · [DOI](https://doi.org/10.24432/C58C86) · [License](https://creativecommons.org/licenses/by/4.0/)

UCI describes 370 client columns measuring kW at quarter-hour intervals on Portuguese time labels. UCI documents special handling of daylight-saving transitions and zeros before some clients began service. These statements describe the source. Local verification covers file identity, ZIP integrity, and the format of the header and first four records.

The acquisition uses the [official ZIP](https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip). The project keeps the ZIP and original extracted text under `data/raw/uci-electricity-321/`. Paths inside the manifest are relative to that directory. See the [checkpoint report](reports/phase_02/2_1_data_acquisition.md) for measured sizes, SHA-256 values, and reproduction commands.

Phase 2A verified 140,256 unique, ordered quarter-hour labels and 370 client columns. Hourly preparation uses nominal Portuguese local time and an hour-ending interpretation derived from the observed labels. It masks clock-change days and their bounding midnight labels. [Local observations and convention](reports/phase_02/2A_dataset_preparation.md)

For each future dataset, record the provider, canonical source link, citation, license and redistribution terms, download date, version or checksum, target series, units, timestamp convention, and coverage period. Document duplicate timestamps, missing hours, daylight-saving transitions, any aggregation, and the exact chronological partition boundaries.

Store local source files under `data/raw/` and generated data under `data/processed/`. Both paths are Git-ignored. Record provenance and preprocessing instructions in versioned text so a permitted user can reconstruct the inputs.
