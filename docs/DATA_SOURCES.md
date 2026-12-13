# Data sources

Phase 1 uses three pseudorandom samples to verify the runtime. Data source selection is deferred to the data phase.

For each future dataset, record the provider, canonical source link, citation, license and redistribution terms, download date, version or checksum, target series, units, timestamp convention, and coverage period. Document duplicate timestamps, missing hours, daylight-saving transitions, any aggregation, and the exact chronological partition boundaries.

Store local source files under `data/raw/` and generated data under `data/processed/`. Both paths are Git-ignored. Record provenance and preprocessing instructions in versioned text so a permitted user can reconstruct the inputs.
