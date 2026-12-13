# `artifacts/`

Stores committed runtime model artifacts required for serving predictions without retraining:

- `model.lgb` — Trained LightGBM model artifact.
- `lookups.json` — Pre-computed feature lookup tables (carrier/airport encodings, historical baseline statistics, and schema metadata).

> **Size Constraint**: Keep total committed artifacts under **50 MB**.
