# `src/flightdelay/`

Core Python package for the Flight Delay Predictor:

- `ingest/` — US BTS data ingestion, schema validation, and interim Parquet persistence.
- `features/` — Leakage-free pre-departure feature engineering and causal rolling aggregates.
- `train/` — Chronological time-based splitting, LightGBM/baseline training, and probability calibration.
- `evaluate/` — Out-of-time metrics (ROC-AUC, PR-AUC, Brier, ECE), slice reports, and SHAP explainability.
- `predict/` — Model loading and inference utilities for single-flight and batch predictions.
