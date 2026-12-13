# Software Requirements Specification (SRS): Flight Delay Predictor

## 1. Purpose

The **Flight Delay Predictor** estimates the probability that a scheduled US commercial flight will experience an arrival delay of 15 minutes or more—$\mathbb{P}(\text{ArrDelay} \ge 15\text{ min})$—using **only pre-departure information** available prior to scheduled pushback. The system is built on US Bureau of Transportation Statistics (BTS) On-Time Performance data and provides calibrated probability estimates, local/global feature explanations, a REST API, and a web interface.

---

## 2. Scope

The system encompasses an end-to-end machine learning pipeline and serving stack:

- **Data Ingestion & Storage**: Automated ingestion, schema validation, and cleaning of US BTS On-Time Performance records into structured Parquet/DuckDB datasets.
- **Feature Engineering**: Leakage-free transformation of pre-departure flight schedules, carrier/airport metadata, and strictly causal historical rolling statistics.
- **Model Training & Calibration**: Time-based train/validation/test splitting, gradient-boosted decision tree training (LightGBM), baseline comparison (scikit-learn), and probability calibration.
- **Evaluation & Explainability**: Offline evaluation across overall and sliced cohorts (carrier, origin/destination airport, time of day/season) plus SHAP-based explanations.
- **Serving & UI**: A FastAPI prediction service (`api/`) and a lightweight web frontend (`web/`) for interactive single-flight delay risk queries.

---

## 3. Functional Requirements (FR1–FR6)

### FR1 — Data Ingestion & Validation (`ingest`)
- Ingest raw US BTS On-Time Performance files (CSV/ZIP) into `data/raw/`.
- Validate required schema columns, data types, and target definition (`ArrDel15` / `ArrDelay >= 15`), handling cancelled and diverted flights explicitly per documented policy.
- Deduplicate records and persist validated, typed datasets to `data/interim/` in Parquet format.

### FR2 — Pre-Departure Feature Engineering (`features`)
- Construct model features strictly from information known **before departure** (e.g., operating carrier, origin/destination airport, scheduled departure/arrival timestamps, day of week, month, scheduled elapsed time, distance, and strictly past-only rolling/historical aggregates).
- Enforce a hard exclusion list against post-departure and target-leaking columns (including `DepDelay`, `DepTime`, `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, `ArrDelay`, `ActualElapsedTime`, `AirTime`, and delay-cause breakdowns).
- Persist model-ready feature tables to `data/processed/`.

### FR3 — Model Training & Time-Based Splitting (`train`)
- Partition datasets strictly using **chronological (time-based) splits** (train → validation → holdout test) to prevent temporal leakage.
- Train a primary LightGBM binary classifier alongside a scikit-learn baseline (e.g., Logistic Regression / HistGradientBoosting) and apply post-hoc probability calibration if needed.
- Persist trained model artifacts, feature schemas, and training metadata for reproducible inference.

### FR4 — Model Evaluation & Explainability (`evaluate`)
- Evaluate models on the out-of-time test split using discrimination and calibration metrics (ROC-AUC, PR-AUC, Log Loss, Brier Score, Expected Calibration Error).
- Generate subgroup/slice performance reports across major carriers, airports, and temporal buckets.
- Compute global feature importance and per-prediction SHAP values to explain risk drivers.

### FR5 — Prediction Service / REST API (`api` & `predict`)
- Expose a FastAPI service with Pydantic-validated request and response schemas.
- Provide `GET /health` for liveness/readiness and model-version reporting.
- Provide `POST /predict` accepting pre-departure flight attributes and returning calibrated `delay_probability`, binary risk tier, and top SHAP contributing factors.

### FR6 — Web Interface (`web`)
- Provide a user-friendly web interface allowing users to select or enter pre-departure flight details (carrier, origin, destination, scheduled departure date/time).
- Display the predicted probability of a $\ge 15$-minute arrival delay, risk classification, and human-readable explanation of key contributing factors.

---

## 4. Non-Functional Requirements

- **Type Safety & Code Quality**: All Python modules must include complete PEP 484 type hints, pass `ruff` linting/formatting, and adhere to modular package boundaries under `src/flightdelay/`.
- **Reproducibility**: Deterministic random seeds, pinned dependencies in `pyproject.toml`, and reproducible time-split boundaries.
- **Latency**: Single-flight `POST /predict` inference latency $< 100\text{ ms}$ p95 (excluding network overhead).
- **Testability**: Every module under `src/flightdelay/` and `api/` must have unit/integration tests under `tests/` executable via `pytest`, including automated leakage-column and time-split assertions.
- **Data Hygiene**: Raw, interim, and processed data artifacts under `data/` must remain gitignored.

---

## 5. Metrics Targets

| Metric | Target (Seasonally Shifted Test Set) | Notes |
| --- | --- | --- |
| **ROC-AUC** | $\ge 0.65$ (stretch $0.70$) | Pre-departure schedule-only benchmark; results reported honestly |
| **Calibration ECE** | $< 0.03$ | 10-bin calibration reliability |
| **Brier Skill Score** | $> 0$ | Must beat constant base-rate baseline |
| **Top-Decile Lift** | $> 1.5\times$ | Proportional tie-split expected lift in top 10% |
| **API Latency (p95)** | $< 100\text{ ms}$ | Single-request inference + top-3 explanations |

> **Rationale**: Schedule-only pre-departure features (without live weather or prior-flight delay propagation) have a limited predictive ceiling, so targets are calibrated to a seasonally shifted out-of-time test set and reported honestly.

---

## 6. Constraints

- **Data Source**: US BTS On-Time Performance dataset (historical public schedules and outcomes).
- **Feature Cutoff**: Zero post-departure, real-time, or weather-at-departure-only fields that are unavailable at booking/pre-departure time (unless explicitly sourced from historical/scheduled pre-departure feeds).
- **Technology Stack**: Python 3.11, Polars, DuckDB, LightGBM, scikit-learn, SHAP, FastAPI, Uvicorn, Pydantic, pytest, ruff.
- **Splitting Policy**: Random or stratified k-fold cross-validation across mixed timestamps is prohibited; all evaluation splits must be strictly chronological.

---

## 7. Risks

- **Target Leakage**: Accidental inclusion of post-departure columns (`DepDelay`, `TaxiOut`, `WheelsOff`, `ArrTime`, etc.) or future-peeking target encodings would artificially inflate offline metrics and fail in production. *Mitigation*: Automated schema/column allowlist & denylist tests.
- **Temporal & Concept Drift**: Airline schedules, hub congestion, and seasonal weather patterns shift over time (e.g., post-pandemic schedule changes). *Mitigation*: Strictly chronological validation and slice-level monitoring.
- **Class Imbalance & Calibration Shift**: Delay rates vary significantly by season and carrier. *Mitigation*: Calibrate probabilities on a recent chronological validation window and track ECE/Brier per slice.
- **Memory & Compute Limits**: Multi-year BTS datasets contain tens of millions of rows. *Mitigation*: Use Polars lazy execution and DuckDB out-of-core queries.

---

## 8. Out of Scope

- Predicting exact continuous delay duration in minutes (regression) beyond the binary $\ge 15$-minute arrival delay probability.
- Incorporating live air-traffic control (ATC) radar, real-time METAR/TAF weather feeds, or aircraft tail-number inbound-leg tracking at inference time (v1 scope).
- Multi-leg itinerary / connecting-flight missed-connection optimization.
- Production Kubernetes deployment, user authentication, or billing infrastructure.
