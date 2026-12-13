# Module Interfaces & API Contracts — Flight Delay Predictor

## 1. Python Module Contracts (`src/flightdelay/`)

### `flightdelay.constants`
- `BANNED_LEAKAGE_COLUMNS: frozenset[str]` — Canonical set of post-departure and target-leaking column names forbidden from `FEATURE_COLUMNS`.

### `flightdelay.ingest`
- `download(year: int, month: int) -> Path` — Download raw US BTS On-Time Performance archive for `(year, month)` into `data/raw/`.
- `clean(raw_path: Path) -> Path` — Validate schema, drop/handle cancelled/diverted records, enforce types, and write clean Parquet to `data/interim/`.

### `flightdelay.features`
- `FEATURE_COLUMNS: tuple[str, ...]` — Ordered tuple of pre-departure feature names produced by `build_features()`.
- `build_features(df: pl.DataFrame, lookups: dict[str, object] | None = None) -> tuple[pl.DataFrame, pl.Series | None]` — Shared feature builder for both training and online serving. Returns `(X, y)` where `y` is `None` during inference.

### `flightdelay.train`
- `TrainConfig` — Typed dataclass/Pydantic configuration specifying data paths, chronological split boundaries, and LightGBM hyperparameters.
- `TrainResult` — Typed dataclass/Pydantic summary containing artifact paths (`model_path`, `lookups_path`) and validation metrics.
- `train(config: TrainConfig) -> TrainResult` — Execute chronological split, fit LightGBM + calibration, and export `artifacts/model.lgb` and `artifacts/lookups.json`.

### `flightdelay.evaluate`
- `compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]` — Compute `roc_auc`, `pr_auc`, `brier_score`, `log_loss`, and `ece`.
- `expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float` — Compute $M$-bin Expected Calibration Error (ECE).

### `flightdelay.predict`
- `Predictor`:
  - `@classmethod def load(cls, artifacts_dir: Path) -> Predictor` — Load `model.lgb` and `lookups.json` from `artifacts_dir`.
  - `def predict(self, flight: FlightInput) -> PredictionOutput` — Transform `FlightInput` via `build_features()`, score with LightGBM, and return calibrated `PredictionOutput` with top SHAP reasons.

---

## 2. Pydantic Schemas (`api/schemas.py`)

### `FlightInput`
```json
{
  "airline": "DL",
  "origin": "ATL",
  "dest": "LAX",
  "flight_date": "2026-12-20",
  "scheduled_dep_time": "14:35"
}
```
- `airline`: 2-character IATA carrier code (e.g., `"DL"`).
- `origin`: 3-character IATA origin airport code (e.g., `"ATL"`).
- `dest`: 3-character IATA destination airport code (e.g., `"LAX"`).
- `flight_date`: Scheduled departure date (`YYYY-MM-DD`, must not be in the past).
- `scheduled_dep_time`: Scheduled local departure time (`HH:MM`, 24-hour format).

### `PredictionOutput`
```json
{
  "delay_probability": 0.284,
  "risk_level": "medium",
  "top_reasons": [
    { "feature": "origin_month_delay_rate", "effect": 0.062 },
    { "feature": "dep_hour", "effect": 0.041 },
    { "feature": "airline_delay_rate", "effect": -0.018 }
  ]
}
```
- `delay_probability`: Calibrated probability in `[0.0, 1.0]`.
- `risk_level`: `"low"` ($< 0.20$), `"medium"` ($0.20 \le p < 0.45$), or `"high"` ($\ge 0.45$).
- `top_reasons`: Ordered list of `{ "feature": str, "effect": float }` SHAP log-odds/probability contributions.

---

## 3. REST API Endpoints

### `GET /health`
**Response (`200 OK`)**
```json
{
  "status": "ok",
  "model_loaded": true
}
```

### `GET /meta`
**Response (`200 OK`)**
```json
{
  "model_version": "0.1.0",
  "feature_count": 12,
  "airlines": ["AA", "DL", "UA", "WN"],
  "airports": ["ATL", "DFW", "DEN", "LAX", "ORD"]
}
```

### `POST /predict`
**Request (`application/json`)**
```json
{
  "airline": "DL",
  "origin": "ATL",
  "dest": "LAX",
  "flight_date": "2026-12-20",
  "scheduled_dep_time": "14:35"
}
```
**Response (`200 OK`)**
```json
{
  "delay_probability": 0.284,
  "risk_level": "medium",
  "top_reasons": [
    { "feature": "origin_month_delay_rate", "effect": 0.062 },
    { "feature": "dep_hour", "effect": 0.041 },
    { "feature": "airline_delay_rate", "effect": -0.018 }
  ]
}
```

### Error Cases

| Condition | HTTP Status | Example Response |
| --- | --- | --- |
| **Unknown airport** (`origin` or `dest` not in `lookups.json`) | `422 Unprocessable Entity` | `{"detail": "Unknown origin airport code: 'XYZ'"}` |
| **Past date** (`flight_date < today`) | `422 Unprocessable Entity` | `{"detail": "flight_date must not be in the past"}` |
| **Bad time** (`scheduled_dep_time` not valid `HH:MM`) | `422 Unprocessable Entity` | `{"detail": "scheduled_dep_time must be in HH:MM 24-hour format"}` |
