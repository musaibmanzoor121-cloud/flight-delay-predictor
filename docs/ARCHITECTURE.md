# Architecture — Flight Delay Predictor

## 1. System Overview

The Flight Delay Predictor is split into an **offline training pipeline** (batch data ingestion, causal feature engineering, chronological training, evaluation, and artifact export) and an **online serving pipeline** (stateless FastAPI service loading pre-computed runtime artifacts).

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline (Batch)"]
        BTS["US BTS On-Time CSV/ZIP<br/>(data/raw/)"] --> Ingest["ingest<br/>download() & clean()"]
        Ingest --> Clean["Clean Parquet<br/>(data/interim/)"]
        Clean --> Features["features<br/>build_features()"]
        Features --> Train["train<br/>Time-Split LightGBM + Lookups"]
        Train --> Eval["evaluate<br/>Metrics, Slices & SHAP"]
        Train --> Artifacts["artifacts/<br/>model.lgb + lookups.json"]
        Eval --> Artifacts
    end

    subgraph Online["Online Pipeline (Runtime)"]
        Browser["Browser / Web UI<br/>(web/)"] --> API["FastAPI<br/>POST /predict"]
        API --> Predict["predict<br/>Predictor.predict()"]
        Predict --> SharedFeat["Shared build_features()"]
        Artifacts --> Predict
    end
```

---

## 2. Key Design Decisions

1. **Single Shared `build_features()` for Train and Serve**
   - Both offline training and online inference call the exact same `flightdelay.features.build_features()` function to eliminate train/serve skew.
2. **No Live Weather in v1**
   - External real-time weather APIs (METAR/TAF) are out of scope for v1. Instead, the model uses **monthly airport climatology** (historical monthly delay/congestion baselines per airport) computed strictly from the training period.
3. **Training-Only Historical Aggregates in `artifacts/lookups.json`**
   - All historical aggregates (carrier delay rates, origin/dest airport monthly climatology, route congestion statistics) are computed **exclusively on the training split** (`2023-01` through `2024-06`) and persisted to `artifacts/lookups.json`. No validation or test data ever leaks into lookup tables.
4. **Stateless Runtime Loading Only `artifacts/`**
   - At serving time, `api/` and `flightdelay.predict.Predictor` load only `artifacts/model.lgb` and `artifacts/lookups.json` (total size $< 50\text{ MB}$), with zero dependency on `data/raw/`, `data/interim/`, or `data/processed/`.

---

## 3. Data Schema After Cleaning (`data/interim/`)

Cleaned Parquet files retain only validated, typed columns needed for target construction, chronological splitting, and pre-departure feature generation.

| Column | Dtype | Role | Notes |
| --- | --- | --- | --- |
| `FlightDate` | `Date` | Split / Key | Scheduled flight date (`YYYY-MM-DD`) |
| `Reporting_Airline` | `Utf8` | Feature (raw) | IATA operating carrier code (e.g., `DL`, `AA`) |
| `Origin` | `Utf8` | Feature (raw) | Origin IATA airport code (e.g., `ATL`) |
| `Dest` | `Utf8` | Feature (raw) | Destination IATA airport code (e.g., `LAX`) |
| `CRSDepTime` | `Int32` | Feature (raw) | Scheduled departure time (`HHMM`, local) |
| `CRSArrTime` | `Int32` | Feature (raw) | Scheduled arrival time (`HHMM`, local) |
| `CRSElapsedTime` | `Float32` | Feature | Scheduled flight duration in minutes |
| `Distance` | `Float32` | Feature | Great-circle distance in miles |
| `Year` | `Int16` | Split / Feature | Calendar year |
| `Month` | `Int8` | Feature | Calendar month (`1..12`) |
| `DayOfWeek` | `Int8` | Feature | ISO day of week (`1..7`) |
| `ArrDel15` | `Int8` | **Target** | `1` if `ArrDelay >= 15` min, else `0` (cancelled/diverted excluded or flagged per policy) |

### Banned Leakage Columns (Never Permitted as Features)
All post-departure actuals and delay-cause columns are excluded from `FEATURE_COLUMNS` and enforced by `flightdelay.constants.BANNED_LEAKAGE_COLUMNS`:
- `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `DepartureDelayGroups`, `DepTimeBlk`
- `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`
- `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrivalDelayGroups` (and `ArrDel15` is target-only, never a feature)
- `ActualElapsedTime`, `AirTime`
- `Cancelled`, `CancellationCode`, `Diverted`
- `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`

---

## 4. Chronological Train / Validation / Test Split Plan

All splits are strictly chronological by `FlightDate`—random or shuffled splits are prohibited.

| Split | Date Range | Purpose |
| --- | --- | --- |
| **Train** | `2023-01-01` .. `2024-06-30` | Fit LightGBM model and compute `artifacts/lookups.json` aggregates |
| **Validation** | `2024-07-01` .. `2024-09-30` | Hyperparameter tuning, early stopping, and post-hoc probability calibration |
| **Test (Holdout)** | `2024-10-01` .. `2024-12-31` | Final out-of-time evaluation (ROC-AUC, PR-AUC, Brier, ECE, slice & SHAP reports) |
