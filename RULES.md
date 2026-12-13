# Engineering Rules — Flight Delay Predictor

All contributors and coding agents working on the Flight Delay Predictor must strictly follow these rules:

## 1. Type Hints Everywhere
- Every function, method, class attribute, and module-level public constant in `src/flightdelay/`, `api/`, and `tests/` MUST have complete Python 3.11+ type annotations (PEP 484 / PEP 585 / PEP 604).
- Use `pydantic.BaseModel` or `dataclasses` for structured configurations and API payloads—avoid untyped `dict[str, Any]` where a schema can be defined.

## 2. No Leakage Columns
- Features MUST only use information available **strictly before departure**.
- The following US BTS columns (and any derivatives of them) are **strictly forbidden** as model features:
  - Departure/taxi actuals: `DepTime`, `DepDelay`, `DepDelayMinutes`, `DepDel15`, `DepartureDelayGroups`, `DepTimeBlk` (if derived from actuals), `TaxiOut`, `WheelsOff`
  - En-route/arrival actuals: `WheelsOn`, `TaxiIn`, `ArrTime`, `ArrDelay`, `ArrDelayMinutes`, `ArrDel15`, `ArrivalDelayGroups`
  - Duration/distance actuals: `ActualElapsedTime`, `AirTime`
  - Post-hoc status/causes: `Cancelled`, `CancellationCode`, `Diverted`, `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay`
  - Any target-encoded or rolling aggregate that includes the current flight or future flights.
- Feature engineering must enforce an explicit pre-departure allowlist and validate against the leakage denylist.

## 3. Time-Based Splits Only
- All train / validation / test splits MUST be strictly chronological (time-based).
- Random splits (`train_test_split(..., shuffle=True)`) and non-temporal k-fold cross-validation are **prohibited**.
- Rolling/expanding historical aggregates must be computed strictly causally (using only timestamps `< current_flight_scheduled_departure`).

## 4. Every Module Has Tests
- Every module under `src/flightdelay/` (`ingest`, `features`, `train`, `evaluate`, `predict`) and `api/` MUST have corresponding unit/integration tests under `tests/`.
- Tests must include automated checks for:
  - Absence of leakage columns in feature matrices.
  - Strict chronological ordering of train/validation/test splits (no temporal overlap).
  - Schema and type validation for ingestion, prediction inputs, and API responses.
