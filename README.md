# Flight Delay Predictor

Predict the well-calibrated probability (ECE 0.019 on held-out data) of a 15+ minute US domestic flight arrival delay using strictly pre-departure schedule information.

**Live Demo**: https://flight-delay-predictor-zsfu8mj4f5xzppzhrrzxyt.streamlit.app/

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flight-delay-predictor-zsfu8mj4f5xzppzhrrzxyt.streamlit.app/)

The app sleeps after a period of inactivity, so the first load may take about 30 seconds to wake up.

![Flight Delay Predictor UI](docs/screenshots/desktop_1280_light.png)

---

## Problem

Travelers booking or planning a US domestic flight only know pre-departure schedule details (airline, origin, destination, date, scheduled departure time)—never post-departure operational signals like taxi-out time or departure delay. The goal is to estimate `P(ArrDelay >= 15 min)` **without any target leakage**, present well-calibrated probabilities, and explain the main risk drivers in plain language.

---

## Data

- **Source**: U.S. Department of Transportation, Bureau of Transportation Statistics (BTS) *Reporting Carrier On-Time Performance* (`1987_present`).
- **Period & Scale**: `2023-01-01` to `2024-12-31` (~13.7M completed (non-cancelled, non-diverted) flights across two full calendar years).
- **Filtering & Target**:
  - Dropped cancelled (`Cancelled == 1`), diverted (`Diverted == 1`), and null-`ArrDelay` records.
  - Binary target: `is_late = (ArrDelay >= 15)` (`Int8`).
  - Strictly excluded all post-departure columns (`DepDelay`, `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, `ActualElapsedTime`, `AirTime`, delay-cause breakdowns).

---

## Approach

```mermaid
flowchart LR
    subgraph Offline["Offline Pipeline (Batch)"]
        BTS["US BTS CSV/ZIP"] --> Ingest["ingest (clean Parquet)"]
        Ingest --> Splits["Chronological Split"]
        Splits --> Features["features (LOMO + Lookups)"]
        Features --> Train["train (LightGBM + LOMO Calibration)"]
        Train --> Artifacts["artifacts/ (model.lgb, lookups.json)"]
    end
    subgraph Online["Online Serving (FastAPI)"]
        Web["web/ (Vanilla HTML/CSS/JS)"] --> API["api/main.py (/predict)"]
        API --> Predict["predict (shared build_features)"]
        Artifacts --> Predict
    end
```

- **Zero Leakage Controls**: Automated contract tests assert `FEATURE_COLUMNS` has zero overlap with `BANNED_FEATURE_COLUMNS` and `FILTER_ONLY_COLUMNS`.
- **Chronological Splits**: Train (`2023-01..2024-06`), Validation (`2024-07..2024-09`), Holdout Test (`2024-10..2024-12`)—never random or shuffled splits.
- **Leave-One-Month-Out (LOMO) Encoding**: Training-set rate features (`airline`, `origin`, `dest`, `route`, `origin_hour`) are computed out-of-fold by month with Bayesian smoothing (`strength = 50.0`) so no row's own label leaks into its features.
- **Shared Feature Builder**: Both offline training and online serving call `flightdelay.features.build_features()`.
- **Themed Explanations**: `pred_contrib=True` log-odds contributions are summed across 4 human-friendly themes (`time_of_day`, `route_and_airports`, `airline`, `season_and_holidays`) and rendered into plain-English sentences.

---

## Results

Metrics below are populated automatically from `artifacts/metrics.json` via `scripts/update_readme_metrics.py`:

<!-- METRICS_START -->
| Model | ROC-AUC | PR-AUC | Brier | Log Loss | ECE | Brier Skill | Top-10% Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_constant` | 0.5000 | 0.1631 | 0.1388 | 0.4520 | 0.0473 | 0.0000 | 1.00x |
| `baseline_route_rate` | 0.5523 | 0.1887 | 0.1389 | 0.4510 | 0.0467 | -0.0012 | 1.28x |
| `baseline_logreg` | 0.6140 | 0.2237 | 0.1363 | 0.4406 | 0.0365 | 0.0178 | 1.59x |
| `lightgbm_raw` | 0.6186 | 0.2317 | 0.1337 | 0.4345 | 0.0188 | 0.0361 | 1.70x |
| `lightgbm_calibrated` | 0.6185 | 0.2307 | 0.1340 | 0.4353 | 0.0228 | 0.0340 | 1.70x |
<!-- METRICS_END -->

---

## Honest Limitations

- **Schedule-only ceiling**: Without live weather (METAR/TAF) or inbound-aircraft propagation, ROC-AUC remains below the `0.65` target on seasonally shifted out-of-time test months.
- **Seasonal drift**: Delay rates shift across winter/summer/holiday seasons between train, validation, and Q4 holdout test splits.
- **No weather or inbound-aircraft info**: Same-day convective weather and prior-leg aircraft delays are not modeled in v1.
- **US domestic only**: Covers US BTS reporting carriers and domestic routes only.
- **Historical patterns**: Estimates reflect 2023–2024 historical schedule patterns, not live airline operations.

---

## How to Run Locally (Windows)

```powershell
# 1. Install package & dev dependencies
python -m pip install -e ".[dev]"

# 2. Run linter & test suite
python -m ruff check .
python -m pytest -v

# 3. Serve the API + Web UI on port 7860
python -m uvicorn api.main:app --port 7860
```

See [docs/COMMANDS.md](docs/COMMANDS.md) for the full ingestion, feature, ablation, and training command sequence.

---

## Project Structure

```text
flight-delay-predictor/
├── api/                 # FastAPI service & static web mount
├── artifacts/           # Committed runtime artifacts (model.lgb, lookups.json, etc.)
├── deploy/              # GitHub & Hugging Face Spaces deployment guide
├── docs/                # SRS, Architecture, Contracts, API docs, Model Card, Screenshots
├── scripts/             # Holiday extension & README metrics automation
├── src/flightdelay/     # Core ML package (ingest, features, train, evaluate, predict)
├── tests/               # Automated pytest suite (33 tests)
├── web/                 # Zero-dependency HTML/CSS/JS frontend
├── Dockerfile           # Production container (python:3.11-slim, port 7860)
└── pyproject.toml       # Package & tool configuration
```

---

## Engineering Practices

- **33 automated tests** (`pytest`) covering leakage guardrails, ingestion, LOMO feature encoding, hand-computed metrics/ties, model roundtrip/label-shuffle sanity, runtime import isolation, FastAPI endpoints, and static web checks.
- **CI Pipeline**: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff check .` and `pytest -v` on Python 3.11 on every push and pull request.
- **Reproducibility**: Fixed random seeds, chronological split boundaries, and versioned runtime artifacts (`artifacts/train_config.json`).

---

## Future Work

- **Add 2022 BTS data** to capture broader multi-year seasonal cycles in training and validation.
- **Weather forecasts**: Integrate airport TAF/METAR forecast features for near-departure predictions.
- **Inbound-aircraft day-of mode**: Incorporate tail-number turnaround and prior-leg delay signals when querying within 6 hours of departure.

---

## Data Attribution

Flight data is sourced from the public U.S. Department of Transportation, Bureau of Transportation Statistics (BTS) [TranStats On-Time Performance](https://www.transtats.bts.gov/) database. See [NOTICE](NOTICE) and [LICENSE](LICENSE) (MIT).
