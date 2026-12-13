# Model Card — Flight Delay Predictor

## 1. Overview & Intended Use
- **Task**: Predict $\mathbb{P}(\text{ArrDelay} \ge 15\text{ min})$ from pre-departure schedule and historical lookup features.
- **Intended Use**: Pre-departure flight delay risk estimation for US domestic commercial flights; educational/portfolio ML system.
- **Config**: `default` | **Seed**: `42`
- **Chosen Config**: `C:\flight-delay-predictor\artifacts\chosen_config.json`
- **Evaluation Policy**: Test set was evaluated once, after model selection on validation.

## 2. Data Period, Size & Chronological Splits
- **Train**: 2023-01-01 to 2024-06-30 (10,146,806 rows)
- **Validation**: 2024-07-01 to 2024-09-30 (1,796,492 rows)
- **Test (Holdout)**: 2024-10-01 to 2024-12-31 (1,765,261 rows)

## 3. Feature List
`month`, `day_of_week`, `is_weekend`, `days_to_nearest_holiday`, `crs_dep_hour`, `crs_arr_hour`, `crs_elapsed_time`, `distance`, `airline`, `origin`, `dest`, `airline_late_rate`, `origin_late_rate`, `dest_late_rate`, `route_late_rate`, `origin_hour_late_rate`, `origin_hour_volume`

## 4. Test Set Metrics (Baselines vs LightGBM)

| Model | ROC-AUC | PR-AUC | Brier | Log Loss | ECE | Brier Skill | Top-10% Lift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_constant | 0.5000 | 0.1631 | 0.1388 | 0.4520 | 0.0473 | 0.0000 | 1.00x |
| baseline_route_rate | 0.5523 | 0.1887 | 0.1389 | 0.4510 | 0.0467 | -0.0012 | 1.28x |
| baseline_logreg | 0.6140 | 0.2237 | 0.1363 | 0.4406 | 0.0365 | 0.0178 | 1.59x |
| lightgbm_raw | 0.6186 | 0.2317 | 0.1337 | 0.4345 | 0.0188 | 0.0361 | 1.70x |
| lightgbm_calibrated | 0.6185 | 0.2307 | 0.1340 | 0.4353 | 0.0228 | 0.0340 | 1.70x |

## 5. Calibration Summary
- **Chosen Method**: `identity`
- **Decision**: Rejected: LOMO validation did not improve both mean ECE (0.0340 -> 0.0423) and mean Brier (0.1618 -> 0.1632); using identity calibrator.
- **Test Raw**: Brier=0.1337, ECE=0.0188
- **Test Isotonic Candidate**: Brier=0.1340, ECE=0.0228

## 6. Per-Test-Month Breakdown

| Month | Rows | Late Rate | ROC-AUC | ECE |
| --- | ---: | ---: | ---: | ---: |
| `2024-10` | 608,514 | 13.20% | 0.6413 | 0.0234 |
| `2024-11` | 571,918 | 14.67% | 0.6109 | 0.0170 |
| `2024-12` | 584,829 | 21.16% | 0.6064 | 0.0552 |

## 7. Seasonal Drift
- **Train Late Rate**: 21.04%
- **Validation Late Rate**: 23.01%
- **Test Late Rate**: 16.31%

## 8. Results vs SRS Targets

| Metric | Target | Actual | Status |
| --- | --- | ---: | --- |
| ROC-AUC | >= 0.65 (stretch 0.70) | 0.6186 | FAIL |
| Calibration ECE | < 0.03 | 0.0188 | PASS |
| Brier Skill Score | > 0 | 0.0361 | PASS |
| Top-Decile Lift | > 1.5x | 1.6994 | PASS |

## 9. Top Features by Gain

- `origin_hour_late_rate`: 1,684,752.3
- `month`: 682,689.2
- `airline`: 524,298.6
- `origin`: 425,712.1
- `dest`: 367,177.9
- `airline_late_rate`: 233,842.5
- `route_late_rate`: 185,035.2
- `day_of_week`: 144,387.4
- `days_to_nearest_holiday`: 118,821.3
- `crs_dep_hour`: 109,673.0

## 10. Subgroup Slice Results (Test Set, >= 1,000 rows)

### By `airline`

| Slice | Rows | Late Rate | ROC-AUC |
| --- | ---: | ---: | ---: |
| `WN` | 345,055 | 15.19% | 0.6675 |
| `DL` | 252,179 | 13.45% | 0.6086 |
| `AA` | 238,747 | 18.22% | 0.6229 |
| `OO` | 198,233 | 18.06% | 0.5765 |
| `UA` | 194,660 | 15.83% | 0.6231 |
| `YX` | 81,385 | 12.93% | 0.5964 |
| `MQ` | 67,289 | 14.54% | 0.5930 |
| `OH` | 61,241 | 18.77% | 0.5787 |
| `AS` | 59,439 | 18.56% | 0.6123 |
| `B6` | 58,764 | 20.43% | 0.6321 |
| `NK` | 58,667 | 17.06% | 0.6180 |
| `F9` | 51,785 | 23.70% | 0.6196 |
| `9E` | 50,080 | 12.46% | 0.5475 |
| `G4` | 28,188 | 19.82% | 0.6307 |
| `HA` | 19,549 | 13.07% | 0.6287 |

### By `dep_hour_bucket`

| Slice | Rows | Late Rate | ROC-AUC |
| --- | ---: | ---: | ---: |
| `morning (06-11)` | 690,595 | 12.17% | 0.6044 |
| `afternoon (12-17)` | 630,275 | 18.37% | 0.5836 |
| `evening (18-23)` | 389,091 | 21.40% | 0.5802 |
| `night (00-05)` | 55,300 | 8.87% | 0.6174 |

### By `month`

| Slice | Rows | Late Rate | ROC-AUC |
| --- | ---: | ---: | ---: |
| `10` | 608,514 | 13.20% | 0.6413 |
| `12` | 584,829 | 21.16% | 0.6064 |
| `11` | 571,918 | 14.67% | 0.6109 |

## 11. Limitations
- **No live weather**: Uses monthly/historical airport baselines rather than METAR/TAF forecasts.
- **No prior-flight / tail-number propagation**: Does not track inbound aircraft delays at inference time.
- **Schedule-only**: Uses pre-departure scheduled fields and static training lookups.
- **Scope**: US domestic commercial flights from 2023–2024 BTS On-Time data only.

## 12. Process Note
- The feature-ablation and hyperparameter selection rule is fixed in code (`src/flightdelay/train/ablate.py`), and the end-to-end pipeline was run more than once during development and verification.
