# Feature Ablation & Hyperparameter Search (Validation Only)

- **Config**: `default`
- **Training Subsample**: 2,000,000 / 10,146,806 rows (scored on full validation split: 1,796,492 rows)
- **Selection Rule**: Pick the LightGBM variant with the fewest features whose validation ROC-AUC is within `0.001` of the best, tie-breaking by lower validation ECE.
- **Test Set Access**: None (`features_test.parquet` is never read).

## 1. Feature Ablation Variants (Validation Set)

| Variant | Features | ROC-AUC | PR-AUC | Brier | ECE | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `a_all_18` | 18 | 0.6923 | 0.3934 | 0.1626 | 0.0156 | 35.32 |
| `b_drop_day_of_month` | 17 | 0.6920 | 0.3909 | 0.1627 | 0.0155 | 35.30 |
| `c_drop_raw_airports` | 16 | 0.6885 | 0.3845 | 0.1635 | 0.0173 | 28.29 |
| `d_drop_raw_cats` | 15 | 0.6889 | 0.3846 | 0.1634 | 0.0161 | 26.32 |
| `e_rate_and_calendar_only` | 11 | 0.6850 | 0.3799 | 0.1641 | 0.0179 | 19.74 |
| `f_drop_dom_and_raw_airports` | 15 | 0.6893 | 0.3843 | 0.1633 | 0.0161 | 27.36 |
| `g_logistic_regression` | 18 | 0.6627 | 0.3512 | 0.1682 | 0.0300 | 7.59 |

## 2. Seeded Random Search on `b_drop_day_of_month` (Validation Set)

| Trial | `num_leaves` | `min_data_in_leaf` | `feature_fraction` | `lambda_l2` | `learning_rate` | ROC-AUC | PR-AUC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `trial_01` | 31 | 1000 | 0.8 | 25.0 | 0.05 | 0.6924 | 0.3919 | 0.1626 | 0.0152 |
| `trial_02` | 127 | 200 | 1.0 | 10.0 | 0.03 | 0.6926 | 0.3922 | 0.1625 | 0.0147 |
| `trial_03` | 63 | 1000 | 1.0 | 50.0 | 0.08 | 0.6932 | 0.3927 | 0.1624 | 0.0147 |
| `trial_04` | 127 | 500 | 0.6 | 50.0 | 0.05 | 0.6924 | 0.3910 | 0.1627 | 0.0157 |
| `trial_05` | 63 | 500 | 0.6 | 50.0 | 0.08 | 0.6923 | 0.3906 | 0.1627 | 0.0155 |
| `trial_06` | 63 | 500 | 1.0 | 25.0 | 0.05 | 0.6926 | 0.3910 | 0.1626 | 0.0155 |
| `trial_07` | 63 | 200 | 0.6 | 25.0 | 0.08 | 0.6915 | 0.3902 | 0.1628 | 0.0151 |
| `trial_08` | 31 | 1000 | 1.0 | 10.0 | 0.05 | 0.6931 | 0.3934 | 0.1624 | 0.0147 |
| `trial_09` | 31 | 1000 | 1.0 | 25.0 | 0.03 | 0.6927 | 0.3929 | 0.1625 | 0.0146 |
| `trial_10` | 127 | 500 | 1.0 | 50.0 | 0.08 | 0.6925 | 0.3932 | 0.1625 | 0.0146 |

## 3. Chosen Configuration & Justification

- **Best Variant**: `b_drop_day_of_month` (17 features)
- **Validation Metrics**: ROC-AUC=0.6932, PR-AUC=0.3927, Brier=0.1624, ECE=0.0147
- **Features**: `month`, `day_of_week`, `is_weekend`, `days_to_nearest_holiday`, `crs_dep_hour`, `crs_arr_hour`, `crs_elapsed_time`, `distance`, `airline`, `origin`, `dest`, `airline_late_rate`, `origin_late_rate`, `dest_late_rate`, `route_late_rate`, `origin_hour_late_rate`, `origin_hour_volume`

We selected `b_drop_day_of_month` after comparing all feature-ablation variants (a–g) and 10 regularized LightGBM random-search trials strictly on the validation split. Regularization (`min_data_in_leaf=1000`, `lambda_l2=50.0`, `cat_smooth=50.0`) combined with early stopping prevents memorizing high-cardinality airport/day-of-month noise while maximizing out-of-time validation ROC-AUC and preserving calibrated probability estimates.
