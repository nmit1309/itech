# Bảng khám phá 3.5c (thiết kế sau khi thấy kết quả 3.5b)

> Nguồn: `scripts/analysis_35c.py --out outputs/3.5c/run1` (gitignore), chạy tại commit sạch `79249f9`; chép nguyên văn `outputs/3.5c/run1/tables_35c.md`. Tên tập con theo Sửa đổi 3 (E-annA = E-careful, E-annB = E-fast trong file đã khóa).

> KHÁM PHÁ, thiết kế sau khi thấy kết quả 3.5b · annotation=split_with_cross_review · TẠM THỜI · tính từ 23 file dự đoán đã khóa, không gọi model
> git: `79249f9e335110d07c7f62186bdeff6956ee3f82` · preds manifest sha256 `58bf109b2748881a…`

### 1a · E-main

| model | n_mean | coverage_mean | n_committed_mean | macro_f1_committed_mean | macro_f1_committed_std | macro_f1_registered_mean | macro_f1_forced_mean | macro_f1_forced_std | forced_defined_share_mean | macro_f1_forced_defined_only_mean | f1_isolation_registered_mean | f1_isolation_forced_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_majority | 217.000 | 0.000 | 0.000 |  |  | 0.000 | 0.076 | 0.000 | 1.000 | 0.076 | 0.000 | 0.000 |
| M2_xgboost_T_only | 217.000 | 0.739 | 160.333 | 0.413 | 0.018 | 0.351 | 0.400 | 0.038 | 1.000 | 0.400 | 0.164 | 0.345 |
| M3_weak_rule | 217.000 | 0.548 | 119.000 | 0.486 |  | 0.331 | 0.331 |  | 0.548 | 0.486 | 0.136 | 0.136 |
| M4_xgboost_all21 | 217.000 | 0.724 | 157.000 | 0.608 | 0.009 | 0.491 | 0.530 | 0.011 | 1.000 | 0.530 | 0.278 | 0.393 |
| M5_xgboost_noncircular7 | 217.000 | 0.799 | 173.333 | 0.412 | 0.023 | 0.364 | 0.430 | 0.005 | 1.000 | 0.430 | 0.255 | 0.385 |
| M6_lstm_resample32_h64_e40 | 217.000 | 0.665 | 144.333 | 0.500 | 0.021 | 0.390 | 0.454 | 0.015 | 1.000 | 0.454 | 0.245 | 0.401 |
| X_xgboost_circular14 | 217.000 | 0.725 | 157.333 | 0.595 | 0.021 | 0.483 | 0.535 | 0.011 | 1.000 | 0.535 | 0.311 | 0.437 |
| X_lstm_raw_h64_e40 | 217.000 | 0.661 | 143.333 | 0.525 | 0.018 | 0.404 | 0.464 | 0.028 | 1.000 | 0.464 | 0.325 | 0.398 |

### 1a · E-annA

| model | n_mean | coverage_mean | n_committed_mean | macro_f1_committed_mean | macro_f1_committed_std | macro_f1_registered_mean | macro_f1_forced_mean | macro_f1_forced_std | forced_defined_share_mean | macro_f1_forced_defined_only_mean | f1_isolation_registered_mean | f1_isolation_forced_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_majority | 102.000 | 0.000 | 0.000 |  |  | 0.000 | 0.064 | 0.000 | 1.000 | 0.064 | 0.000 | 0.000 |
| M2_xgboost_T_only | 102.000 | 0.722 | 73.667 | 0.428 | 0.007 | 0.365 | 0.440 | 0.055 | 1.000 | 0.440 | 0.162 | 0.432 |
| M3_weak_rule | 102.000 | 0.520 | 53.000 | 0.575 |  | 0.370 | 0.370 |  | 0.520 | 0.575 | 0.154 | 0.154 |
| M4_xgboost_all21 | 102.000 | 0.712 | 72.667 | 0.608 | 0.027 | 0.490 | 0.499 | 0.010 | 1.000 | 0.499 | 0.265 | 0.330 |
| M5_xgboost_noncircular7 | 102.000 | 0.817 | 83.333 | 0.332 | 0.049 | 0.305 | 0.356 | 0.056 | 1.000 | 0.356 | 0.225 | 0.263 |
| M6_lstm_resample32_h64_e40 | 102.000 | 0.673 | 68.667 | 0.500 | 0.022 | 0.392 | 0.456 | 0.039 | 1.000 | 0.456 | 0.230 | 0.361 |
| X_xgboost_circular14 | 102.000 | 0.712 | 72.667 | 0.581 | 0.027 | 0.465 | 0.526 | 0.011 | 1.000 | 0.526 | 0.282 | 0.412 |
| X_lstm_raw_h64_e40 | 102.000 | 0.667 | 68.000 | 0.566 | 0.046 | 0.418 | 0.499 | 0.060 | 1.000 | 0.499 | 0.254 | 0.343 |

### 1a · E-annB

| model | n_mean | coverage_mean | n_committed_mean | macro_f1_committed_mean | macro_f1_committed_std | macro_f1_registered_mean | macro_f1_forced_mean | macro_f1_forced_std | forced_defined_share_mean | macro_f1_forced_defined_only_mean | f1_isolation_registered_mean | f1_isolation_forced_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_majority | 115.000 | 0.000 | 0.000 |  |  | 0.000 | 0.086 | 0.000 | 1.000 | 0.086 | 0.000 | 0.000 |
| M2_xgboost_T_only | 115.000 | 0.754 | 86.667 | 0.410 | 0.038 | 0.350 | 0.372 | 0.027 | 1.000 | 0.372 | 0.174 | 0.255 |
| M3_weak_rule | 115.000 | 0.574 | 66.000 | 0.429 |  | 0.300 | 0.300 |  | 0.574 | 0.429 | 0.111 | 0.111 |
| M4_xgboost_all21 | 115.000 | 0.733 | 84.333 | 0.610 | 0.024 | 0.497 | 0.560 | 0.012 | 1.000 | 0.560 | 0.294 | 0.469 |
| M5_xgboost_noncircular7 | 115.000 | 0.783 | 90.000 | 0.482 | 0.004 | 0.406 | 0.491 | 0.046 | 1.000 | 0.491 | 0.289 | 0.511 |
| M6_lstm_resample32_h64_e40 | 115.000 | 0.658 | 75.667 | 0.507 | 0.049 | 0.395 | 0.455 | 0.011 | 1.000 | 0.455 | 0.260 | 0.443 |
| X_xgboost_circular14 | 115.000 | 0.736 | 84.667 | 0.619 | 0.024 | 0.506 | 0.550 | 0.026 | 1.000 | 0.550 | 0.346 | 0.469 |
| X_lstm_raw_h64_e40 | 115.000 | 0.655 | 75.333 | 0.516 | 0.031 | 0.403 | 0.446 | 0.005 | 1.000 | 0.446 | 0.409 | 0.458 |

### 1a · paired bootstrap theo trận (9 cluster)

| subset | variant | diff | ci_lo | ci_hi | p_le_0 | n | n_units |
|---|---|---|---|---|---|---|---|
| E-main | registered (ambiguous = sai), tái lập 3.5b | 0.159 | 0.070 | 0.239 | 0.000 | 217 | 9 |
| E-main | ép chọn; M3 không xác định = sai | 0.199 | 0.123 | 0.270 | 0.000 | 217 | 9 |
| E-main | ép chọn; chỉ possession M3 xác định | 0.028 | -0.042 | 0.104 | 0.248 | 119 | 9 |
| E-annA | registered (ambiguous = sai), tái lập 3.5b | 0.120 | 0.003 | 0.226 | 0.023 | 102 | 9 |
| E-annA | ép chọn; M3 không xác định = sai | 0.130 | 0.014 | 0.232 | 0.014 | 102 | 9 |
| E-annA | ép chọn; chỉ possession M3 xác định | -0.064 | -0.166 | 0.067 | 0.821 | 53 | 9 |
| E-annB | registered (ambiguous = sai), tái lập 3.5b | 0.197 | 0.076 | 0.320 | 0.001 | 115 | 9 |
| E-annB | ép chọn; M3 không xác định = sai | 0.260 | 0.153 | 0.368 | 0.000 | 115 | 9 |
| E-annB | ép chọn; chỉ possession M3 xác định | 0.095 | 0.011 | 0.196 | 0.013 | 66 | 9 |

### 1b · all21 − noncircular7

| subset | kind | diff | ci_lo | ci_hi | p_le_0 | n | n_units |
|---|---|---|---|---|---|---|---|
| E-main | đăng ký (M4 − M5) | 0.126 | 0.043 | 0.212 | 0.001 | 217 | 9 |
| E-main | khám phá | 0.119 | 0.043 | 0.204 | 0.001 | 217 | 9 |
| E-annA | đăng ký (M4 − M5) | 0.185 | 0.106 | 0.253 | 0.000 | 102 | 9 |
| E-annA | khám phá | 0.160 | 0.073 | 0.253 | 0.001 | 102 | 9 |
| E-annB | đăng ký (M4 − M5) | 0.091 | -0.043 | 0.227 | 0.069 | 115 | 9 |
| E-annB | khám phá | 0.100 | -0.036 | 0.241 | 0.060 | 115 | 9 |

### 1c · test weak (B0) vs E-main

| model | seed | weak_test_macro_f1 | emain_macro_f1 | rank_weak | rank_emain |
|---|---|---|---|---|---|
| M1_majority | 42 | 0.123 | 0.000 | 19 | 19 |
| M1_majority | 43 | 0.123 | 0.000 | 19 | 19 |
| M1_majority | 44 | 0.123 | 0.000 | 19 | 19 |
| M2_xgboost_T_only | 42 | 0.275 | 0.357 | 16 | 15 |
| M2_xgboost_T_only | 43 | 0.283 | 0.350 | 15 | 16 |
| M2_xgboost_T_only | 44 | 0.262 | 0.345 | 18 | 17 |
| M4_xgboost_all21 | 42 | 0.509 | 0.492 | 7 | 3 |
| M4_xgboost_all21 | 43 | 0.496 | 0.476 | 9 | 5 |
| M4_xgboost_all21 | 44 | 0.484 | 0.504 | 12 | 1 |
| M5_xgboost_noncircular7 | 42 | 0.330 | 0.338 | 13 | 18 |
| M5_xgboost_noncircular7 | 43 | 0.263 | 0.397 | 17 | 10 |
| M5_xgboost_noncircular7 | 44 | 0.318 | 0.358 | 14 | 14 |
| M6_lstm_resample32_h64_e40 | 42 | 0.536 | 0.379 | 6 | 12 |
| M6_lstm_resample32_h64_e40 | 43 | 0.566 | 0.385 | 4 | 11 |
| M6_lstm_resample32_h64_e40 | 44 | 0.566 | 0.407 | 3 | 9 |
| X_xgboost_circular14 | 42 | 0.488 | 0.495 | 11 | 2 |
| X_xgboost_circular14 | 43 | 0.497 | 0.483 | 8 | 4 |
| X_xgboost_circular14 | 44 | 0.490 | 0.471 | 10 | 6 |
| X_lstm_raw_h64_e40 | 42 | 0.567 | 0.423 | 2 | 7 |
| X_lstm_raw_h64_e40 | 43 | 0.540 | 0.412 | 5 | 8 |
| X_lstm_raw_h64_e40 | 44 | 0.570 | 0.376 | 1 | 13 |

```
{
 "all_21": {
  "n_points": 21,
  "spearman": 0.58203125,
  "ci_lo": 0.08194153148140228,
  "ci_hi": 0.8417026612539467,
  "bootstrap_unit": "model x seed point",
  "n_valid_reps": 2000
 },
 "without_M1": {
  "n_points": 18,
  "spearman": 0.33746130030959753,
  "ci_lo": -0.27655496998562684,
  "ci_hi": 0.6726640092698867,
  "bootstrap_unit": "model x seed point",
  "n_valid_reps": 2000
 }
}
```
