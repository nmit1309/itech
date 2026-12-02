# Bảng: đánh giá trên nhãn người (E-main, n = 217, 9 trận)

> **annotation=split_with_cross_review · TẠM THỜI** (hai người gán chia đôi rồi rà chéo: A dòng 1–150, B dòng 151–300; không có hai nhãn độc lập nên không có kappa; tạm thời tới khi gói mù được người ngoài A, B gán; file đã khóa vẫn mang cờ cũ `single_annotator=true`; Sửa đổi 3, `4b8845a`). Nguồn: `outputs/3.5b/metrics/metrics.csv`, `summary.csv`, `paired.csv`, `info.json`; tính từ dự đoán đã khóa `outputs/3.5b/preds/` (manifest sha256 `58bf109b2748881a…`) tại commit `5b9e762`. Đăng ký trước: `docs/eval_preregistration.md`, Sửa đổi 2 (`3d61db8`), Sửa đổi 3 (`4b8845a`). E-annA = E-careful, E-annB = E-fast trong file đã khóa.

Chỉ số chính: macro-F1 4 lớp; dự đoán `ambiguous` tính là sai. Không gộp seed.

## Model đã đăng ký (M1–M6)

| Model | seed | macro-F1 | CI theo trận | CI theo possession | acc | bal. acc | F1 PnR | F1 iso | F1 motion | F1 FB | đoán ambiguous |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M1_majority | 42 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 217 |
| M1_majority | 43 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 217 |
| M1_majority | 44 | 0.000 | [0.000, 0.000] | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 217 |
| **M1_majority** | mean ± sd | **0.000 ± 0.000** | | | 0.000 | 0.000 | | | | | |
| M2_xgboost_T_only | 42 | 0.357 | [0.315, 0.389] | [0.288, 0.421] | 0.369 | 0.316 | 0.194 | 0.232 | 0.580 | 0.422 | 51 |
| M2_xgboost_T_only | 43 | 0.350 | [0.307, 0.385] | [0.288, 0.407] | 0.382 | 0.314 | 0.233 | 0.049 | 0.622 | 0.495 | 72 |
| M2_xgboost_T_only | 44 | 0.345 | [0.303, 0.370] | [0.286, 0.403] | 0.392 | 0.321 | 0.077 | 0.212 | 0.616 | 0.474 | 47 |
| **M2_xgboost_T_only** | mean ± sd | **0.351 ± 0.006** | | | 0.381 | 0.317 | | | | | |
| M3_weak_rule | — | 0.331 | [0.269, 0.388] | [0.263, 0.397] | 0.290 | 0.281 | 0.396 | 0.136 | 0.465 | 0.328 | 98 |
| M4_xgboost_all21 | 42 | 0.492 | [0.443, 0.533] | [0.417, 0.556] | 0.461 | 0.440 | 0.460 | 0.275 | 0.648 | 0.585 | 59 |
| M4_xgboost_all21 | 43 | 0.476 | [0.421, 0.529] | [0.402, 0.541] | 0.442 | 0.426 | 0.471 | 0.245 | 0.628 | 0.561 | 64 |
| M4_xgboost_all21 | 44 | 0.504 | [0.443, 0.558] | [0.430, 0.570] | 0.465 | 0.455 | 0.485 | 0.314 | 0.614 | 0.602 | 57 |
| **M4_xgboost_all21** | mean ± sd | **0.491 ± 0.014** | | | 0.456 | 0.440 | | | | | |
| M5_xgboost_noncircular7 | 42 | 0.338 | [0.256, 0.405] | [0.276, 0.400] | 0.341 | 0.308 | 0.267 | 0.122 | 0.484 | 0.478 | 50 |
| M5_xgboost_noncircular7 | 43 | 0.397 | [0.327, 0.452] | [0.332, 0.458] | 0.401 | 0.366 | 0.116 | 0.448 | 0.515 | 0.510 | 33 |
| M5_xgboost_noncircular7 | 44 | 0.358 | [0.273, 0.429] | [0.293, 0.424] | 0.350 | 0.319 | 0.229 | 0.196 | 0.497 | 0.511 | 48 |
| **M5_xgboost_noncircular7** | mean ± sd | **0.364 ± 0.030** | | | 0.364 | 0.331 | | | | | |
| M6_lstm_resample32_h64_e40 | 42 | 0.379 | [0.321, 0.440] | [0.305, 0.449] | 0.341 | 0.323 | 0.360 | 0.296 | 0.500 | 0.361 | 71 |
| M6_lstm_resample32_h64_e40 | 43 | 0.385 | [0.334, 0.428] | [0.317, 0.453] | 0.359 | 0.347 | 0.447 | 0.170 | 0.556 | 0.368 | 75 |
| M6_lstm_resample32_h64_e40 | 44 | 0.407 | [0.364, 0.450] | [0.338, 0.474] | 0.373 | 0.362 | 0.442 | 0.269 | 0.578 | 0.338 | 72 |
| **M6_lstm_resample32_h64_e40** | mean ± sd | **0.390 ± 0.014** | | | 0.358 | 0.344 | | | | | |

Bootstrap theo trận: **9 cluster** (9 trận của E-main), 2000 lần, seed 20261111, percentile 95%. Với 9 cluster, CI theo trận có thể hẹp hơn thực tế.

## Baseline tham khảo (không huấn luyện, ngoài danh sách đăng ký)

| Model | seed | macro-F1 | CI theo trận | CI theo possession | acc | bal. acc | F1 PnR | F1 iso | F1 motion | F1 FB | đoán ambiguous |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B_suggested_tactic | — | 0.762 | [0.721, 0.795] | [0.704, 0.816] | 0.760 | 0.782 | 0.822 | 0.744 | 0.773 | 0.707 | 0 |
| B_majority_Emain | — | 0.141 | [0.122, 0.160] | [0.125, 0.158] | 0.392 | 0.250 | 0.000 | 0.000 | 0.563 | 0.000 | 0 |

- `B_suggested_tactic`: nhãn gợi ý Stage 2 mà người gán **đã thấy**. **Bị thổi phồng do lộ gợi ý**; không dùng làm mốc so sánh.
- `B_majority_Emain`: luôn đoán lớp đông nhất của E-main (motion_offense); dùng phân bố nhãn người.
- Chance theo phân bố lớp E-main: macro-F1 trung bình 0.249 (2,5–97,5%: 0.194–0.308; 2000 lần rút).

Bootstrap theo trận: **9 cluster** (9 trận của E-main), 2000 lần, seed 20261111, percentile 95%. Với 9 cluster, CI theo trận có thể hẹp hơn thực tế.

## Phân tích khám phá, không đăng ký trước

| Model | seed | macro-F1 | CI theo trận | CI theo possession | acc | bal. acc | F1 PnR | F1 iso | F1 motion | F1 FB | đoán ambiguous |
|---|---|---|---|---|---|---|---|---|---|---|---|
| X_xgboost_circular14 | 42 | 0.495 | [0.435, 0.556] | [0.421, 0.564] | 0.447 | 0.429 | 0.420 | 0.346 | 0.638 | 0.575 | 64 |
| X_xgboost_circular14 | 43 | 0.483 | [0.451, 0.506] | [0.408, 0.551] | 0.447 | 0.439 | 0.455 | 0.314 | 0.603 | 0.561 | 55 |
| X_xgboost_circular14 | 44 | 0.471 | [0.424, 0.512] | [0.400, 0.539] | 0.438 | 0.416 | 0.408 | 0.275 | 0.614 | 0.588 | 60 |
| **X_xgboost_circular14** | mean ± sd | **0.483 ± 0.012** | | | 0.444 | 0.428 | | | | | |
| X_lstm_raw_h64_e40 | 42 | 0.423 | [0.362, 0.470] | [0.346, 0.490] | 0.387 | 0.365 | 0.413 | 0.400 | 0.604 | 0.277 | 73 |
| X_lstm_raw_h64_e40 | 43 | 0.412 | [0.365, 0.446] | [0.336, 0.481] | 0.387 | 0.363 | 0.396 | 0.302 | 0.579 | 0.371 | 63 |
| X_lstm_raw_h64_e40 | 44 | 0.376 | [0.302, 0.431] | [0.301, 0.443] | 0.327 | 0.307 | 0.337 | 0.275 | 0.511 | 0.382 | 85 |
| **X_lstm_raw_h64_e40** | mean ± sd | **0.404 ± 0.025** | | | 0.367 | 0.345 | | | | | |

Bootstrap theo trận: **9 cluster** (9 trận của E-main), 2000 lần, seed 20261111, percentile 95%. Với 9 cluster, CI theo trận có thể hẹp hơn thực tế.

## So sánh cặp (bootstrap theo trận, ghép cặp; A − B trên macro-F1 trung bình 3 seed)

Bản đăng ký không liệt kê phép so cặp. Các cặp dưới đây lấy theo prompt 3.5b B3/B4; hai cặp cuối là khám phá.

| loại | A | B | tập | A − B | CI 95% | P(Δ ≤ 0) |
|---|---|---|---|---|---|---|
| prompt_B3 | M2_xgboost_T_only | M3_weak_rule | E-main | +0.019 | [-0.047, +0.083] | 0.272 |
| prompt_B3 | M2_xgboost_T_only | M3_weak_rule | E-annA | -0.005 | [-0.098, +0.101] | 0.481 |
| prompt_B3 | M2_xgboost_T_only | M3_weak_rule | E-annB | +0.050 | [-0.039, +0.145] | 0.131 |
| prompt_B3 | M4_xgboost_all21 | M3_weak_rule | E-main | +0.159 | [+0.070, +0.239] | 0.000 |
| prompt_B3 | M4_xgboost_all21 | M3_weak_rule | E-annA | +0.120 | [+0.003, +0.226] | 0.023 |
| prompt_B3 | M4_xgboost_all21 | M3_weak_rule | E-annB | +0.197 | [+0.076, +0.320] | 0.001 |
| prompt_B3 | M5_xgboost_noncircular7 | M3_weak_rule | E-main | +0.033 | [-0.029, +0.087] | 0.129 |
| prompt_B3 | M5_xgboost_noncircular7 | M3_weak_rule | E-annA | -0.065 | [-0.147, +0.033] | 0.909 |
| prompt_B3 | M5_xgboost_noncircular7 | M3_weak_rule | E-annB | +0.106 | [+0.030, +0.181] | 0.003 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M3_weak_rule | E-main | +0.059 | [-0.002, +0.118] | 0.031 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M3_weak_rule | E-annA | +0.022 | [-0.074, +0.102] | 0.286 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M3_weak_rule | E-annB | +0.095 | [+0.008, +0.193] | 0.018 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M4_xgboost_all21 | E-main | -0.100 | [-0.144, -0.050] | 1.000 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M4_xgboost_all21 | E-annA | -0.098 | [-0.193, +0.009] | 0.964 |
| prompt_B3 | M6_lstm_resample32_h64_e40 | M4_xgboost_all21 | E-annB | -0.102 | [-0.165, -0.033] | 0.999 |
| prompt_B3 | M4_xgboost_all21 | M5_xgboost_noncircular7 | E-main | +0.126 | [+0.043, +0.212] | 0.001 |
| prompt_B3 | M4_xgboost_all21 | M5_xgboost_noncircular7 | E-annA | +0.185 | [+0.106, +0.253] | 0.000 |
| prompt_B3 | M4_xgboost_all21 | M5_xgboost_noncircular7 | E-annB | +0.091 | [-0.043, +0.227] | 0.069 |
| exploratory | X_xgboost_circular14 | M5_xgboost_noncircular7 | E-main | +0.119 | [+0.043, +0.204] | 0.001 |
| exploratory | X_xgboost_circular14 | M5_xgboost_noncircular7 | E-annA | +0.160 | [+0.073, +0.253] | 0.001 |
| exploratory | X_xgboost_circular14 | M5_xgboost_noncircular7 | E-annB | +0.100 | [-0.036, +0.241] | 0.060 |
| exploratory | X_lstm_raw_h64_e40 | M6_lstm_resample32_h64_e40 | E-main | +0.013 | [-0.021, +0.045] | 0.251 |
| exploratory | X_lstm_raw_h64_e40 | M6_lstm_resample32_h64_e40 | E-annA | +0.026 | [-0.051, +0.077] | 0.223 |
| exploratory | X_lstm_raw_h64_e40 | M6_lstm_resample32_h64_e40 | E-annB | +0.008 | [-0.052, +0.060] | 0.434 |

Bootstrap theo trận: **9 cluster** (9 trận của E-main), 2000 lần, seed 20261111, percentile 95%. Với 9 cluster, CI theo trận có thể hẹp hơn thực tế.

## Độ nhạy theo tập (macro-F1 trung bình seed)

| Model | E-main (n=217, 9 trận) | E-annA (n=102, 9 trận) | E-annB (n=115, 9 trận) | E-unseen (n=78, 9 trận) | E-main_val_games (n=56, 2 trận) | all229_5class (n=229, 9 trận) |
|---|---|---|---|---|---|---|
| M1_majority | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.020 |
| M2_xgboost_T_only | 0.351 | 0.365 | 0.350 | 0.401 | 0.375 | 0.301 |
| M3_weak_rule | 0.331 | 0.370 | 0.300 | 0.384 | 0.354 | 0.297 |
| M4_xgboost_all21 | 0.491 | 0.490 | 0.497 | 0.466 | 0.438 | 0.437 |
| M5_xgboost_noncircular7 | 0.364 | 0.305 | 0.406 | 0.353 | 0.351 | 0.323 |
| M6_lstm_resample32_h64_e40 | 0.390 | 0.392 | 0.395 | 0.432 | 0.380 | 0.346 |
| X_xgboost_circular14 | 0.483 | 0.465 | 0.506 | 0.450 | 0.417 | 0.428 |
| X_lstm_raw_h64_e40 | 0.404 | 0.418 | 0.403 | 0.418 | 0.446 | 0.363 |
| B_suggested_tactic | 0.762 | 0.687 | 0.819 | 0.699 | 0.747 | 0.591 |
| B_majority_Emain | 0.141 | 0.160 | 0.122 | 0.121 | 0.122 | 0.108 |

E-all-matched trùng E-main (Sửa đổi 2). `all229_5class` là chỉ số phụ 5 lớp (unclear ↔ ambiguous). E-unseen chỉ báo, không diễn giải theo lớp. `E-main_val_games` chỉ có 2 trận.

