# 3.5b B0: huấn luyện lại M1–M6 (WEAK-LABEL ONLY cho mọi macro-F1)

Sinh bởi `scripts/check_b0_retrain.py`; chỉ đọc kết quả đã lưu, không nạp model, không đọc nhãn tay.

## Macro-F1 trên test nhãn weak (C5), cũ (3.5b-prep) và mới (B0)

| Model | seed | cũ | mới | mới − cũ |
|---|---|---|---|---|
| M1 majority all21 | 42 | 0.1233 | 0.1233 | +0.0000 |
| M1 majority all21 | 43 | 0.1233 | 0.1233 | +0.0000 |
| M1 majority all21 | 44 | 0.1233 | 0.1233 | +0.0000 |
| M2 xgboost T_only | 42 | 0.2759 | 0.2752 | -0.0007 |
| M2 xgboost T_only | 43 | 0.2676 | 0.2829 | +0.0153 |
| M2 xgboost T_only | 44 | 0.2583 | 0.2618 | +0.0034 |
| M4 xgboost all21 | 42 | 0.5113 | 0.5087 | -0.0026 |
| M4 xgboost all21 | 43 | 0.5012 | 0.4965 | -0.0047 |
| M4 xgboost all21 | 44 | 0.5068 | 0.4838 | -0.0231 |
| M5 xgboost noncircular7 | 42 | 0.3149 | 0.3298 | +0.0149 |
| M5 xgboost noncircular7 | 43 | 0.3231 | 0.2630 | -0.0600 |
| M5 xgboost noncircular7 | 44 | 0.3278 | 0.3175 | -0.0103 |
| xgboost circular14 (khám phá) xgboost circular14 | 42 | 0.4686 | 0.4882 | +0.0195 |
| xgboost circular14 (khám phá) xgboost circular14 | 43 | 0.4788 | 0.4972 | +0.0184 |
| xgboost circular14 (khám phá) xgboost circular14 | 44 | 0.4704 | 0.4903 | +0.0199 |
| M6 lstm resample32 h64 | 42 | 0.5611 (best 13/18) | 0.5356 (best 10/15) | -0.0255 |
| M6 lstm resample32 h64 | 43 | 0.6002 (best 23/28) | 0.5663 (best 27/32) | -0.0339 |
| M6 lstm resample32 h64 | 44 | 0.5589 (best 23/28) | 0.5664 (best 25/30) | +0.0075 |

| Model | cũ mean ± sd | mới mean ± sd | Δ mean |
|---|---|---|---|
| M1 | 0.1233 ± 0.0000 | 0.1233 ± 0.0000 | +0.0000 |
| M2 | 0.2673 ± 0.0088 | 0.2733 ± 0.0107 | +0.0060 |
| M4 | 0.5064 ± 0.0050 | 0.4963 ± 0.0125 | -0.0101 |
| M5 | 0.3219 ± 0.0065 | 0.3035 ± 0.0355 | -0.0185 |
| xgboost circular14 (khám phá) | 0.4726 ± 0.0054 | 0.4919 ± 0.0047 | +0.0193 |
| M6 | 0.5734 ± 0.0232 | 0.5561 ± 0.0177 | -0.0173 |

M3 (luật weak) không huấn luyện nên không có số mới. sd là ddof=1.

## Kiểm tra không rò (`manual_eval.check_not_in_training`)

- Possession khớp của bảng đã gán (kể cả unclear): 229.
- E-main = E-all-matched (khớp, không unclear): 217, theo lớp {'pick_and_roll': 39, 'isolation': 40, 'motion_offense': 85, 'fast_break': 53}, 9 trận.

| Run | commit | train | val | E-main trong train/val | 229 khớp trong train/val | kết quả |
|---|---|---|---|---|---|---|
| C5_majority_all21_s42 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_majority_all21_s43 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_majority_all21_s44 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_T_only_s42 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_T_only_s43 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_T_only_s44 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_all21_s42 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_all21_s43 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_all21_s44 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_noncircular7_s42 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_noncircular7_s43 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_xgboost_noncircular7_s44 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_lstm_resample32_h64_e40_s42 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_lstm_resample32_h64_e40_s43 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |
| C5_lstm_resample32_h64_e40_s44 | c26daedc5e425ff90bf27629a4a7c288bab1cf3b | 7938 | 1786 | 0 | 0 | qua |

## Hash checkpoint (sha256)

| Run | file | sha256 |
|---|---|---|
| C5_majority_all21_s42 | model.pkl | `99cef2b2c361c8e69746f1a74756788035465a5e99e6e4f9f7c943f4dd51e283` |
| C5_majority_all21_s43 | model.pkl | `99cef2b2c361c8e69746f1a74756788035465a5e99e6e4f9f7c943f4dd51e283` |
| C5_majority_all21_s44 | model.pkl | `99cef2b2c361c8e69746f1a74756788035465a5e99e6e4f9f7c943f4dd51e283` |
| C5_xgboost_T_only_s42 | model.pkl | `724150eb9651432ecd0e8bbe00a0bd7893de25626a15beb2928d04af1c5a7547` |
| C5_xgboost_T_only_s43 | model.pkl | `6dc23c73516321ae41dd280a615cdb758c993554b1174163abb290630ceafae2` |
| C5_xgboost_T_only_s44 | model.pkl | `89c911bcef3a0b4bb165b7fde5afa050cc6faa6910a424713206bfdd4fc788b9` |
| C5_xgboost_all21_s42 | model.pkl | `2301e7592377618a842d8b5e8433887b0e5ecec182d0deb796fbea98088308ad` |
| C5_xgboost_all21_s43 | model.pkl | `baffd1b10f77d6006192e452647a4d7a03640e1a8e6df95a7fb3e9c3a9773d76` |
| C5_xgboost_all21_s44 | model.pkl | `c0d1284416c253e1709f3e9c75d6e21cdc1615765d2391a01c4615039e8cd866` |
| C5_xgboost_noncircular7_s42 | model.pkl | `c7ec64fc6f16d6b31e17d9e1cab18ca8f0da165912364c55aaeee930f63ea509` |
| C5_xgboost_noncircular7_s43 | model.pkl | `eb6f67fab65afb64be4e7b3f80293ff7d0684174949f3f5f3fff7ca131bbc2b5` |
| C5_xgboost_noncircular7_s44 | model.pkl | `0f44693b3e5446d536e184338735386095d7e096f2706013e291387c0dbd164e` |
| C5_lstm_resample32_h64_e40_s42 | best.pt | `dd47328d9320bb7db35b36139a9899da31f4b36557886eb671db4b746a97a3f2` |
| C5_lstm_resample32_h64_e40_s43 | best.pt | `9cb7861ff443de2aed02363b8ed6b2777ab4187fc65a5f6eedc68aa5d756ff6e` |
| C5_lstm_resample32_h64_e40_s44 | best.pt | `5a291e1618ed4ef37824cc443766c68b85276cba331268865da71d3d86d26a79` |

