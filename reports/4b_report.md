# Giai đoạn 4B: dashboard nhiều trang và lớp LLM (báo cáo tổng kết, KHÁM PHÁ)

Nhánh `stage4-dashboard`, 06/12–09/12/2026. Không merge vào `smartcoach-model`. Dashboard chỉ đọc artifact đã đóng băng: không huấn luyện lại, không gọi `predict`, không tính SHAP mới. Mọi số hiển thị tra được về sổ số liệu (`reports/numbers_registry.csv`, qua `configs/dashboard_numbers.yaml`) hoặc về một artifact có sha256 trong manifest của bundle. Kế hoạch: `docs/stage4_plan.md`. Hạn chế: `docs/limitations.md`, mục "Dashboard và lớp LLM (4B)".

Số trong báo cáo này chép từ các báo cáo strict nêu ở từng mục; số chính thức là số trong sổ.

## 1. Các mốc

| Mốc | Nội dung | Commit chính |
|---|---|---|
| 4B-1 | Nền: nguyên tắc Giai đoạn 4 trong CLAUDE.md, gitignore, từ điển đặc trưng tiếng Việt (`configs/feature_dictionary_vi.yaml`), số hiển thị qua `configs/dashboard_numbers.yaml` (strict); D41, D42 | `3857d38`, `7269297` |
| 4B-2 | Bundle `outputs/dashboard_bundle/` (`scripts/build_dashboard_bundle.py`): manifest sha256, tập demo 40 pha, loại gói mù, nhãn người chỉ cho E-main trừ gói mù | `612b441` |
| 4B-3 | Dashboard 4 trang (Tổng quan, Possession, Tra cứu bối cảnh (mô tả), Mô hình); bỏ dashboard v0 | `0a828bd`, `9fe7df0` |
| 4B-4 | Lớp LLM: facts 3 loại, prompt v1, validator, câu mẫu, cache theo hash, client. Nhà cung cấp đổi ba lần (D43, D44, D45), chốt Ollama `qwen3:8b` chạy CPU | `792f5d9` … `89b33a4` |
| 4B-5 | Câu loại (i) ghép (a) code + (b) LLM + (c) code; đóng băng prompt v1 (D46); đăng ký trước đánh giá (`configs/llm_eval_prereg.yaml`, `88bde85`) trước khi sinh cache; sinh cache demo; chỉ số tự động (`reports/4b_llm_auto_metrics.md`); D47, D48 | `c78fc1b`, `da41e7b`, `88bde85`, `9439ff1`, `d8e9c5a` |
| 4B-UI | Giao diện mới theo mockup (design tokens, font OFL đóng gói, template Plotly tối); báo cáo `reports/4b_ui_changes.md` | `201a320` … `721f368` |
| 4B-UI-FIX | `.gitattributes` eol=lf, bundle dựng lại trên input LF (output dữ liệu giống từng byte), kiểm sha256 mọi file manifest khai báo, `--fresh-clone`, file khóa môi trường; D50, D51; báo cáo `reports/4b_ui_fix_bundle_rebuild.md` | `cd24a41` … `6f8d0a2` |
| GH-ITECH | Kiểm kê GitHub: D52 (nhãn người trong 2 báo cáo đã push) | `d1cb46d` |
| D53–D55 | Chế độ AI trực tiếp; sửa câu chữ hiển thị ("người phòng thủ", ghi chú dưới câu tổng quan); tính mù của việc chấm | `14a3d1f`, `69bfcad`, `f377ed8`, `e0d479f` |
| 4B-6 | Chấm câu giải thích bởi người: `reports/4b_llm_eval.md` (D56, D57) | `b554e41`, `8448b3d`, `3d3e3ff`, `2dde389` |
| Chốt | Nguồn Bảng 3 bản thảo (`docs/paper_table3_sources.md`), hạn chế, README, báo cáo này; dựng lại bundle, đóng gói, kiểm tra, tag `v1.3-dashboard` | `e5400e8`, `b472b22` và các commit sau |

## 2. Giao diện và các chế độ chạy

- **Bốn trang.** Tổng quan (thông điệp chính, hộp "Hạn chế", câu AI tổng quan kèm ghi chú D54), Possession (quỹ đạo, xác suất, SHAP, câu giải thích, nhãn người chỉ cho E-main trừ gói mù), Tra cứu bối cảnh (mô tả; ô C1, C2 luôn là câu mẫu, D48), Mô hình (bảng, hình của bài báo, SHAP theo lớp). Không có tầng đề xuất chiến thuật (D41).
- **Chế độ cache (mặc định).** `configs/llm.yaml` có `cache_only: true`: câu lấy từ cache đã sinh và đã đánh giá; không gọi model, không cần mạng hay Ollama. Thanh bên báo trạng thái AI trên máy.
- **Chế độ AI trực tiếp (D53), chỉ để trình diễn.** Bật bằng `SMARTCOACH_LLM_LIVE=1`; nút "Sinh lại bằng AI" trên trang Possession, cùng prompt đóng băng, model và digest. Câu sinh trực tiếp ghi ở `outputs/llm_live/` (gitignore), mang nguồn "AI trực tiếp, chưa được người chấm", không ghi đè cache và không dùng trong số liệu đánh giá.
- **Bundle chứa nhãn người, không công khai.** Bundle và gói demo nằm trong gitignore; chỉ chép tay giữa máy của nhóm (README, mục "Chạy demo trên máy khác").

## 3. Sinh cache và chỉ số tự động

Chi tiết và số: `reports/4b_llm_auto_metrics.md` (strict). Cache sinh bằng `python scripts/build_llm_cache.py` ngày 08/12/2026, sau commit prereg, với prompt v1 đã đóng băng (`prompt_sha256` `eb126907…`) và `qwen3:8b` (digest `500a1f06…`), CPU.
- 43 mục: 40 pha demo (loại i), 2 ô bối cảnh, 1 tổng quan. 36 mục đạt validator ở lần gọi đầu, 7 mục phải gọi lại, 4 mục hiển thị câu mẫu (đều là pha bóng), không mục nào bị model từ chối, không có số lạ.
- Quy tắc dừng của prereg (câu mẫu > 10% trên toàn tập) không kích hoạt.
- Câu qua validator nhưng sai nghĩa (D48): câu AI của cả hai ô bối cảnh; hai ô chuyển sang câu mẫu tất định.
- Khóa cache gồm sha256 của facts, `prompt_sha256` và `tên@digest`. Lần chốt kiểm lại mọi khóa cache sau khi dựng lại bundle, trước khi đóng gói.

## 4. Đánh giá câu giải thích bởi người

Chi tiết: `reports/4b_llm_eval.md` (strict, KHÁM PHÁ). Hai phiếu chấm của A và B trùng nhau ở mọi mục kể cả ghi chú (D56), nên báo như một phiếu đồng thuận, không tính kappa. Hai tiêu chí "đúng với facts" và "không nói quá" chạm trần; "dễ hiểu" trùng hoàn toàn với việc lặp một cấu trúc câu. Mẫu chấm không phát hiện lỗi nghĩa nào, trong khi ngoài mẫu đã có hai câu ô bối cảnh sai nghĩa (D48) và câu tổng quan diễn đạt quá mức nhẹ (D54). Tính mù không trọn vẹn (D55); bản tự khai khác định dạng (D57). Câu được phép viết: mục 7 của báo cáo đó.

## 5. Dòng sổ mới trong 4B

Sổ append-only: dòng đã đăng ký giữ nguyên id, giá trị, nguồn; chỉ cột commit được làm mới. Hai dòng nguồn CLAUDE.md (`3d-2_report-0135`, `freeze_report-1228`) giữ commit `89b33a4` mỗi lần dựng sổ.

| Tài liệu (strict) | Số dòng |
|---|---|
| `configs/dashboard_numbers.yaml` | 29 |
| `reports/4b_llm_auto_metrics.md` (kể cả 3 mục con D48: 4, 9, 6) | 49 |
| `docs/demo_script.md` | 36 |
| `reports/review_v2_bootstrap_seed_sensitivity.md` (bổ sung, khám phá) | 24 |
| `reports/4b_llm_eval.md` | 24 |
| `docs/paper_table3_sources.md` | 14 |
| **Tổng** | **176** |

`docs/paper_table3_sources.md` ghi nguồn cho 12 số của Bảng 3 bản thảo chưa có trong sổ, và 6 ô của Bảng 3 lệch nguồn do làm tròn hai lần (ví dụ M5 weak test: đúng là 0,303, bản thảo ghi 0.304). Bản thảo chỉ có ở máy local và không sửa ở đây; nhóm sửa trong docx.

## 6. Sai lệch D41–D57

| ID | Tóm tắt |
|---|---|
| D41 | "Hiển thị gợi ý chiến thuật" thay bằng "Tra cứu bối cảnh (mô tả)"; LLM không sinh gợi ý |
| D42 | Làm mới cột commit của 29 dòng sổ; không đổi số |
| D43 | Nhà cung cấp LLM đổi sang Gemini gói miễn phí |
| D44 | Model Gemini đổi sang `gemini-3.7-flash` |
| D45 | Bỏ Gemini, đổi sang Ollama chạy trên máy (`qwen3:8b`) |
| D46 | Sửa lần cuối lớp LLM rồi đóng băng prompt v1; câu loại (i) ghép (a)+(b)+(c) |
| D47 | Làm mới cột commit của 2 dòng sổ; không đổi số |
| D48 | Ô bối cảnh luôn hiện câu mẫu (câu AI sai nghĩa mà validator không bắt) |
| D49 | Rubric nhắc người chấm tập trung vào phần giải thích đặc trưng |
| D50 | Bundle ghi sha256 input dạng CRLF; kiểm sha mọi file khai báo; README cách cài |
| D51 | Hộp "Hạn chế" của Home thêm ý thứ 7 |
| D52 | Nhãn người của 30 pha (4 thuộc gói mù) trong 2 báo cáo đã push |
| D53 | Chế độ AI trực tiếp (trình diễn) |
| D54 | Sửa câu chữ hiển thị ("người phòng thủ", tiêu đề, ghi chú dưới câu tổng quan) |
| D55 | Tính mù của việc chấm không trọn vẹn |
| D56 | Hai phiếu chấm trùng nhau hoàn toàn; báo như một phiếu đồng thuận |
| D57 | Bản tự khai khác định dạng amendment D55 |

Chi tiết: `reports/deviations.md`, mục "Giai đoạn 4B".

## 7. Ảnh chụp màn hình

- Bản chốt: `outputs/dashboard_screens/final/` (gitignore, có nhãn người), 4 trang × 2 khổ (1440 px và 420 px).
- Trước và sau đổi giao diện: `outputs/dashboard_screens/before_ui/`, `outputs/dashboard_screens/after_ui/`.

## 8. Việc còn mở

- **Gói mù và kappa (D52):** gói mù 60 pha do một người ngoài A, B gán; kappa báo trên 60 pha và trên 56 pha (bỏ 4 pha đã lộ). Tới khi có kappa, mọi kết quả trên nhãn người là tạm thời. Bản đầy đủ của checklist duyệt (`docs/local_review/`) chỉ ở máy local.
- **Đồng thuận độc lập khi chấm câu giải thích (D56):** chưa có hai phiếu độc lập.
- **Điều khoản dữ liệu:** điều khoản sử dụng dữ liệu SportVU và play-by-play trước khi công khai repo hay chia sẻ demo ra ngoài nhóm.
- **Phiếu đồng ý:** phiếu đồng ý của người gán và người chấm cho việc dùng nhãn, điểm và ghi chú trong báo cáo.
- **Bản thảo:** sửa 6 ô Bảng 3 (`docs/paper_table3_sources.md`), câu về 37,9% (checklist P0-09); `docs/tong_hop_ket_qua_results.md` vẫn ghi M5 weak test là 0,304.
