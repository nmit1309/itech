# iTECH: SmartCoach AI

Đề tài nhận diện chiến thuật tấn công bóng rổ (pick-and-roll, isolation, motion offense, fast break) từ dữ liệu tracking cầu thủ NBA mùa 2015–16 (SportVU). Sản phẩm là một dashboard **chỉ mô tả**: dashboard nhận diện chiến thuật và tra cứu bối cảnh, **không đưa ra đề xuất chiến thuật** (sai lệch D41).

Repo này là private. Nhánh `main` là **mục lục và hồ sơ đề tài**: các notebook giai đoạn đầu của nhóm và hình minh họa. Mã nguồn mô hình, báo cáo và dashboard nằm ở các nhánh khác **của chính repo này**. Nhánh `main` không có lịch sử chung với các nhánh đó.

## Mục lục

| Ở đâu | Chứa gì |
|---|---|
| [`stage4-dashboard`](https://github.com/nmit1309/itech/tree/stage4-dashboard) | **Bản mới nhất**: mã nguồn `smartcoach-model`, dashboard Giai đoạn 4, báo cáo, bài viết. Commit lúc viết README: [`d1cb46d`](https://github.com/nmit1309/itech/commit/d1cb46d3513d1b45b20d8e65cdc86a1c8c80f85a). |
| [`smartcoach-model`](https://github.com/nmit1309/itech/tree/smartcoach-model) | **Kết quả đóng băng** (mô hình, sổ số liệu), commit [`699261a`](https://github.com/nmit1309/itech/commit/699261ab8538aa55fa5d1cfcfe3ae3d1ea8e228c). |
| Tag [`v1.0-results`](https://github.com/nmit1309/itech/tree/v1.0-results), [`v1.0.1-results`](https://github.com/nmit1309/itech/tree/v1.0.1-results), [`v1.1-results`](https://github.com/nmit1309/itech/tree/v1.1-results), [`v1.1.1-results`](https://github.com/nmit1309/itech/tree/v1.1.1-results), [`v1.2-results`](https://github.com/nmit1309/itech/tree/v1.2-results) | Các mốc kết quả đã chốt. |
| [`notebooks/`](notebooks/) | Notebook giai đoạn đầu của nhóm (xem bên dưới). |
| [`figures/`](figures/) | `stage1_visualization.png`: quỹ đạo cầu thủ, sinh từ `notebooks/00_iTECH_CODE.ipynb`. |
| [`scripts/check_no_sensitive.py`](scripts/check_no_sensitive.py) | Kiểm tra trước khi commit: fail nếu có nhãn người, khóa gói mù, khóa API, dữ liệu gốc, email, đường dẫn cá nhân hoặc file trên 50 MB. |

**Tóm tắt tiến độ mới nhất** (trên `stage4-dashboard`):
- [`reports/4b_ui_changes.md`](https://github.com/nmit1309/itech/blob/stage4-dashboard/reports/4b_ui_changes.md): mốc 4B-UI-FIX, mốc gần nhất;
- [`docs/stage4_plan.md`](https://github.com/nmit1309/itech/blob/stage4-dashboard/docs/stage4_plan.md): kế hoạch Giai đoạn 4;
- [`docs/tong_hop_ket_qua_results.md`](https://github.com/nmit1309/itech/blob/stage4-dashboard/docs/tong_hop_ket_qua_results.md): tổng hợp kết quả (mục R11 đã cũ; trạng thái lấy từ git và pytest);
- [`reports/deviations.md`](https://github.com/nmit1309/itech/blob/stage4-dashboard/reports/deviations.md): các sai lệch quy trình D1–D52.

## Notebook

| File | Tên gốc | Nội dung | Output |
|---|---|---|---|
| `notebooks/00_iTECH_CODE.ipynb` | `[iTECH] _ CODE.ipynb` | Giải nén 10 trận, làm sạch tracking, tóm tắt pha, chuỗi đặc trưng, gợi ý nhãn theo luật | **đã xóa**: có đường dẫn thư mục người dùng Windows |
| `notebooks/giai_doan_1.ipynb` | `Giai đoạn 1.ipynb` | Giai đoạn 1: đọc SportVU, cắt pha, hình minh họa | **đã xóa**: có đường dẫn thư mục người dùng |
| `notebooks/giai_doan_2.ipynb` | `Giai doan 2.ipynb` | Giai đoạn 2: ma trận đặc trưng, gợi ý nhãn theo luật, bảng gán nhãn | giữ nguyên, là output của lần chạy gốc |

Tên file đã được đổi sang ASCII. **Đường dẫn đã sửa sau lần chạy gốc, còn output (nếu còn) là của lần chạy gốc.** Các notebook không được chạy lại. Trong `00_iTECH_CODE.ipynb`, đường dẫn tương đối đã được đổi thành `../` (dữ liệu nằm ở thư mục cha), và hình được lưu vào `../figures/`. Hai notebook giai đoạn đọc và ghi vào thư mục Downloads trên máy của người chạy. Trong source, tiền tố đường dẫn tới thư mục người dùng Windows đã được thay bằng `~\Downloads` (thay sau lần chạy gốc; Python không tự mở rộng `~` trong các đường dẫn này, nên muốn chạy lại thì phải sửa).

Để chạy lại, cần dữ liệu ở mục dưới. Lần chạy lại có kiểm soát của nhóm (3.4d) được ghi ở [`docs/stage12_rerun_report.md`](https://github.com/nmit1309/itech/blob/stage4-dashboard/docs/stage12_rerun_report.md).

## Cách chạy demo

Xem [README của `smartcoach-model` trên nhánh `stage4-dashboard`](https://github.com/nmit1309/itech/blob/stage4-dashboard/README.md): cài từ `requirements-lock.txt`, chạy dashboard Streamlit, kiểm tra gói demo. Dashboard cần bundle dữ liệu (`outputs/dashboard_bundle/`). Bundle này **không có trong repo** vì chứa nhãn người, và chỉ được phát riêng dưới dạng gói demo cho người được phép.

## Dữ liệu không có trong repo

Những mục dưới đây **không bao giờ** được đưa lên GitHub, kể cả repo private. `.gitignore` chặn chúng, và `scripts/check_no_sensitive.py` kiểm tra lại trước mỗi commit.

| Dữ liệu | Vì sao | Nơi lưu | Ai được giữ |
|---|---|---|---|
| Nhãn người: `labels_*.csv`, `train_labeled.csv`, `labeling_sheet*.csv`, `smartcoach-model/data/annotations/` | Nhãn tay của người gán, dùng để đánh giá | Máy local của nhóm (`itech/data/annotations/`, `smartcoach-model/data/annotations/`); dự phòng: file 7z có mật khẩu trên Drive nhóm | Trưởng nhóm |
| Khóa gói mù (`blind_key_*.csv`, danh sách id gói mù), khóa chấm LLM (`outputs/llm_eval/private/key.csv`), phiếu chấm A, B | Nếu lộ thì mất tính mù của việc gán và chấm | Như trên | Chỉ người tính kappa và điểm chấm, **không** phát cho người gán hay người chấm |
| Bundle dashboard, mọi `demo_pack_*.zip`, ảnh chụp dashboard | Chứa nhãn người của 160 pha | `smartcoach-model/outputs/` (local) | Nhóm; gói demo chỉ phát riêng |
| Tracking SportVU gốc (`.7z`, JSON), play-by-play, và dữ liệu sinh từ chúng: `tracking_data_clean.csv`, `sequences_raw.pkl`, `possession_summary.csv`, `tactic_suggestions.csv` | **Điều khoản dữ liệu chưa rõ** (việc treo) | `itech/` và `smartcoach-model/data/real/` (local). Nguồn `.7z` lấy từ repo gốc [linouk23/NBA-Player-Movements](https://github.com/linouk23/NBA-Player-Movements) | Nhóm |
| Mã nguồn `NBA-Player-Movements-master/` | Mã của bên thứ ba, bản chép không có file LICENSE | Local; nguồn gốc: [github.com/linouk23/NBA-Player-Movements](https://github.com/linouk23/NBA-Player-Movements) | — |
| Khóa API (`.env`, `.streamlit/secrets.toml`) | Bí mật | Chỉ trên máy chạy demo | Người chạy demo |
| Thông tin cá nhân của người gán và người chấm (họ tên, email, phiếu đồng ý) | Dữ liệu cá nhân | Ngoài repo; dự phòng: file 7z có mật khẩu trên Drive nhóm | Trưởng nhóm |
| Mockup `docs/ui/` | Có chữ "KHUYẾN NGHỊ" và số EV, trái D41 | Local | Nhóm |

`tactic_suggestions.csv` là bảng **gợi ý nhãn theo luật cho người gán** ở giai đoạn 2 (cột `suggested_tactic`, `confidence`, `needs_manual_review`). Đây không phải output của một tầng đề xuất chiến thuật cho huấn luyện viên. Dashboard hiện tại không có tầng đề xuất nào (D41).

**Nhãn người đã có trong lịch sử của repo này (D52).** Hai file `reports/3.5b-0/tables.md` và `reports/3.5b-B0/a6_coverage.md` trên các nhánh mô hình (từ commit `a8851b5`) chứa nhãn người của 30 pha, trong đó có 4 pha thuộc gói mù 60 pha. Lịch sử không được viết lại. Vì vậy:
- người gán gói mù **không được cấp quyền** vào repo này cho tới khi tính xong kappa;
- **nếu công khai sau này, phải tạo một repo mới từ snapshot sạch.** Không được chuyển repo này sang public.
