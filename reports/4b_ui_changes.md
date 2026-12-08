# 4B-UI: ghép giao diện SmartCoach (mockup) vào dashboard, chỉ đổi hình thức

Nhánh `stage4-dashboard`. Bắt đầu từ `5627763`, các commit `201a320` (UI-1), `3e345e9` (UI-2), `85112ca` (UI-3), `3e9ad91` (UI-4) và commit chứa báo cáo này (UI-5).
Mockup: `docs/ui/mockup_SmartCoach_AI.pdf` và `.png` (người dùng đặt vào, chưa commit).

Phạm vi: chỉ đổi màu, chữ (font), bố cục và cách trình bày. **Không đổi** số, facts, prompt, cache, validator hay câu mẫu. `src/smartcoach/llm/`, `configs/llm*.yaml`, `configs/dashboard_numbers.yaml`, sổ số liệu, bundle, script build bundle và `outputs/llm_eval/` đều giữ nguyên. Kiểm tra lại:

- 43/43 mục cache vẫn đọc được, khóa giữ nguyên, `prompt_sha256` vẫn là `eb126907…`, không có mục lệch. Test: `tests/test_dashboard_ui.py::test_llm_cache_still_matches_after_the_new_look`.
- `scripts/check_demo.py` chạy trên giao diện mới: 40/40 pha, không lỗi.

## 1. Ảnh trước và sau

Ảnh nằm ở `outputs/dashboard_screens/`. Thư mục này nằm trong gitignore (chỉ có trên máy đã chụp), nên ảnh không nằm trong commit. Ảnh được chụp bằng Edge headless (Playwright), chụp cả trang, trên bundle và cache hiện có.

| Trang | Trước (1440 px) | Sau, khổ rộng (1440 px) | Sau, khổ hẹp (420 px) |
|---|---|---|---|
| Tổng quan | `before_ui/home.png` | `after_ui/home_1440.png` | `after_ui/home_420.png` |
| Xem possession | `before_ui/possession.png` | `after_ui/possession_1440.png` | `after_ui/possession_420.png` |
| Bối cảnh | `before_ui/boi_canh.png` | `after_ui/boi_canh_1440.png` | `after_ui/boi_canh_420.png` |
| Mô hình | `before_ui/mo_hinh.png` | `after_ui/mo_hinh_1440.png` | `after_ui/mo_hinh_420.png` |

Ghi chú về ảnh "trước": khi chụp, server chưa có `.streamlit/config.toml`. Ba trang chụp bằng Edge theo theme tối mặc định của Streamlit; trang Bối cảnh chụp lại bằng Playwright nên ra theme sáng mặc định. Nội dung các trang giống nhau ở cả hai cách chụp.

## 2. Hệ thiết kế

- **Token** (`src/smartcoach/dashboard/ui/theme.py`, lặp lại trong `.streamlit/config.toml`):

  | Token | Giá trị |
  |---|---|
  | `bg` | `#0E1424` |
  | `panel` | `#131B2E` |
  | `line` | `#2A3550` |
  | `text` | `#E8ECF4` |
  | `muted` | `#8A94A8` |
  | `accent` | `#FF6B1A` |
  | `ok` | `#C8F031` (chỉ dùng cho "Đạt quy tắc kết luận") |
  | `player` | `#2F6BFF` |
  | `ball` | `#FF6B1A`, viền trắng |
  | `defense` | `#5B6680` |

  `defense` là token **thêm**: prompt không có màu cho người phòng thủ, và màu cũ (cam) trùng với màu bóng. Test kiểm rằng mọi mã màu trong CSS và config đều thuộc token, và trong `app/` không có mã màu nào.
- **Chữ:** tiêu đề dùng Barlow Condensed ExtraBold Italic, chữ hoa. Nhãn mục là chữ hoa nhỏ, giãn chữ 0,2em, màu `muted`. Thân dùng Barlow.
- **Thành phần** (`src/smartcoach/dashboard/ui/components.py`): `hero`, `bar_list`, `segmented`, `stat_tile`, `note_list`, `footer_disclaimer`, cộng thêm `panel`, `label`, `diverging` và `brand`.
  - Mỗi thành phần có một hàm `*_html` thuần để test, và được hiển thị bằng `st.html`.
  - Thành phần không định dạng số. Mọi giá trị nhận vào đã được in sẵn qua `get_number` hoặc `view.fmt`, như trước.
  - Mọi chuỗi đưa vào HTML đều được escape. Chỉ cú pháp `**đậm**` của các mẫu chữ trong `text.py` được đổi thành `<strong>`, và việc đổi này làm sau khi escape.
- **Các phần tử giữ nguyên là phần tử Streamlit gốc.** Test và `check_demo` so khớp nguyên văn các phần tử sau, nên chúng chỉ được đổi kiểu bằng CSS:
  - banner (`st.warning`);
  - câu LLM (`st.markdown`);
  - ghi chú nguồn và kiểm tra (`st.caption`);
  - ô "Xem dữ liệu đưa cho AI";
  - nút [Sinh] và [Sinh lại trực tiếp] (vẫn ẩn khi `cache_only`).
- **Plotly:** dùng template chung `smartcoach_dark` (đăng ký trong `theme.py`, `plots.py` dùng cho cả ba hình).
- **Bố cục:** `layout="wide"`, hai cột. Dưới 900 px các cột xếp thành một (CSS `@media`).
- **Package:** `dashboard/ui.py` chuyển thành package `dashboard/ui/` (`__init__.py` giữ nguyên API: `page`, `card`, `llm_box`, `llm_captions`, `live_config`…).

## 3. Ánh xạ thành phần mockup sang dashboard

| Mockup | Dashboard | Ghi chú |
|---|---|---|
| Logo SmartCoach, "TRỢ LÝ CHIẾN THUẬT" | Wordmark chữ "SMARTCOACH" và dòng phụ "Phân loại pha tấn công" | Không có `app/assets/logo.png`. Nếu thêm file đó, `ui.brand()` tự dùng logo (nhúng base64, không gọi mạng) |
| "KHUYẾN NGHỊ" / "HAI PHƯƠNG ÁN TƯƠNG ĐƯƠNG" | Nhãn hero "Được model phân loại là" (hiển thị chữ hoa bằng CSS) | Prompt ghi "MODEL PHÂN LOẠI LÀ". Tôi giữ đủ cụm bắt buộc "được model phân loại là…" (nguyên tắc 3 của Giai đoạn 4); CSS chỉ đổi cách hiển thị |
| Tên chiến thuật cỡ lớn | Lớp dự đoán (`CLASS_VI`) | |
| "1,21 điểm / lượt kỳ vọng" | Xác suất của lớp dự đoán (`fmt(p, 2)`, như bảng cũ), đơn vị "xác suất", chip nguồn `M4 B0` hoặc `OOF` | Chip luôn hiện (test trên cả 40 pha demo). Câu "Nguồn dự đoán: …" đầy đủ giữ ngay dưới. Không có "điểm/lượt" ở đâu |
| Sân nửa sân, chấm số, vệt chấm | Sân hoạt cảnh theme tối: chấm tấn công `player` đánh số 1–5, người phòng thủ `defense`, bóng cam viền trắng, vòng cam cho người cầm bóng, vệt nét đứt của 5 người tấn công và của bóng | **Giữ cả sân 94×50.** Manifest có `normalized: true`, nhưng khoảng 1/5 số frame của tập demo có cầu thủ ở nửa sân sau (nhiều ở fast break), nên cắt nửa sân sẽ làm mất dữ liệu đang hiển thị. Số frame, fps và `interp_ratio` giữ nguyên |
| "Xếp hạng chiến thuật" | "Xác suất theo lớp": `bar_list`, xếp theo xác suất, thanh của lớp dự đoán màu cam, còn lại màu `muted` | Hiện **5 lớp** (cả ambiguous), không phải 4. Bảng cũ có 5 xác suất; bỏ ambiguous sẽ làm mất một số đang hiển thị (và lớp dự đoán có thể là ambiguous) |
| Dòng xám "Fast break, không khả dụng khi…" | Không dùng | |
| "Gợi ý cho HLV" / "Coach ơi team nên làm gì?" | Khối "AI giải thích": câu lấy từ cache, giữ nguyên chữ; ghi chú nguồn (cache / mẫu); nút "Xem dữ liệu đưa cho AI" | Ô bối cảnh không dùng AI (D48), nên khối của ô này giữ tên cũ "Giải thích bằng lời" |
| Gạch đầu dòng cam dưới đoạn văn | `note_list` "Lưu ý": cảnh báo lớp, "Luật weak bỏ trống…", "Pha đã gửi gán tay…" | Chữ giữ nguyên văn. Trước đây cảnh báo lớp là `st.warning`, hai dòng sau là caption |
| Đồng hồ tấn công (slider) | **Bỏ** | Cột shot clock không đáng tin; ô < 20 s nằm trong danh sách cấm |
| Chênh lệch tỉ số (− / +) | **Bỏ** | Không có ô tỉ số hay clutch (D41) |
| Hiệp đấu Q1–Q4 | Trang Bối cảnh: `segmented` cho chiều (thời gian còn lại / hiệp / nửa trận) và cho ô (đúng các bin đã đăng ký) | Không có slider liên tục, không tính số mới. Khóa widget giữ là `dim` và `cell`; test và `check_demo` đổi từ `selectbox` sang `button_group` |
| "Bản demo: số EV là minh họa…" | Banner cố định ở đầu trang (`text.banner()`, không đổi), lặp lại ở chân mọi trang bằng `footer_disclaimer`, đúng chữ của banner | |
| Panel nhỏ bên trái | Sidebar giữ nguyên: tập (Demo/Tất cả), trận, lọc theo lớp, so với nhãn người, possession | |

**Từng trang:**

- **Tổng quan:**
  - hero với nhãn "SmartCoach" và thông điệp chính 1; thông điệp 2–3 nằm ở cột phải;
  - thẻ R3, R4, R5, R6 và 3d-2 C1 dạng `stat_tile`: số lớn lấy từ sổ số liệu, khoảng (± hoặc CI) cỡ nhỏ, và giữ nguyên **toàn bộ** câu cũ của thẻ ngay dưới;
  - mục "Hạn chế" luôn mở, dạng `note_list`;
  - ô tổng quan đặt trong khối "AI giải thích".
- **Xem possession:**
  - cột trái: hero và sân;
  - cột phải: xác suất theo lớp, AI giải thích, Lưu ý, nhãn người (`st.info`, như cũ);
  - SHAP waterfall và bảng đặc trưng đặt dưới hai cột. Màu tăng là `accent` (cam), màu giảm là `player` (xanh dương), không dùng đỏ/xanh lá;
  - giữ ghi chú "không nhân quả" và "Không có SHAP cho pha này".
- **Bối cảnh:**
  - 8 phép đã đăng ký vẽ thành thanh phân kỳ quanh 0, kèm CI Holm, theo **thứ tự đăng ký** (C1 rồi C2; trong mỗi phép, 4 lớp theo thứ tự cố định `TACTICS4`), không theo độ lớn;
  - đúng 2 phép đạt (C1 isolation, C1 motion offense) có màu `ok` và chữ "Đạt quy tắc kết luận"; phép không thuộc ô đang chọn bị làm mờ;
  - bảng của phép đang chọn đặt dưới, giữ nguyên cột và chữ;
  - C2 fast break giữ nguyên câu hiện có; C1 và C2 vẫn là câu mẫu (D48).
- **Mô hình:**
  - chỉ đổi theme (bảng, tiêu đề, thẻ, chân trang), không có ô LLM;
  - các hình PNG của bài báo (`paper/figures/…`) vẫn nền trắng, vì đó là artifact có sha256 trong manifest, không vẽ lại.

## 4. Chữ giao diện mới

Mọi chữ dưới đây nằm trong `text.py` (mục "4B-UI"), qua test từ cấm cũ (v0 + 4c) và danh sách từ cấm mới của mockup, và không có chữ số.

| Hằng | Chữ |
|---|---|
| `BRAND_SUB` | Phân loại pha tấn công |
| `LLM_TITLE_AI` | AI giải thích |
| `HOME_HERO_LABEL` | SmartCoach |
| `HOME_MORE` | Thông điệp chính |
| `HOME_STATS` | Số chính |
| `POSS_HERO_LABEL` | Được model phân loại là |
| `POSS_HERO_UNIT` | xác suất |
| `POSS_PROBS` | Xác suất theo lớp |
| `POSS_NOTES` | Lưu ý |
| `POSS_COURT` | Hoạt cảnh pha bóng |
| `POSS_SHAP` | Đặc trưng (SHAP) |
| `CTX_ALL` | Các phép so sánh đã đăng ký: hiệu (điểm %) và CI Holm, theo thứ tự đăng ký |
| `CTX_SELECTED` | Ô đang chọn |
| `CTX_DIM_LABEL` / `CTX_CELL_LABEL` | Chiều / Ô (như nhãn selectbox cũ) |
| `TILE_R3` … `TILE_CONTEXT` | chỉ gồm `{khóa}` của sổ số liệu, `±`, `[ ; ]` |
| wordmark | SMARTCOACH |

**Chữ cũ đã sửa:** `LEGEND_NOTE`, vì màu trên sân đã đổi.

- Trước: "Xanh: tấn công, cam: phòng thủ, hồng: bóng; vòng vàng: người cầm bóng (ước lượng từ quỹ đạo)."
- Sau: "Xanh có số: tấn công, xám: phòng thủ, cam viền trắng: bóng; vòng cam: người cầm bóng (ước lượng từ quỹ đạo); nét đứt: đường di chuyển."

Banner, câu mẫu, câu LLM, cảnh báo lớp, "được model phân loại là…", ghi chú SHAP, nhãn "Đạt quy tắc kết luận" và "Không đủ bằng chứng": **không đổi**.

## 5. Thành phần mockup đã bỏ và lý do

- **Khái niệm đề xuất:** "Khuyến nghị", "Hai phương án tương đương", "Xếp hạng chiến thuật", "Gợi ý cho HLV / Coach ơi team nên làm gì?". Dashboard không có tầng đề xuất (D41), vì không có PPP theo chiến thuật: phần nối PBP đóng hẳn sau 4 lần nối (D18, D39).
- **Mọi số EV và đơn vị "điểm / lượt kỳ vọng":** cùng lý do. Ngay trong mockup cũng ghi các số này chỉ là minh họa. Không con số nào của mockup được đưa vào dashboard.
- **Đồng hồ tấn công:** shot clock của dữ liệu không đáng tin, và ô < 20 s nằm trong danh sách cấm (D41; prereg 3d-2 chỉ dùng tier A).
- **Chênh lệch tỉ số:** không có ô tỉ số hay clutch, vì tier B không chạy và C3, C4 không có (D41).
- **Dòng "không khả dụng khi đồng hồ dưới 15 giây":** gắn với shot clock, xem trên.

## 6. Font và giấy phép

- Font Barlow (Regular, Medium, SemiBold) và Barlow Condensed (SemiBold, ExtraBold Italic) của The Barlow Project Authors, giấy phép SIL Open Font License 1.1.
- File font và giấy phép nằm ở `app/static/fonts/` (`OFL.txt`). Font được tải một lần từ kho google/fonts lúc làm việc này, rồi phục vụ qua `server.enableStaticServing`. Dashboard **không** gọi Google Fonts hay CDN nào.
- `.gitattributes` có thêm dòng `*.ttf binary`.
- Nếu thiếu font, CSS rơi về font hệ thống (`Segoe UI`, `Arial Narrow`, `sans-serif`).

## 7. Test

Test cũ vẫn đạt. Các thay đổi trong test cũ:

- `_shown` quét thêm nội dung `st.html` (bỏ thẻ và `<style>`, giải mã entity), nên phép quét số và từ cấm phủ cả hero, thanh, thẻ và ghi chú.
- Trang Bối cảnh dùng `button_group` với các khóa cũ.
- Danh sách file nguồn được quét có thêm `ui/`.
- Trang Mô hình còn được kiểm rằng không có "AI giải thích".

Test mới:

1. Từ cấm của mockup (có dấu và không dấu, "EV" phân biệt hoa thường), quét trên text đã render của 4 trang (Possession quét 2 pha) và trên chữ giao diện mới. Hai cụm đã có từ trước và không được đổi được miễn trừ: "không gợi ý chiến thuật" (banner) và "nhãn gợi ý" (Hạn chế).
2. Không tải gì từ mạng: `theme.css()`, mọi `.py` trong `app/` và `ui/`, `config.toml`, HTML và markdown đã render của 4 trang không chứa `http://`, `https://`, `fonts.googleapis`, `fonts.gstatic` hay `cdn.`.
3. Cache vẫn khớp: 43 mục, khóa, `prompt_sha256`, không mục lệch.
4. Bối cảnh: thứ tự thanh bằng thứ tự đăng ký (và khác thứ tự theo độ lớn); đúng 2 thanh "pass" mang chữ "Đạt quy tắc kết luận".
5. Chip nguồn có trên cả 40 pha demo.
6. Escape HTML: chuỗi chứa `<script>` đưa vào mọi thành phần hiện ra đúng nguyên văn dưới dạng chữ, không thành thẻ.
7. Phép quét số AppTest đã có chạy lại trên giao diện mới, có cả HTML: mọi số vẫn nằm trong `numbers.json` hoặc trong artifact có khai báo.

Ngoài ra: thành phần không gọi `get_number` hay `fmt`; font và `config.toml` trỏ đúng file; template Plotly đã đăng ký.

## 8. 4B-UI-FIX (08/12/2026): lệch sha do CRLF, kiểm sha mọi file khai báo, hai sửa UI

Sai lệch: D50 (CRLF, nội dung `numbers_registry.csv` và `docs/limitations.md` đổi sau `89b33a4`, lỗ hổng kiểm sha,
môi trường cài đặt), D51 (ý thứ 7 của hộp "Hạn chế"). Đối chiếu bundle: `reports/4b_ui_fix_bundle_rebuild.md`.

**Gói demo cũ đã bị thay thế, không dùng nữa:** `outputs/demo_pack_5627763.zip` và `outputs/demo_pack_721f368.zip`
(không xóa file). Bundle trong hai gói này ghi sha256 của 9 input ở dạng CRLF, nên lệch trên bản clone mới. Gói
mới đóng từ commit chứa mục này, bằng `python scripts/pack_demo.py`, và đã qua `python scripts/check_demo.py
--fresh-clone`.

**Sửa UI:**
1. Cầu thủ phòng thủ vẽ bằng **vòng rỗng** (viền màu `defense`, không tô, không số); cầu thủ tấn công vẫn là chấm
   đặc có số. Lý do: độ tương phản độ sáng giữa `defense` và `player` chỉ khoảng 1,3:1, nên hình dạng phải mang
   sự khác biệt. `LEGEND_NOTE` sửa cho khớp. Ảnh: `after_ui/possession_1440.png`, `after_ui/possession_420.png`
   (chụp lại, Edge headless qua Playwright, khung nhìn cao để có cả trang).
2. `.gitattributes`: `* text=auto eol=lf`; `eol=lf` cho csv, json, md, yaml, yml, py, txt, toml, sh; `binary` cho
   ttf, woff2, png, npy, parquet, zip, pkl, npz.

**Kiểm sha:** mọi file manifest khai báo được so. File app đọc khi chạy (`view.RUNTIME_INPUTS` và 9 file trang Mô
hình, kể cả `docs/limitations.md`) lệch thì mọi trang hiện một dải cảnh báo và vẫn chạy; input chỉ dùng khi dựng
(25 file còn lại) lệch thì `check_demo` báo "bundle cũ" và FAIL.

**Việc phải làm ở bước chốt:** khi cập nhật `docs/limitations.md` (hoặc bất kỳ file input nào có hash trong
manifest) thì phải dựng lại bundle (`python scripts/build_dashboard_bundle.py --replace`, cây sạch), chạy
`python scripts/check_demo.py --fresh-clone` và đóng gói lại (`python scripts/pack_demo.py`). `docs/limitations.md`
là input có hash; nếu không dựng lại, trang nào cũng hiện dải cảnh báo.
