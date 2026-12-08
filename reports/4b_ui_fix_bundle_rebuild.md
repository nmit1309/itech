# 4B-UI-FIX: dựng lại bundle sau khi chuẩn hóa LF (D50)

Ngày 08/12/2026. Bundle cũ dựng ở `89b33a4` (sao lưu: `outputs/dashboard_bundle_bak_89b33a4/`, gitignore, chứa
nhãn người). Bundle mới dựng ở `cd24a41` (sau commit `.gitattributes`), `dirty=false`, bằng
`python scripts/build_dashboard_bundle.py` không sửa script.

Lý do: manifest cũ ghi sha256 của 9 file input ở dạng CRLF (checkout trên Windows với `core.autocrlf=true`);
bản clone mới checkout LF nên lệch sha. Ngoài ra 2 input đã đổi nội dung sau `89b33a4`:
`reports/numbers_registry.csv` (D47: cột commit của 2 dòng; cộng 85 dòng thêm mới, không dòng cũ nào khác đổi;
29 dòng dashboard đọc giống hệt) và `docs/limitations.md` (thêm mục 17, 18 về D48).

Quy trình: chép 199 file `w/crlf` ra thư mục tạm; xóa từng file và `git checkout -- <file>`; kiểm
`git ls-files --eol` không còn `w/crlf`; 199/199 file mới đúng bằng bản sao sau khi đổi `\r\n` thành `\n`.

## Đối chiếu output (sha256)

| File | sha256 bundle cũ (`89b33a4`) | sha256 bundle mới (`cd24a41`) | Kết quả |
|---|---|---|---|
| `context.parquet` | `05d86ccc0701e052…` | `05d86ccc0701e052…` | giống từng byte |
| `demo_detail.parquet` | `122f15c66479ddf8…` | `122f15c66479ddf8…` | giống từng byte |
| `manifest.json` | `013fdf1eb7fc440d…` | `b52502e998168aef…` | KHÁC |
| `numbers.json` | `25d44cf1b6105c6f…` | `25d44cf1b6105c6f…` | giống từng byte |
| `possessions.parquet` | `bf17013aacf75cf0…` | `bf17013aacf75cf0…` | giống từng byte |
| `shap_detail.parquet` | `bbb37fa8a6427973…` | `bbb37fa8a6427973…` | giống từng byte |
| `traj/*.npy` (40 file) | | | 40/40 giống từng byte |

| Trường manifest | Cũ | Mới |
|---|---|---|
| `git/commit` | `89b33a4013a5…` | `cd24a4123d32…` |
| `git/state` | `89b33a4013a5…` | `cd24a4123d32…` |
| `inputs_sha256/configs/dashboard_numbers.yaml` | `d4ba9ef1d3b3…` | `480e0a96898f…` |
| `inputs_sha256/outputs/3.5b/preds/preds_manifest.json` | `58bf109b2748…` | `fb9110de60e3…` |
| `inputs_sha256/reports/3d2/comparisons.csv` | `c46f3c3415dc…` | `1ebba6d7f49d…` |
| `inputs_sha256/reports/3d2/usage_by_dimension.csv` | `52b71ff9e212…` | `13a791805f84…` |
| `inputs_sha256/reports/numbers_registry.csv` | `92ce48834452…` | `d56f8b54f375…` |
| `model_page_artifacts_sha256/docs/limitations.md` | `ac9992f0c5ee…` | `2f8cdcf9dfac…` |
| `model_page_artifacts_sha256/reports/3.5b/metrics/summary.csv` | `41da65d45db6…` | `bba6ddf4de77…` |
| `model_page_artifacts_sha256/reports/3.5c/run1/1c_points.csv` | `9be15428bdcf…` | `769a7d43d812…` |
| `model_page_artifacts_sha256/reports/3.5c/run1/info.json` | `d738c08fe784…` | `dd425b9622f4…` |
| `model_page_artifacts_sha256/reports/3d2/summary.json` | `5d2f87597efa…` | `5b9c685bd177…` |

Chỉ `manifest.json` khác, và chỉ ở commit nguồn cùng hash của 10 input: 9 file từng ở dạng CRLF và
`reports/numbers_registry.csv` (đổi nội dung, xem trên). Cache LLM: 43/43 mục khớp khóa cũ, `prompt_sha256`
`eb126907…` (`tests/test_dashboard_ui.py::test_llm_cache_still_matches_after_the_new_look`); không sinh câu mới.
`outputs/llm_eval/` không đụng.
