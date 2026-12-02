# Tải play-by-play cho 60 trận (3d-0, mục 2b)

**Claude không tự tải.** Người chạy các lệnh dưới đây trong terminal (PowerShell), từ thư mục `smartcoach-model/`.
Đích: `data/external/pbp/` (gitignore, kiểm tra bằng `tests/test_provenance.py::test_project_output_dirs_are_ignored`).
Danh sách trận: cột `json_file` của `docs/real_games_manifest.csv`, game_id = tên file bỏ `.json`.

## Nguồn 1 (chính): `sealneaward/nba-movement-data`, thư mục `data/events/`

- **Là gì:** một CSV cho mỗi trận mùa 2015-16, tên `<game_id>.csv`. Đây là bảng play-by-play của stats.nba.com (dạng `playbyplayv2`), gồm 33 cột: `GAME_ID, EVENTNUM, EVENTMSGTYPE, EVENTMSGACTIONTYPE, PERIOD, WCTIMESTRING, PCTIMESTRING, HOMEDESCRIPTION, NEUTRALDESCRIPTION, VISITORDESCRIPTION, SCORE, SCOREMARGIN`, cộng 3 khối người chơi (`PERSONxTYPE, PLAYERx_ID, …, PLAYERx_TEAM_ABBREVIATION`). Repo này là bản sao của repo SportVU mà file `.7z` của dự án đến từ đó (cùng tên `MM.DD.YYYY.AAA.at.BBB.7z`).
- **Vì sao ưu tiên:** `EVENTNUM` là cùng hệ đánh số với `eventId` trong JSON SportVU. Đây là giả định, và sẽ được kiểm ở 2c bằng hiệp, game clock và đội.
- **Giấy phép / điều khoản:**
  - Mã của repo: MIT (file `LICENSE`).
  - Dữ liệu gốc thuộc NBA / stats.nba.com, nên giấy phép MIT của repo **không** cấp quyền với dữ liệu.
  - Dùng cho nghiên cứu, phi thương mại, không phân phối lại file thô (giống cách dự án đang dùng log SportVU).
  - Tôi chưa đọc nguyên văn điều khoản NBA.com. Nhóm cần đọc trước khi đưa số liệu vào bài.
- **Phiên bản cố định:** commit `5c9ee6e1387e052c19ab2d22e12120c2210cbe54` (08/02/2018, commit mới nhất lúc viết).
- **Dung lượng ước tính:** khoảng 77 KB/trận (108 file đầu tổng 8,35 MB), tức **khoảng 5 MB cho 60 trận**. 60 request HTTP.
- **Độ phủ:** danh sách đầy đủ của thư mục chưa kiểm hết (API GitHub trả bị cắt). Lệnh dưới ghi các trận thiếu vào `_missing.txt`.

```powershell
$dst  = "data\external\pbp\sealneaward_5c9ee6e"
$base = "https://raw.githubusercontent.com/sealneaward/nba-movement-data/5c9ee6e1387e052c19ab2d22e12120c2210cbe54/data/events"
New-Item -ItemType Directory -Force $dst | Out-Null
Import-Csv docs\real_games_manifest.csv | ForEach-Object {
  $g = [IO.Path]::GetFileNameWithoutExtension($_.json_file)
  try { Invoke-WebRequest "$base/$g.csv" -OutFile "$dst\$g.csv" -UseBasicParsing -ErrorAction Stop }
  catch { Add-Content "$dst\_missing.txt" "$g $($_.Exception.Message)" }
  Start-Sleep -Milliseconds 300
}
Get-FileHash "$dst\*.csv" -Algorithm SHA256 | Select-Object Hash, Path | Export-Csv "$dst\_sha256.csv" -NoTypeInformation -Encoding utf8
(Get-ChildItem "$dst\*.csv" | Where-Object Name -ne "_sha256.csv").Count   # kỳ vọng 60
```

Báo lại cho tôi: số file, nội dung `_missing.txt` (nếu có). File `_sha256.csv` sẽ được ghi vào manifest ở 2c.

## Nguồn 2 (dự phòng, chỉ khi nguồn 1 thiếu trận): stats.nba.com `playbyplayv2` qua gói `nba_api`

- **Là gì:** cùng bảng với nguồn 1, nhưng gọi trực tiếp API của NBA. Có cùng cột `EVENTNUM`.
- **Giấy phép / điều khoản:**
  - `nba_api`: MIT.
  - Dữ liệu: điều khoản NBA.com (phi thương mại). API giới hạn tốc độ và hay chặn IP của cloud/VPN, nên nghỉ 1 giây giữa các lần gọi.
- **Rủi ro:** tôi chưa xác minh được `playbyplayv2` còn trả dữ liệu cho mùa 2015-16 vào lúc này (12/2026). `playbyplayv3` dùng `actionNumber` thay cho `EVENTNUM`, nên phải kiểm lại việc khớp với `eventId` trước khi dùng. Nếu v2 trả rỗng thì báo tôi, đừng tự đổi sang v3.
- **Dung lượng:** tương đương nguồn 1. Mỗi lần gọi khoảng 1–3 s.
- **Cài đặt:** cài vào một venv riêng để không đổi môi trường của dự án.

```powershell
python -m venv $env:TEMP\pbp_venv
& $env:TEMP\pbp_venv\Scripts\pip install nba_api pandas
& $env:TEMP\pbp_venv\Scripts\pip show nba_api | Select-String Version      # ghi lại phiên bản
$dst = "data\external\pbp\nba_api_v2"; New-Item -ItemType Directory -Force $dst | Out-Null
# chỉ các trận trong _missing.txt của nguồn 1 (một game_id mỗi dòng, cột đầu)
Get-Content data\external\pbp\sealneaward_5c9ee6e\_missing.txt | ForEach-Object {
  $g = ($_ -split " ")[0]
  & $env:TEMP\pbp_venv\Scripts\python -I -c "import sys,time; from nba_api.stats.endpoints import playbyplayv2 as p; df=p.PlayByPlayV2(game_id=sys.argv[1], timeout=60).get_data_frames()[0]; df.to_csv(sys.argv[2], index=False, encoding='utf-8'); print(sys.argv[1], len(df)); time.sleep(1)" $g "$dst\$g.csv"
}
```

## Không dùng

- **hoopR / ESPN:** play-by-play của ESPN có id riêng, không có `EVENTNUM`. Muốn dùng thì phải nối bằng thời gian, nên không đáp ứng yêu cầu "cùng event number".
