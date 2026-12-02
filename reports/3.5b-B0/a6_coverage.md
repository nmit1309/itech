# A6: độ phủ bộ gắn thẻ ghi chú v2 (thống kê mô tả)

Sinh bởi `scripts/a6_tag_coverage.py --seed 20261203`. Ghi chú có nội dung: 109.

| Thẻ | v1 | v2 |
|---|---|---|
| possession_cut_error | 14 | 18 |
| free_throw | 1 | 1 |
| inbound | 1 | 1 |
| two_phase | 2 | 2 |
| early_offense | 27 | 27 |
| player_id_error | 4 | 4 |
| screen_false_positive | 8 | 11 |
| screen_missed | 1 | 1 |
| handler_misassign | 2 | 2 |
| pick_and_pop | 2 | 2 |
| handoff | 3 | 3 |
| post_up | 1 | 1 |
| low_confidence | 12 | 12 |
| backcourt_time | — | 3 |
| **ít nhất một thẻ** | 63 | 70 |

## 15 ghi chú mới (không thuộc mẫu 3.5b-0, seed 20261203)

| possession_id | final_label | thẻ v2 | ghi chú |
|---|---|---|---|
| 0021500495_0148 | unclear | possession_cut_error, early_offense | phòng thủ về đủ từ giây 1 (không phải fast break); 127 giữ bóng dọc biên trên giây 2-6 với 738 bám, ~26 ft cách rổ; 207/572 tụ gần góc rổ với 323/135; không chặn (n_screens 0/0); không thấy hành động kết thúc, chưa thấy giây 7; cùng loại 0493_0097, 0498_0149 |
| 0021500492_0176 | unclear | possession_cut_error | 3,6 s, bóng ở giữa sân (x≈58), cách rổ ≥30 ft, đồng đội ở nửa sân sau, nghi bóng chết/lỗi tracking |
| 0021500493_0107 | isolation | (none) | luật 0,85 (margin 0,4), 11,7 s, share 0,92, không chặn |
| 0021500503_0112 | pick_and_roll | (none) | 144 giữ bóng ~8 s với 330 bám; 216 chặn 330 giây 5-6, cuộn vào rổ giây 8-9; 144→188 giây 9, 188→216 sát rổ giây 10-11 (P&R có một lần chuyền thêm); chưa chắc 216 có cản được 330; kết quả cuối cùng không rõ |
| 0021500494_0173 | unclear | player_id_error | 156 giữ bóng ~7 s ở gần giữa sân (~35 ft cách rổ) với 456 áp sát, đồng đội đứng yên; giây 7-8 chuyền xuống phía dưới phải; không chặn (0/0); possession không tiếp cận rổ (min 24,4 ft); hai cầu thủ cùng ID 156 nên n_handlers=1 và luật isolation 1,0 không đáng tin; cùng loại 0495_0148, 0493_0097 |
| 0021500502_0101 | pick_and_roll | (none) | luật 0,5 (margin 0,38), hai hàm cùng thấy 1 screen, 7,0 s |
| 0021500503_0061 | isolation | early_offense | luật 0,85 (margin 0,4), nhưng 5,6 s đầu ở nửa sân sau nên có thể là early offense |
| 0021500494_0109 | unclear | (none) | 4,4 s, spread 30,5 ft, bóng không vào gần rổ hơn 18,8 ft, phần lớn cầu thủ ở nửa sân sau |
| 0021500495_0228 | fast_break | (none) | luật 0,75 (margin 0,35), 3,9 s, qua nửa sân 0,7 s, ball_speed 20 ft/s |
| 0021500492_0171 | pick_and_roll | (none) | luật 0,7 (margin 0,25), cả hai hàm thấy 1 screen, 12,4 s |
| 0021500494_0204 | unclear | possession_cut_error | 2,6 s, ball_x_start = 83,7 (bóng bắt đầu sát rổ), cùng kiểu với 0491_0106, nghi putback |
| 0021500492_0166 | pick_and_roll | (none) | luật 0,7 (margin 0,45), cả hai hàm đều thấy 1 screen, 15,2 s. Possession dài nên nên đưa vào nhóm nhờ người duyệt |
| 0021500502_0004 | isolation | post_up, low_confidence | [post-up?] 976 giữ bóng biên trên giây 1-3 với 225 bám, 976→730 giây ~4; 730 giữ bóng ~5 s (giây 5-9) cách rổ ~7 ft ở phía trên khu rổ với 495 bám sát, 976 rời xuống phía dưới giây 6-10; bóng ở rổ giây 10 (min 0,16 ft); n_screens cũ 1/mới 0: giây 3 cụm 991/935/980 chụm ở xa bóng (~18-20 ft) nên chưa thấy chặn; luật P&R 0,5 margin 0,42; độ tin thấp-TB |
| 0021500494_0183 | pick_and_roll | (none) | 156 giữ bóng ~100%, đứng riêng bên trái giây 5-8, 138 chặn hậu vệ 456 giây 8-9 rồi 156 vào rổ qua đường dưới; n_screens=1 khớp; chưa xem giây 11-16 |
| 0021500493_0180 | motion_offense | early_offense | phòng thủ về đủ từ giây 1 (không phải fast break); 734→171 (giây 4)→703 (giây 5, chuyền dài)→926 (giây 8)→703 cắt vào rổ giây 9, bóng sát rổ (min 0,15 ft); không chặn (0/0); 4 người cầm bóng, 3 lần đổi; luật fast_break/motion cùng 1,0 |

Có thẻ: 7/15.

## Soát tay 15 ghi chú mới (Claude đọc từng ghi chú)

- **Thẻ sai nghĩa: 0.**
- **Không có thẻ và không có gì để gắn: 5.** 0493_0107, 0502_0101, 0495_0228, 0492_0171, 0494_0183 chỉ nhắc lại điểm luật, thời lượng hoặc số screen khớp.
- **Bỏ sót hoàn toàn: 3/10** ghi chú có ý cần gắn:
  - 0494_0109 (unclear): "phần lớn cầu thủ ở nửa sân sau", bóng không vào gần rổ. Thuộc nhóm bóng chết/cắt sai.
  - 0503_0112 (PnR): "chưa chắc", "kết quả cuối cùng không rõ". Thuộc nhóm độ tin thấp.
  - 0492_0166 (PnR): "nên đưa vào nhóm nhờ người duyệt". Thuộc nhóm độ tin thấp; pattern `nho duyet` không khớp "nhờ người duyệt".
- **Bỏ sót một phần: 2.**
  - 0494_0173 có `player_id_error` nhưng thiếu `handler_misassign` ("nên n_handlers=1").
  - 0502_0004 thiếu `screen_false_positive` ("n_screens cũ 1/mới 0 … chưa thấy chặn").
- **Độ phủ:** 7/10 ghi chú cần gắn có ít nhất một thẻ; 5/10 có đủ mọi thẻ đúng. Mẫu nhỏ, chỉ mang tính mô tả. Số đếm thẻ trên toàn bộ 109 ghi chú vẫn là **cận dưới**, nhất là với `low_confidence` và `possession_cut_error`.
- Không lặp thêm vòng nữa trên chính mẫu này: thêm từ khóa cho 15 ghi chú vừa soát rồi báo độ phủ trên cùng mẫu sẽ thổi phồng con số.
