# Hướng dẫn gán nhãn (góp ý 2)

Bảo điền `nhan_nguoi_A.csv`, Xướng điền `nhan_nguoi_B.csv`. **Làm riêng, không xem file của nhau, không bàn nhau.**

## Định nghĩa (thống nhất trước khi làm)
- **Bạo lực** = một người chủ động tấn công người khác bằng cơ thể: đấm, đá, tát, xô ngã, vật, đè, ghì cổ.
- **Không bạo lực**: đấm bao cát, tập võ một mình, thi đấu thể thao có trọng tài, ôm, vỗ vai, đùa không có đòn đánh, chạy nhảy, người ngồi/đứng, màn hình kết thúc TikTok, cảnh chuyển.
- Một người đứng thủ thế, nhảy múa hai tay nhưng chưa ra đòn: **chưa** tính là bạo lực.

## Cách ghi
1. Mở ảnh `anh_gan_nhan/<stt>_*.jpg` của từng video (mỗi ô ghi giây ở góc trên). Cần thì xem lại video ở trang Lịch sử.
2. **Bỏ qua khung màu và chữ Violence / Non-violence trên ảnh**: đó là dự đoán của mô hình, không phải đáp án.
3. Mỗi đoạn bạo lực ghi một dòng: `start_s` = giây của ô đầu tiên có đòn đánh, `end_s` = giây của ô cuối cùng còn đòn đánh + 0,5 (ví dụ 3.0 và 6.0).
4. Hai đoạn cách nhau dưới 2 giây thì gộp làm một.
5. Video không có bạo lực: để trống `start_s`, `end_s`. Video có 2 đoạn: chép thêm một dòng cùng tên video.
6. Không chắc: vẫn chọn một đáp án, ghi lý do ở cột `ghi_chu`.

## Xong thì
`python gop_y_2_tu_lich_su.py` (trong thư mục này) và báo lại để đưa kết quả vào bài.
