# Phát hiện bạo lực — CNN + BiLSTM + Attention

## Webcam kết hợp hai model

Camera dùng `checkpoints/mobilenet_bilstm_attention.pt` và model cũ
`checkpoints/resnet50_bilstm_attention.pt` (dự phòng `best2.pt`). Điểm bạo lực
là trung bình 50/50 của hai model, với ngưỡng của MobileNet (hiện tại 0.5).
Bộ lọc chuyển động và MoViNet hiện có tiếp tục xử lý điểm kết hợp.
Trang upload giữ nguyên model cũ. Khởi động lại backend để nạp thay đổi.

`/health` trả đường dẫn hai checkpoint và `webcam_ensemble`.
`/predict/live` trả `model_probs.primary` (MobileNet) và
`model_probs.secondary` (model cũ) trước bộ lọc. Hai lượt suy luận làm tăng
độ trễ; cần đo trên webcam thực tế để chọn trọng số và ngưỡng.

Dự án dùng **notebook Kaggle để train** và **FastAPI để chạy web localhost**.
Mô hình phân loại cả clip thành `non_violence` hoặc `violence`.

## 1. Cài đặt và chạy web

Cần Python 3.10+ và checkpoint PyTorch tương thích.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn src.api:app --host 127.0.0.1 --port 8001 --loop asyncio:SelectorEventLoop
```

Có thể chạy `run_web.bat` sau khi kích hoạt môi trường Python.
Trên Windows nên giữ `--loop asyncio:SelectorEventLoop`: vòng lặp mặc định (Proactor) in lỗi
`WinError 10054` và có thể ngừng nhận kết nối khi trình duyệt ngắt request (tắt camera, tải lại trang).

- Upload: `http://127.0.0.1:8001/`
- Webcam: `http://127.0.0.1:8001/live`
- History: `http://127.0.0.1:8001/history`
- Model status: `http://127.0.0.1:8001/health`

### Open the web app and API from a phone on the same Wi-Fi

The web app and API both run on the computer. The phone only opens the app hosted there; it does not need Python or a separate API process. Frontend API calls use the same origin, so CORS configuration is unnecessary.

1. On Windows, run `run_web.bat` to expose the app and API on the LAN. Open the printed IP address in the phone browser (for example, `http://192.168.1.20:8001`). Allow Python through Windows Firewall on a **Private** network if prompted.
2. Upload, history, statistics, and settings work over HTTP. To use the **phone camera**, run `run_webcam_phone.bat` instead of `run_web.bat`, then open the printed URL `https://<computer-IP>:8001/live`. The browser will warn about the self-signed certificate; proceed to the page and grant camera access. HTTPS is required because browsers allow `getUserMedia` only in a secure context. Do not run both scripts at once because they use port 8001.
3. Keep the computer and phone on the same Wi-Fi, without guest-network/AP isolation. Use the LAN IP printed by the script, not `127.0.0.1` on the phone. If the IP changes after reconnecting, rerun the HTTPS script to generate a certificate for the new IP.

Requests from the phone, including uploads and `/predict/live`, are processed on the computer using its model/checkpoint, CPU/GPU, history database, and storage. Performance depends on the host computer and local network.
The app login is disabled when `APP_USER` and `APP_PASSWORD` are empty. Before exposing it to a shared or untrusted Wi-Fi network, set both in `.env` (see `.env.example`) and restart the server.

Web đọc `checkpoints/best.pt` khi khởi động. Sau khi thay checkpoint, cần restart web.
Kiến trúc và ngưỡng trong checkpoint được ưu tiên so với `configs/default.yaml`.

## 2. Train trên Kaggle

Mở `notebooks/kaggle_train_cnn_lstm.ipynb`. Notebook chứa model, tiền xử lý,
huấn luyện, chọn ngưỡng và đánh giá; không cần upload thư mục `src` lên Kaggle.

1. Add Input AIRTLab với thư mục `non-violent/cam1`, `non-violent/cam2`, `violent/cam1`, `violent/cam2`.
2. Giữ `DATA_MODE='airtlab'`, kiểm tra `DATA_ROOT` đã điền; đặt `INIT_CHECKPOINT` nếu fine-tune từ checkpoint cũ.
3. Bật GPU và chạy các cell theo thứ tự.
4. Tải `best.pt` cùng báo cáo trong thư mục Output `webcam_cnn_lstm`.
5. Chép checkpoint về `checkpoints/best.pt` rồi restart web.

Chế độ AIRTLab tự tạo `manifest.csv` trong Output và chia theo cặp camera cùng tình huống.
Nếu một góc quay ngắn hơn 2,25 giây, cả cặp bị loại và ghi vào `excluded_airtlab.csv`.
Các số liệu ở chế độ này là kết quả **AIRTLab/external**, chưa phải độ chính xác webcam thật.
Đây là chia theo tình huống, không bảo đảm độc lập theo người vì thiếu ID diễn viên/buổi quay.

Khi có video webcam, đổi `DATA_MODE='manifest'` và chỉnh `MANIFEST_PATH` tới CSV của bạn.
Manifest có các cột:

```csv
path,label,group_id,split,domain
videos/session01_normal.mp4,0,session01,train,webcam
videos/session01_fight.mp4,1,session01,train,webcam
```

Đây chỉ là ví dụ định dạng. Cần đủ hai lớp cho cả train, validation và test webcam.

- Nhãn: `0 = non_violence`, `1 = violence`.
- `path` tương đối với thư mục chứa manifest.
- `group_id` gộp các clip cùng người/buổi quay/video nguồn để tránh lẫn giữa các tập.
- `split`: `train`, `val`, `test`.
- `domain`: `webcam` hoặc `external` cho dữ liệu ngoài như RLVS.

Video cần có nhãn nhất quán theo đoạn, FPS hợp lệ và dài ít nhất 2,25 giây.
Notebook lấy 16 frame cách nhau 150 ms, chọn checkpoint và ngưỡng bằng validation của domain tương ứng,
sau đó đánh giá riêng trên test. Dữ liệu gốc tại `data/raw` được giữ để chuẩn bị Input khi cần;
notebook không tự đọc thư mục này. Manifest webcam cần chuẩn bị thủ công.

## 3. Quay video và kiểm tra

Quay một clip webcam:

```powershell
python record_webcam.py --output data/webcam_tests/test01.mp4 --seconds 10
```

Kiểm tra model và notebook bằng bộ kiểm thử offline:

```powershell
python -m unittest discover -s tests -p test_kaggle_notebook.py -v
```

Video tổng hợp trong kiểm thử chỉ dùng để xác minh code, không đo độ chính xác thực tế.

Có thể suy luận file bằng CLI:

```powershell
python -m src.infer --video data/webcam_tests/test01.mp4 --checkpoint checkpoints/best.pt
```

**Giới hạn hiện tại:** đường upload/CLI lấy cửa sổ frame liên tiếp, còn notebook webcam
lấy frame theo thời gian. Kết quả hai luồng chưa thể so trực tiếp. Webcam lấy khoảng mỗi
150 ms, giữ 16 frame; nên đánh giá sau khi buffer đầy. Frontend vẫn cho request từ 8 frame
ở giai đoạn khởi động. Khung HOG trên giao diện là khung người hoặc khung mặc định,
không xác định riêng người nào đang bạo lực.

## 4. Fine-tune cho webcam

Model gốc (`best2.pt`) học trên RWF-2000 (camera an ninh). Để webcam dự đoán đúng,
fine-tune thêm bằng clip quay từ chính webcam:

1. **Thu thập:** mở trang Camera, bật camera, dùng khung "Thu thập dữ liệu webcam".
   Mỗi lần bấm quay clip 4 giây (đếm ngược 3 giây), lưu vào
   `data/webcam_dataset/violence/` hoặc `data/webcam_dataset/non_violence/`.
   Nên có 100–200 clip mỗi lớp; lớp không bạo lực cần nhiều cử động mạnh
   (ôm, nhảy, tập thể dục, vẫy tay, đi lại) và cả cảnh phòng trống.
2. **Chia tập:** tự động theo tên file (~70% train, 10% val, 20% test), xem
   `src/data/webcam_dataset.py`. Không cần tạo manifest.
3. **Đánh giá trước fine-tune:**
   `python -m src.eval_webcam --checkpoint checkpoints/best2.pt --threshold 0.75`
4. **Fine-tune** trên Kaggle/Colab (GPU): upload `data/webcam_dataset` và `best2.pt`,
   sửa `WEBCAM_ROOT`, `INIT_CHECKPOINT` và `EXTRA_DATASETS` (RWF-2000, RLVS, AIRTLab — các bộ `best2.pt` đã học, để model không quên) trong
   `notebooks/finetune_webcam.py` rồi chạy. Chép `best_webcam.pt` về `checkpoints/`.
5. **Đánh giá sau fine-tune:**
   `python -m src.eval_webcam --checkpoint checkpoints/best2.pt checkpoints/best_webcam.pt`
6. Restart web. Trang Camera tự dùng `checkpoints/best_webcam.pt` nếu có, với ngưỡng
   đã chọn trên tập val; trang Upload vẫn dùng `best2.pt`.

## 5. Cấu trúc đang sử dụng

```text
notebooks/kaggle_train_cnn_lstm.ipynb   Train và đánh giá trên Kaggle
src/api.py                           Trang web và API
src/infer.py                         Nạp checkpoint, suy luận video/frame
src/history.py                       SQLite và lưu ảnh/video lịch sử
src/models/cnn_lstm.py                ResNet18/50 + BiLSTM + Attention
src/data/preprocess.py               Chia cửa sổ video cho suy luận
src/data/transforms.py               Resize/crop và chuẩn hóa frame
src/data/webcam_dataset.py           Đọc và chia tập dữ liệu webcam
src/eval_webcam.py                   Đánh giá checkpoint trên clip webcam
notebooks/finetune_webcam.py         Fine-tune best2.pt bằng dữ liệu webcam
src/utils/config.py                  Đọc cấu hình và đường dẫn project
src/utils/viz.py                     Vẽ attention cho video upload
src/smoke_test.py                     Kiểm tra forward model không cần dataset
web/                                 Giao diện upload, webcam, lịch sử
configs/default.yaml                 Cấu hình dự phòng cho backend
checkpoints/best.pt                   Model web hiện sử dụng
data/raw/                            Video nguồn để chuẩn bị dataset
data/webcam_tests/                    Video webcam để kiểm tra
data/history.db                      Lịch sử nhận diện
storage/                             Video/ảnh được lịch sử sử dụng
reports/outputs/                      Kết quả suy luận
tests/test_kaggle_notebook.py          Kiểm thử notebook và tương thích backend
record_webcam.py                      Công cụ quay webcam
run_web.bat                          Khởi động web trên Windows
```

Luồng train local/pipeline demo cũ đã được gỡ; huấn luyện và đánh giá dataset thực hiện trong notebook Kaggle.

## 6. Thí nghiệm theo góp ý phản biện

Hai checkpoint đang triển khai: `checkpoints/base_best.pt` (tải lên, MobileNetV2–BiLSTM–Attention) và
`checkpoints/final_best.pt` (camera, R(2+1)D-18, 32 khung 224 px). Mọi script ghi commit git, SHA-256 của
checkpoint và manifest, và dự đoán của từng mẫu, nên mỗi con số trong bài đều truy được nguồn.
R(2+1)D-18 rất chậm trên CPU; khi chạy trên nhiều video, hãy dùng GPU (Kaggle T4 hoặc máy có CUDA).

### 6.1 Tập test độc lập theo phiên, người và địa điểm

1. Quay các phiên mới. Lập `data/field/clips.csv` gồm `path,label,session_id,persons,location`
   (`persons` là mã người, cách nhau bởi `;`, ví dụ `P03;P04`).
2. Chia tập. Người và phòng đã có trong MyWebcam phải khai báo là "đã thấy" để không vào test:
   `python -m src.research.group_split data/field/clips.csv --test-locations L3,L4 --seen-persons P01,P02 --seen-locations L1`
   Lệnh ghi `split.csv` và `split_report.json`, và dừng nếu một phiên, người, địa điểm hoặc tệp
   trùng SHA-256 nằm ở cả train và test. Có thể kiểm tra lại bất cứ lúc nào bằng `--check`.
3. Chạy cả hai checkpoint trên cùng tập test:
   `python -m src.research.eval_checkpoints data/field/split.csv --checkpoint checkpoints/base_best.pt checkpoints/final_best.pt`
   Kết quả nằm trong `reports/research/eval_split/`: `window_predictions.csv`, `video_predictions.csv`,
   `run_info.json`, và `report.md` (KTC Wilson, KTC F1 bootstrap theo nhóm, McNemar, kết quả theo địa điểm
   và theo phiên). Lệnh này cũng chạy được trên `manifest_resolved.csv` của notebook để dựng lại tập test
   749 video công khai. Thêm `--stride app` nếu muốn dùng bước trượt giãn như trang tải lên.

### 6.2 Luật tổng hợp trên video dài có mốc sự kiện

1. Hai người gán nhãn độc lập bằng `reports/label_review/annotate_events.html` (mở trực tiếp trong trình
   duyệt; video không rời máy). Mỗi người xuất một `annotations_<mã>.csv`; gộp hai tệp thành một CSV.
2. Chấm mọi cửa sổ của các video dài (bước 8 khung). Cột `split` (`val`/`test`) là tùy chọn:
   `python -m src.research.eval_checkpoints data/long/manifest.csv --split all --checkpoint checkpoints/base_best.pt checkpoints/final_best.pt --out reports/research/long`
3. So sánh bốn luật (đa số, k cửa sổ liên tiếp, max, trung bình có trọng số):
   `python -m src.research.temporal_rules reports/research/long --annotations data/long/annotations.csv --checkpoint base_best.pt`
   Báo cáo gồm kappa Cohen giữa hai người gán nhãn, recall/precision/F1 theo sự kiện, cảnh báo sai mỗi giờ,
   độ trễ phát hiện, F1 theo giây, và ΔF1 so với luật đa số (bootstrap theo nhóm). Tham số được chọn trên
   video `val`; nếu không có cột `split` thì dùng kiểm định chéo theo nhóm.

### 6.3 Cảnh báo sai mỗi giờ trên webcam không có bạo lực

Quay 1–2 giờ sinh hoạt bình thường trước camera (đi lại, ngồi, vẫy tay, nhiều người, bật/tắt đèn):
`python record_webcam.py --output data/calm/calm_01.mp4 --seconds 3600 --fps 30`
(file `.json` đi kèm ghi thời lượng thực tế). Sau đó phát lại bằng đúng logic của trang Camera:
`python -m src.research.false_alarms replay data/calm/*.mp4`
Hoặc mở trang Camera suốt buổi quay rồi đếm sự kiện đã lưu:
`python -m src.research.false_alarms history --start 2026-12-06T09:00 --end 2026-12-06T11:00`
Kết quả có KTC Poisson chính xác. Không có cảnh báo nào trong T giờ chỉ cho phép kết luận tỷ lệ < ~3/T mỗi giờ.

### 6.4 Mô hình nhẹ hơn cho luồng webcam

`src/models/light.py` gồm R(2+1)D-18 (112 px, trọng số Kinetics), X3D-M, MoViNet-A0 và TSM-MobileNetV2.
Huấn luyện trên GPU, dùng cùng manifest chia theo nhóm:
`python -m src.research.train_light manifest_resolved.csv --arch r2plus1d_18 --size 112 --frames 16`
Checkpoint mang sẵn `chosen_config`, nên `src.infer`, trang web và `eval_checkpoints` nạp được ngay.
Đo chi phí (kể cả kiến trúc chưa huấn luyện):
`python -m src.research.benchmark --threads 2 --checkpoint checkpoints/base_best.pt checkpoints/final_best.pt --arch r2plus1d_18@112x16 x3d_m@224x16 movinet_a0@172x16 tsm_mobilenet_v2@224x8`

## Email cảnh báo cho Upload và Webcam

Đặt `EMAIL_ALERTS_ENABLED=false` trong `.env` để tạm tắt email cho cả Upload và Webcam; đặt `true` để bật lại. Khởi động lại backend sau khi thay đổi.

Cấu hình `ALERT_TO`, `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` trong `.env` theo `.env.example`, rồi khởi động lại backend. SMTP dùng STARTTLS (mặc định cổng 587). Với Gmail, dùng mật khẩu ứng dụng cho tài khoản gửi.

- Upload: gửi một email sau khi lưu kết quả nếu nhãn toàn video là bạo lực hoặc có đoạn bạo lực, kể cả khi nhãn toàn video không bạo lực.
- Webcam: gửi một email khi sự kiện kết thúc và đã lưu lịch sử; không gửi theo từng frame hoặc lượt dự đoán.
- Giao diện hiển thị trạng thái gửi mail. Lỗi SMTP không làm mất kết quả phân tích hoặc bản ghi đã lưu.
- Kiểm thử không gửi email thật: `python -m unittest discover -s tests -p test_mail_alert.py -v`.

## Xuất báo cáo PDF

Trang Upload và Webcam tải trực tiếp file `.pdf` qua `/reports/pdf`, không cần in từ HTML. Backend dùng Matplotlib và font DejaVu Sans hỗ trợ tiếng Việt. Khởi động lại backend sau khi cập nhật source.
