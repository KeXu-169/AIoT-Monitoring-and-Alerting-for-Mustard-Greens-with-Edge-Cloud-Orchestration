# Code cho KHÓA LUẬN TỐT NGHIỆP (KLTN) — Cloud, GRU/LSTM, DQN-CAECO

Không gồm App và Node ESP32 (bạn đã giữ bản đúng, không cần gửi lại).

## Cấu trúc

```
Cloud/                  Code Cloud mới nhất (server /forecast, /chat; RAG; Chatbot; AI Agent)
  cloud_server_run.py    Server chính (endpoint /forecast, /chat, ...)
  agent/                 AI Agent (orchestrator, rag.py, threshold_lookup.py, llm_client.py)
  chatbot/                Chatbot RAG (chat.py, đánh giá RAGAS/category)
  data/                   Kho tri thức RAG (faiss.index, knowledge_corpus.json, threshold.json)
  labeling_config.json, lstm_forecaster.pth   (model LSTM dùng tại Cloud)
  analysis_exp1/, experiment_logs/            Log/phân tích thực nghiệm 20 giờ

  ĐàXÓA khỏi bản gốc trước khi gửi: firebase-key.json, cloud_data.db, cloud_data_backup_test.db,
  edge_data.db — đây là khóa Firebase và dữ liệu runtime, không phải code, và firebase-key.json
  tuyệt đối không được đưa lên GitHub công khai (giữ đúng ràng buộc bảo mật đã thống nhất từ đầu).
  Nếu cần file khóa để chạy lại, lấy trực tiếp từ bản bạn đang giữ trên máy/Pi, không lấy từ đây.

DQN-CAECO_train/        Code huấn luyện DQN-CAECO (mô hình luận văn: 5 lớp, 3 mức mạng, chỉ mô phỏng)
  train.py               Huấn luyện chính
  env.py, config.py, baseline.py, evaluate.py, sanity_check.py, demo.py
  export_onnx.py          Xuất ONNX (model cuối: models/dqn_caeco_V7.onnx == dqn_caeco_thesis.onnx
                           đang dùng trong PL2/Manuscript, đã đối chiếu khớp md5)
  export_dqn_header.py, esp32_eval.py, pi_eval.py   Kiểm tra lại trên ESP32-S3/Raspberry Pi 5 thật
  models/                 V1-V6 (các vòng thử nghiệm trước) + model cuối (dqn_caeco_V7.onnx, best_model.zip)

GRU_LSTM_train/          Notebook huấn luyện GRU (Edge) và LSTM (Cloud), bản cuối cùng dùng cho PL2
  GRU_training.ipynb      Chuyển trực tiếp từ train_gru.py (đã có sẵn mốc "CELL n" trong code gốc)
  LSTM_training.ipynb     Chuyển từ 03_train_lstm.py, chia theo khối logic (nạp dữ liệu, model,
                           vòng lặp huấn luyện, đánh giá/lưu)
  common.py                Hàm dùng chung (load dữ liệu, chia tập, chuẩn hóa) — LSTM notebook import module này
  labeling_config.json      Cấu hình ngưỡng/trọng số gán nhãn (dùng chung GRU + Edge + Cloud)
  dataset_labeled.csv        Bộ dữ liệu đã sửa lỗi rò rỉ, đã gán nhãn (52958 bản ghi)
  final_models/              gru_classifier.onnx/.pth, gru_config.json, lstm_forecaster.pth — model cuối
                              cùng khớp đúng Bảng 4.1/4.5 trong PL2 (đã đối chiếu ở lần trước)
  results_reference/         Log/report gốc (gru_log.txt, lstm_test_report.txt, data_stats.txt...) để
                              đối chiếu khi chạy lại 2 notebook trên

  Lưu ý: 2 notebook KHÔNG có chú thích/giải thích thêm ngoài tiêu đề "Cell n" đánh dấu từng bước —
  giữ nguyên code gốc, không thêm bớt nội dung.
```

## ⚠️ CHƯA TÌM THẤY: code Edge (vòng lặp chính chạy trên Raspberry Pi 5)

Tôi đã rà toàn bộ không gian làm việc của phiên này (tìm theo RPi.GPIO, gpiozero, smbus, LoRa,
SX1278, cổng serial nhận dữ liệu từ Node, v.v.) nhưng KHÔNG tìm thấy code vòng lặp chính của Edge —
tức phần: nhận dữ liệu LoRa từ Node ESP32, chạy GRU + DQN-CAECO để quyết định, điều khiển LCD/LED/còi/
mái che/bơm qua GPIO, hỏi Cloud mỗi 2 giây để nhận lệnh thủ công, ghi Firestore.

Có thể vì phần này chưa từng được tải lên trong phiên làm việc này (chỉ tồn tại trên Raspberry Pi 5
thật của bạn), khác với Cloud/DQN-CAECO/GRU-LSTM ở trên vốn đã được tải lên và xử lý qua nhiều lần
trong các phiên trước. Nếu bạn cần tôi rà soát/cập nhật phần Edge này, vui lòng gửi lại đúng thư mục
code đang chạy trên Raspberry Pi 5 (ví dụ: file main loop, cấu hình GPIO, phần gọi GRU/DQN-CAECO tại
Edge) để tôi đối chiếu và tổng hợp, tương tự như đã làm với Cloud.
