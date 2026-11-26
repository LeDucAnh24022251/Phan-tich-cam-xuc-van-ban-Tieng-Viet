# Phân tích cảm xúc văn bản tiếng Việt (Vietnamese Emotion & Sentiment Analysis)

Dự án xây dựng, so sánh và triển khai các mô hình phân tích cảm xúc văn bản tiếng Việt cho cả bài toán **Đơn cảm xúc (Single-label)** và **Đa cảm xúc theo khía cạnh (Multi-label Aspect-Based Sentiment Analysis)**.

---

## 1. Cấu trúc thư mục

```text
Emotion-analysis/
├── app.py                              # Ứng dụng web demo (Streamlit)
├── requirements.txt                    # Danh sách thư viện phụ thuộc
├── data/
│   ├── raw/                            # Dữ liệu gốc (UIT-VSFC, VLSP, UIT-ViSFD)
│   ├── processed/                      # Dữ liệu sau tiền xử lý (tạo bởi notebook 01)
│   ├── models/                         # Trọng số mô hình (.joblib, .pt)
│   └── results/                        # Kết quả đánh giá, confusion matrix, errors.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb      # Khám phá dữ liệu & tiền xử lý văn bản
│   ├── 02_baseline_tfidf_lr.ipynb      # Huấn luyện & đánh giá Baseline (TF-IDF + LR)
│   ├── 03_bilstm.ipynb                 # Huấn luyện & đánh giá BiLSTM (PyTorch)
│   ├── 04_phobert.ipynb                # Mô hình Transformer: PhoBERT (Đang phát triển)
│   └── 05_error_analysis.ipynb         # Tổng hợp & phân tích lỗi (Đang phát triển)
└── src/
    ├── utils.py                        # Đọc/lưu CSV, chuẩn hóa văn bản, tách từ PyVi
    └── models.py                       # Kiến trúc BiLSTM, hàm nạp mô hình & dự đoán cho app
```

---

## 2. Hướng dẫn cài đặt

Yêu cầu **Python 3.10+** (khuyến nghị tạo môi trường ảo để tránh xung đột thư viện).

```powershell
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Nếu dùng Linux/macOS: source .venv/bin/activate)

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt
```

> **Lưu ý về PyTorch:** Mặc định `pip install -r requirements.txt` cài bản PyTorch chuẩn. Nếu máy có GPU NVIDIA và muốn huấn luyện BiLSTM / PhoBERT nhanh hơn, hãy cài PyTorch kèm CUDA tương ứng từ [pytorch.org](https://pytorch.org/get-started/locally/) trước khi cài các gói còn lại.

---

## 3. Hướng dẫn tải và chuẩn bị dữ liệu

Dự án sử dụng 3 bộ dữ liệu tiếng Việt chuẩn:

| Bộ dữ liệu | Bài toán | Số nhãn | Cột văn bản / nhãn | Nguồn tham khảo |
| :--- | :--- | :---: | :--- | :--- |
| **UIT-VSFC** | Đơn cảm xúc (Phản hồi sinh viên) | 3 (`0`: Negative, `1`: Neutral, `2`: Positive) | `sentence` / `sentiment` | UIT-NLP (`uit-nlp/vietnamese-students-feedback`) |
| **VLSP** | Đơn cảm xúc (Đánh giá chung) | 3 (`negative`, `neutral`, `positive`) | `Data` / `Class` | VLSP 2016 Sentiment Analysis |
| **UIT-ViSFD** | Đa cảm xúc theo khía cạnh (Điện thoại) | 30 nhãn dạng `ASPECT#SENTIMENT` | `comment` / `label` | UIT-NLP (`UIT-ViSFD`) |

### Cách bố trí file dữ liệu
Tải các tập dữ liệu về (hoặc xuất từ Hugging Face `datasets` sang CSV) và đặt đúng cấu trúc thư mục và tên file như sau:

```text
data/raw/
├── UIT-VSFC/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
├── VLSP/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── UIT-ViSFD/
    ├── train.csv
    ├── validation.csv
    └── test.csv
```

> Tên cột của từng dataset được cấu hình tập trung trong `COLUMN_CONFIG` tại `src/utils.py`. Nếu dữ liệu tải về có tên cột khác, bạn có thể đổi tên cột trong CSV hoặc cập nhật lại `COLUMN_CONFIG`.

---

## 4. Hướng dẫn tiền xử lý & Huấn luyện mô hình

Chạy lần lượt các notebook trong thư mục `notebooks/` theo đúng thứ tự:

### Bước 1: Khám phá dữ liệu & Tiền xử lý (`notebooks/01_eda_preprocessing.ipynb`)
* Kiểm tra phân bố nhãn, độ dài câu, tỷ lệ teencode trên 3 bộ dữ liệu gốc.
* Chuẩn hóa Unicode (NFC), chuyển chữ thường, gom dấu câu lặp và chuyển đổi teencode theo từ điển `TEENCODE` trong `src/utils.py`.
* **Đầu ra:** Sinh các file đã làm sạch vào `data/processed/<TÊN_DATASET>/{train,validation,test}.csv`.

### Bước 2: Huấn luyện mô hình Baseline cổ điển (`notebooks/02_baseline_tfidf_lr.ipynb`)
* Sử dụng `Pipeline` gồm `TfidfVectorizer` (tách từ tiếng Việt bằng `PyVi`, `ngram_range=(1, 2)`, `sublinear_tf=True`) và `LogisticRegression` (`class_weight="balanced"`).
* Tinh chỉnh hệ số điều chuẩn `C` trên tập `validation` (`[0.5, 1, 5, 10]`) theo `Macro-F1`.
* Với bài toán đa nhãn `UIT-ViSFD`, sử dụng `OneVsRestClassifier(LogisticRegression)`.
* **Đầu ra:** Lưu 3 file mô hình vào `data/models/tfidf_lr_{UIT-VSFC,VLSP,UIT-ViSFD}.joblib`.

### Bước 3: Huấn luyện mô hình BiLSTM (`notebooks/03_bilstm.ipynb`)
* Xây dựng từ điển `Vocabulary` từ tập `train`, mã hóa chuỗi tokens (tách từ bằng `PyVi`) với `max_len` cố định (`64` cho đơn nhãn, `80` cho đa nhãn).
* Kiến trúc `BiLSTMClassifier` (PyTorch) kết hợp **Masked Average Pooling + Masked Max Pooling**.
* Tinh chỉnh các cấu hình `(embed_dim, hidden_dim, dropout, lr, max_len)` trên tập `validation` với Early Stopping.
* **Đầu ra:** Lưu 3 checkpoint tốt nhất vào `data/models/bilstm_{UIT-VSFC,VLSP,UIT-ViSFD}.pt`.

### Bước 4: PhoBERT & Phân tích lỗi *(Đang phát triển)*
* `notebooks/04_phobert.ipynb`: Fine-tuning mô hình `vinai/phobert-base-v2`.
* `notebooks/05_error_analysis.ipynb`: So sánh toàn diện và phân tích lỗi chuyên sâu giữa 3 hướng tiếp cận.

---

## 5. Hướng dẫn đánh giá & Kết quả thực nghiệm

### Cách xem và kiểm tra kết quả đánh giá
Sau khi chạy xong các notebook huấn luyện, toàn bộ chỉ số đánh giá được tự động xuất ra thư mục `data/results/`:
* **Baseline (TF-IDF + LR):** `data/results/<TÊN_DATASET>/`
* **BiLSTM:** `data/results/bilstm/<TÊN_DATASET>/`

Trong mỗi thư mục kết quả gồm 4 file:
* `validation_results.csv`: Bảng so sánh tất cả cấu hình thử nghiệm trên tập `validation`.
* `test_results.csv`: Kết quả cuối cùng của cấu hình tốt nhất trên tập `test`.
* `confusion.csv`: Ma trận nhầm lẫn trên tập `test` (hoặc thống kê `TP/FP/FN/TN` cho 30 khía cạnh của `UIT-ViSFD`).
* `errors.csv`: Danh sách các mẫu bị dự đoán sai trên tập `test` phục vụ phân tích lỗi.

### Kết quả Benchmark hiện tại (Test Set)

#### Bài toán Đơn cảm xúc (`UIT-VSFC` & `VLSP`)

| Bộ dữ liệu | Mô hình | Test Accuracy | Test Macro-F1 |
| :--- | :--- | :---: | :---: |
| **UIT-VSFC** | TF-IDF + Logistic Regression | **0.8885** | 0.7491 |
| **UIT-VSFC** | BiLSTM (AvgPool + MaxPool) | 0.8800 | **0.7562** |
| **VLSP** | TF-IDF + Logistic Regression | **0.7057** | **0.7055** |
| **VLSP** | BiLSTM (AvgPool + MaxPool) | 0.6667 | 0.6662 |

#### Bài toán Đa cảm xúc theo khía cạnh (`UIT-ViSFD`)

| Mô hình | Exact Match | Macro-F1 | Micro-F1 | Hamming Loss |
| :--- | :---: | :---: | :---: | :---: |
| **TF-IDF + OneVsRest LR** | **0.2364** | **0.5254** | **0.7185** | **0.0573** |
| **BiLSTM (AvgPool + MaxPool)** | 0.0754 | 0.4453 | 0.6308 | 0.0976 |

---

## 6. Chạy ứng dụng Web Demo (Streamlit)

Sau khi đã có các file mô hình trong `data/models/`, khởi chạy giao diện tương tác bằng lệnh:

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Ứng dụng gồm 3 tab chính:
1. **Tiền xử lý & Baseline cổ điển:** Xem trực tiếp kết quả chuẩn hóa, tách từ PyVi và dự đoán từ mô hình TF-IDF + LR.
2. **Mô hình BiLSTM:** Dự đoán trực tiếp bằng checkpoint PyTorch, hiển thị thống kê token và biểu đồ xác suất.
3. **PhoBERT & Phân tích lỗi:** So sánh nhanh benchmark hiện có và duyệt các mẫu dự đoán sai từ `errors.csv`.
