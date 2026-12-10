# Phân tích cảm xúc văn bản tiếng Việt

Dự án xây dựng, so sánh và triển khai các mô hình phân tích cảm xúc văn bản tiếng Việt cho cả bài toán **Đơn cảm xúc (Single-label)** và **Đa cảm xúc theo khía cạnh (Multi-label Aspect-Based Sentiment Analysis)**.

## 1. Cấu trúc thư mục

```
Emotion-analysis/
├── app.py                                # Ứng dụng web demo (Streamlit)
├── requirements.txt                      # Danh sách thư viện phụ thuộc
├── word2vec_vi_syllables_100dims.txt     # Pre-trained Word2Vec tiếng Việt (PhoW2V, 100 chiều)
├── data/
│   ├── raw/                              # Dữ liệu gốc (UIT-VSFC, VLSP, UIT-ViSFD)
│   ├── processed/                      # Dữ liệu sau tiền xử lý (tạo bởi notebook 01)
│   ├── models/                           # Trọng số mô hình (.joblib, .pt)
│   └── results/                          # Kết quả đánh giá, confusion matrix, errors.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb        # Khám phá dữ liệu & tiền xử lý văn bản
│   ├── 02_baseline_tfidf_lr.ipynb        # Huấn luyện & đánh giá Baseline (TF-IDF + LR)
│   ├── 03_bilstm.ipynb                   # Huấn luyện & đánh giá BiLSTM + Word2Vec (PyTorch)
│   ├── 04_phobert.ipynb                  # Fine-tune và đánh giá PhoBERT
│   └── 05_error_analysis.ipynb         # Tổng hợp & phân tích lỗi
└── src/
    ├── utils.py                          # Đọc/lưu CSV, chuẩn hóa văn bản, tách từ PyVi
    ├── models.py                         # Kiến trúc BiLSTM, nạp Word2Vec & dự đoán
    ├── phobert_inference.py              # Nạp checkpoint PhoBERT và suy luận cho app
    └── train_phobert.py                  # Huấn luyện, chọn checkpoint và đánh giá PhoBERT

```

## 2. Hướng dẫn cài đặt

Yêu cầu **Python 3.10+** (khuyến nghị tạo môi trường ảo để tránh xung đột thư viện).

```
# 1. Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1 # (Nếu dùng Linux/macOS: source .venv/bin/activate)

# 2. Cài đặt các thư viện cần thiết
pip install -r requirements.txt

```

> **Lưu ý về PyTorch/GPU:** Với GPU NVIDIA, khuyến khích cài bản PyTorch CUDA phù hợp trước khi cài `requirements.txt`. Ví dụ cho CUDA 13.0 trên Windows (giữ Torch và TorchVision cùng phiên bản tương thích):
>
> ```
> python -m pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
> 
> ```

## 3. Hướng dẫn tải và chuẩn bị dữ liệu

### 3.1. Bộ dữ liệu thực nghiệm

Dự án sử dụng 3 bộ dữ liệu tiếng Việt chuẩn:

| Bộ dữ liệu | Bài toán | Số nhãn | Cột văn bản / nhãn | 
| ----- | ----- | ----- | ----- | 
| [**UIT-VSFC**](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback) | Đơn cảm xúc (Phản hồi sinh viên) | 3 (`0`: Negative, `1`: Neutral, `2`: Positive) | `sentence` / `sentiment` | 
| [**UIT-ViSFD**](https://github.com/LuongPhan/UIT-ViSFD) | Đa cảm xúc theo khía cạnh (Điện thoại) | 30 nhãn dạng `ASPECT#SENTIMENT` | `comment` / `label` | 
| [**VLSP**](https://huggingface.co/datasets/ura-hcmut/vlsp2016) | Đơn cảm xúc (Đánh giá chung) | 3 (`negative`, `neutral`, `positive`) | `Data` / `Class` | 

### 3.2. Pre-trained Word2Vec cho BiLSTM

Để chạy notebook `03_bilstm.ipynb`, cần tải bộ vector từ vựng tiếng Việt đã huấn luyện trước từ **PhoW2V**, giải nén và đặt file vào thư mục gốc của dự án:

* **Nguồn tải:** [https://github.com/datquocnguyen/PhoW2V](https://github.com/datquocnguyen/PhoW2V)
* **Tên file:** `word2vec_vi_syllables_100dims.txt` (không gian vector 100 chiều cấp độ âm tiết).

### 3.3. Cách bố trí file dữ liệu

Tải các tập dữ liệu về (hoặc xuất từ Hugging Face `datasets` sang CSV) và đặt đúng cấu trúc thư mục và tên file như sau:

```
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

* **Đầu ra:** Lưu 3 file mô hình vào `data/models/baseline/{TÊN_DATASET}.joblib`.

### Bước 3: Huấn luyện mô hình BiLSTM + Word2Vec (`notebooks/03_bilstm.ipynb`)

* Xây dựng từ điển `Vocabulary` từ tập `train`, mã hóa chuỗi tokens (tách từ bằng `PyVi`) với `max_len` cố định (`64` cho đơn nhãn, `80` cho đa nhãn).

* Khởi tạo tầng Embedding từ **Pre-trained PhoW2V (`word2vec_vi_syllables_100dims.txt`, `dim=100`)** và giữ cố định trọng số embedding trong quá trình huấn luyện (`FREEZE_EMB = True`).

* Kiến trúc `BiLSTMClassifier` (PyTorch) kết hợp **Masked Average Pooling + Masked Max Pooling**.

* Tinh chỉnh các cấu hình `(hidden_dim, dropout)` trên tập `validation` với Early Stopping.

* **Đầu ra:** Lưu 3 checkpoint tốt nhất vào `data/models/bilstm/{TÊN_DATASET}.pt`.

### Bước 4: PhoBERT & Phân tích lỗi

* `notebooks/04_phobert.ipynb` fine-tune `vinai/phobert-base` cho hai bài toán đơn nhãn `UIT-VSFC`, `VLSP` và bài toán đa nhãn theo khía cạnh `UIT-ViSFD`. Văn bản được tách từ bằng PyVi trước khi đưa vào tokenizer PhoBERT.

* Có thể chạy trực tiếp từ thư mục gốc repo:
  `python -m src.train_phobert --dataset UIT-VSFC --require-cuda`

* Mặc định dùng batch size 4, gradient accumulation 4 bước, FP16 trên CUDA, tối đa 3 epoch và chọn checkpoint theo Macro-F1 trên validation. Nếu hết VRAM, thử `--batch-size 2` trước; có thể giảm tiếp `--max-length 96`.

* Với UIT-ViSFD, dùng BCE-with-logits có `pos_weight` giới hạn tối đa 10; ngưỡng đa nhãn được chọn trên validation để tối đa hóa Macro-F1. Báo cáo Exact Match, Macro/Micro-F1 và Hamming Loss.

* Kết quả được lưu tại `data/results/phobert/<TÊN_DATASET>/` gồm `validation_results.csv`, `test_results.csv`, `confusion.csv`, `errors.csv`. Với ViSFD, confusion là TP/FP/FN/TN theo nhãn, còn errors lưu nhãn khía cạnh đúng/sai và xác suất. Checkpoint nằm trong `data/models/phobert/<TÊN_DATASET>/` và không được commit lên Git.

* Dùng `--dataset VLSP` hoặc `--dataset UIT-ViSFD` để chạy dataset tương ứng. Tập test chỉ được đánh giá sau khi đã chọn epoch/ngưỡng bằng validation.

* `notebooks/05_error_analysis.ipynb` dùng các file kết quả trên để so sánh PhoBERT với baseline và BiLSTM, xem các nhãn khía cạnh bị dự đoán thừa/thiếu và xuất worksheet để nhóm gán loại lỗi thủ công.

## 5. Hướng dẫn đánh giá & Kết quả thực nghiệm

### Cách xem và kiểm tra kết quả đánh giá

Sau khi chạy xong các notebook huấn luyện, toàn bộ chỉ số đánh giá được tự động xuất ra thư mục `data/results/`:

* **Baseline (TF-IDF + LR):** `data/results/baseline/<TÊN_DATASET>/`

* **BiLSTM + Word2Vec:** `data/results/bilstm/<TÊN_DATASET>/`

* **PhoBERT:** `data/results/phobert/<TÊN_DATASET>/`

Trong mỗi thư mục kết quả gồm 4 file chính:

* `validation_results.csv`: Bảng so sánh tất cả cấu hình thử nghiệm trên tập `validation`.

* `test_results.csv`: Kết quả cuối cùng của cấu hình tốt nhất trên tập `test`.

* `confusion.csv`: Ma trận nhầm lẫn trên tập `test` (hoặc thống kê `TP/FP/FN/TN` cho 30 khía cạnh của `UIT-ViSFD`).

* `errors.csv`: Danh sách các mẫu bị dự đoán sai trên tập `test` phục vụ phân tích lỗi.

Ngoài ra, `notebooks/05_error_analysis.ipynb` còn xuất bảng tổng hợp `data/results/<TÊN_DATASET>_model_comparison.csv` và worksheet `manual_error_review.csv` trong `data/results/phobert/<TÊN_DATASET>/`.

### Kết quả Benchmark hiện tại (Test Set)

#### Bài toán Đơn cảm xúc (`UIT-VSFC` & `VLSP`)

| Bộ dữ liệu | Mô hình | Test Accuracy | Test Macro-F1 | 
| ----- | ----- | ----- | ----- | 
| **UIT-VSFC** | TF-IDF + Logistic Regression | 0.8885 | 0.7491 | 
| **UIT-VSFC** | BiLSTM + Word2Vec (Frozen, 100d) | 0.8269 | 0.7017 | 
| **UIT-VSFC** | PhoBERT (`vinai/phobert-base`) | 0.9409 | 0.8315 | 
| **VLSP** | TF-IDF + Logistic Regression | 0.6943 | 0.6953 | 
| **VLSP** | BiLSTM + Word2Vec (Frozen, 100d) | 0.6000 | 0.5998 | 
| **VLSP** | PhoBERT (`vinai/phobert-base`) | 0.7705 | 0.7704 | 

#### Bài toán Đa cảm xúc theo khía cạnh (`UIT-ViSFD`)

| Mô hình | Exact Match | Macro-F1 | Micro-F1 | Hamming Loss | 
| ----- | ----- | ----- | ----- | ----- | 
| **TF-IDF + OneVsRest LR** | 0.2364 | 0.5254 | 0.7185 | 0.0573 | 
| **BiLSTM + Word2Vec (Frozen, 100d)** | 0.0192 | 0.3409 | 0.5340 | 0.1340 | 
| **PhoBERT (`vinai/phobert-base`)** | 0.0864 | 0.4840 | 0.6504 | 0.0874 | 

## 6. Chạy ứng dụng Web Demo (Streamlit)

Sau khi đã có các file mô hình trong `data/models/`, khởi chạy giao diện tương tác bằng lệnh:

```
streamlit run app.py

```

Ứng dụng gồm 3 tab chính:

1. **Tiền xử lý & Baseline cổ điển:** Xem trực tiếp kết quả chuẩn hóa, tách từ PyVi và dự đoán từ mô hình TF-IDF + LR.

2. **Mô hình BiLSTM:** Dự đoán trực tiếp bằng checkpoint PyTorch (sử dụng Word2Vec embedding), hiển thị thống kê token và biểu đồ xác suất.

3. **PhoBERT & Phân tích lỗi:** Dự đoán trực tiếp bằng checkpoint PhoBERT, xem kết quả trên tập test, ma trận nhầm lẫn / thống kê nhãn và duyệt các mẫu dự đoán sai từ `errors.csv`.