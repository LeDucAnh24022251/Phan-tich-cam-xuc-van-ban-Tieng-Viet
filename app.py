import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.models import (
    load_baseline_bundle,
    load_bilstm_bundle,
    predict_baseline,
    predict_bilstm,
)
from src.phobert_inference import load_phobert_bundle, predict_phobert
from src.utils import model_dir, normalize_text, result_dir, vietnam_tokenizer

st.set_page_config(
    page_title="Phân tích cảm xúc văn bản Tiếng Việt",
    page_icon="💬",
    layout="wide",
)

DATASET_INFO = {
    "UIT-VSFC": {
        "title": "UIT-VSFC",
        "type": "Đơn cảm xúc",
    },
    "UIT-ViSFD": {
        "title": "UIT-ViSFD",
        "type": "Đa cảm xúc theo khía cạnh",
    },
    "VLSP": {
        "title": "VLSP",
        "type": "Đơn cảm xúc",
    },
}

SENTIMENT_COLOR = {
    "negative": "red",
    "neutral": "yellow",
    "positive": "green",
}


@st.cache_resource
def get_baseline(dataset_name):
    return load_baseline_bundle(dataset_name)


@st.cache_resource
def get_bilstm(dataset_name, device=None):
    return load_bilstm_bundle(dataset_name, device)


@st.cache_resource
def get_phobert(dataset_name, device=None):
    return load_phobert_bundle(dataset_name, device)


def load_csv(path):
    if Path(path).exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def render_single_label_result(result, elapsed_ms):
    label = result["label"]
    color = SENTIMENT_COLOR.get(label.lower(), "white")

    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Nhãn dự đoán:** :{color}[**{label}**]")
    c2.metric("Độ tin cậy", f"{result['confidence'] * 100:.2f}%")
    c3.metric("Thời gian suy diễn", f"{elapsed_ms:.2f} ms")

    df = pd.DataFrame(
        [{"Cảm xúc": k, "Xác suất": v} for k, v in result["probabilities"].items()]
    ).set_index("Cảm xúc")
    st.bar_chart(df)


def render_multi_label_result(result, elapsed_ms):
    aspects = result["aspects"]

    c1, c2 = st.columns(2)
    c1.metric("Số khía cạnh phát hiện", len(aspects))
    c2.metric("Thời gian suy diễn", f"{elapsed_ms:.2f} ms")

    if not aspects:
        st.info("Không phát hiện khía cạnh nào vượt ngưỡng hiện tại.")
        return

    df = pd.DataFrame(
        [
            {
                "Khía cạnh": item["aspect"],
                "Cảm xúc": item["sentiment"],
                "Độ tin cậy": round(item["prob"] * 100, 2),
            }
            for item in aspects
        ],
        columns=["Khía cạnh", "Cảm xúc", "Độ tin cậy"],
    )
    st.dataframe(df, width="stretch", hide_index=True)


st.sidebar.title("Cấu hình")
dataset_name = st.sidebar.selectbox(
    "Chọn bộ dữ liệu / bài toán",
    options=list(DATASET_INFO.keys()),
    format_func=lambda k: DATASET_INFO[k]["title"],
)
st.sidebar.caption(DATASET_INFO[dataset_name]["type"])

baseline_exist = (model_dir() / f"tfidf_lr_{dataset_name}.joblib").exists()
bilstm_exist = (model_dir() / f"bilstm_{dataset_name}.pt").exists()

threshold = 0.5
if dataset_name == "UIT-ViSFD":
    threshold = st.sidebar.slider(
        "Ngưỡng xác suất (Baseline / BiLSTM)",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
    )
    st.sidebar.caption(
        "PhoBERT dùng ngưỡng đã chọn trên validation, không dùng thanh trượt này."
    )

st.title("Phân tích Cảm xúc Văn bản Tiếng Việt")
user_text = st.text_area(
    "Nhập câu:",
    height=100,
)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Tiền xử lý & Baseline cổ điển",
        "2. Mô hình BiLSTM",
        "3. PhoBERT & Phân tích lỗi",
    ]
)


with tab1:
    st.subheader("Quy trình tiền xử lý văn bản")
    if user_text.strip():
        clean_text = normalize_text(user_text)
        tokens = vietnam_tokenizer(clean_text)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Sau chuẩn hóa:**")
            st.code(clean_text, language=None)
        with col_b:
            st.markdown("**Sau tách từ tiếng Việt:**")
            st.code(" ".join(tokens), language=None)

        st.divider()

    st.subheader("Dự đoán bằng Baseline (TF-IDF + Logistic Regression)")
    if not baseline_exist:
        st.warning("Chưa tìm thấy file `.joblib` cho tập dữ liệu này.")
    elif st.button("Chạy dự đoán Baseline", type="primary", key="btn_baseline"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung văn bản.")
        else:
            bundle = get_baseline(dataset_name)
            t0 = time.perf_counter()
            result = predict_baseline(bundle, user_text, dataset_name, threshold)
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if dataset_name == "UIT-ViSFD":
                render_multi_label_result(result, elapsed_ms)
            else:
                render_single_label_result(result, elapsed_ms)

    with st.expander("Kết quả đánh giá Baseline trên tập Test"):
        test_df = load_csv(
            result_dir() / "baseline" / dataset_name / "test_results.csv"
        )
        if not test_df.empty:
            st.dataframe(test_df, width="stretch", hide_index=True)
        else:
            st.info("Chưa có file kết quả test cho Baseline.")

with tab2:
    st.subheader("Dự đoán bằng Mạng BiLSTM (AvgPool + MaxPool)")
    if not bilstm_exist:
        st.warning("Chưa tìm thấy checkpoint `.pt` cho tập dữ liệu này.")
    else:
        bundle = get_bilstm(dataset_name)
        config = bundle["config"]

        st.caption(
            f"Cấu hình tốt nhất: `embed_dim={config['embed_dim']}`, "
            f"`hidden_dim={config['hidden_dim']}`, `dropout={config['dropout']}`, "
            f"`max_len={config['max_len']}`, `vocab_size={len(bundle['vocab'])}`"
        )

        if st.button("Chạy dự đoán BiLSTM", type="primary", key="btn_bilstm"):
            if not user_text.strip():
                st.warning("Vui lòng nhập nội dung văn bản.")
            else:
                t0 = time.perf_counter()
                result = predict_bilstm(bundle, user_text, dataset_name, threshold)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                st.caption(
                    f"Số token đầu vào: {len(result['tokens'])} | "
                    f"Số từ ngoài từ điển (<UNK>): {result['unk_count']}"
                )

                if dataset_name == "UIT-ViSFD":
                    render_multi_label_result(result, elapsed_ms)
                else:
                    render_single_label_result(result, elapsed_ms)

    with st.expander("Kết quả đánh giá BiLSTM trên tập Test"):
        test_df = load_csv(result_dir() / "bilstm" / dataset_name / "test_results.csv")
        if not test_df.empty:
            st.dataframe(test_df, width="stretch", hide_index=True)
        else:
            st.info("Chưa có file kết quả test cho BiLSTM.")

with tab3:
    st.subheader("Dự đoán bằng PhoBERT")
    phobert_dir = model_dir() / "phobert" / dataset_name
    phobert_exists = (phobert_dir / "metadata.json").is_file()

    if not phobert_exists:
        st.warning(
            "Chưa tìm thấy checkpoint PhoBERT. Chạy notebook 04 để huấn luyện trước."
        )
    else:
        metadata = json.loads(
            (phobert_dir / "metadata.json").read_text(encoding="utf-8")
        )
        threshold_caption = (
            f" | Ngưỡng đa nhãn: `{metadata['threshold']:.2f}`"
            if metadata.get("multilabel")
            else ""
        )
        training_device = metadata.get("gpu_name") or metadata.get("device", "không rõ")
        st.caption(
            f"Mô hình: `{metadata['model_name']}` | "
            f"Epoch được chọn: `{metadata['selected_epoch']}` | "
            f"Thiết bị huấn luyện: `{training_device}`{threshold_caption}"
        )

        if st.button("Chạy dự đoán PhoBERT", type="primary", key="btn_phobert"):
            if not user_text.strip():
                st.warning("Vui lòng nhập nội dung văn bản.")
            else:
                with st.spinner("Đang nạp checkpoint PhoBERT..."):
                    bundle = get_phobert(dataset_name)
                t0 = time.perf_counter()
                result = predict_phobert(bundle, user_text)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                if dataset_name == "UIT-ViSFD":
                    render_multi_label_result(result, elapsed_ms)
                else:
                    render_single_label_result(result, elapsed_ms)

    with st.expander("Kết quả PhoBERT trên tập Test"):
        test_df = load_csv(result_dir() / "phobert" / dataset_name / "test_results.csv")
        if not test_df.empty:
            st.dataframe(test_df, width="stretch", hide_index=True)
        else:
            st.info("Chưa có file kết quả test cho PhoBERT.")

    with st.expander("Thống kê nhầm lẫn và ví dụ dự đoán sai"):
        confusion_df = load_csv(
            result_dir() / "phobert" / dataset_name / "confusion.csv"
        )
        if not confusion_df.empty:
            if dataset_name == "UIT-ViSFD":
                st.markdown("**Thống kê theo nhãn (TP / FP / FN / TN)**")
            else:
                confusion_df = confusion_df.rename(columns={"Unnamed: 0": "Nhãn thật"})
                st.markdown("**Ma trận nhầm lẫn (hàng: nhãn thật; cột: nhãn dự đoán)**")
            st.dataframe(confusion_df, width="stretch")

        errors_df = load_csv(result_dir() / "phobert" / dataset_name / "errors.csv")
        if not errors_df.empty:
            if dataset_name == "UIT-ViSFD":
                columns = [
                    column
                    for column in (
                        "comment",
                        "true_aspect_labels",
                        "predicted_aspect_labels",
                        "false_positive_labels",
                        "false_negative_labels",
                    )
                    if column in errors_df.columns
                ]
                errors_df = errors_df.sample(min(20, len(errors_df)), random_state=42)
            else:
                text_col, label_col = {
                    "UIT-VSFC": ("sentence", "sentiment"),
                    "VLSP": ("Data", "Class"),
                }[dataset_name]
                columns = [
                    column
                    for column in (
                        text_col,
                        label_col,
                        "predicted_label",
                        "predicted_confidence",
                    )
                    if column in errors_df.columns
                ]
                if "predicted_confidence" in columns:
                    errors_df = errors_df.sort_values(
                        "predicted_confidence", ascending=False
                    )
            st.markdown("**Một số mẫu dự đoán sai**")
            st.dataframe(
                errors_df[columns].head(20),
                width="stretch",
                hide_index=True,
            )
        elif not confusion_df.empty:
            st.success("Không có mẫu dự đoán sai trong file kết quả.")
