import re
import unicodedata
from pathlib import Path

import pandas as pd
from pyvi import ViTokenizer


def root():
    project_root = Path(__file__).resolve()
    while not (project_root / "README.md").exists():
        project_root = project_root.parent

    return project_root


def model_dir(model_type):
    dir = root() / "data" / "models" / model_type
    if not dir.exists():
        dir.mkdir(parents=True, exist_ok=True)

    return dir


def result_dir(model_type=None):
    if model_type is None:
        dir = root() / "data" / "results"
    else:
        dir = root() / "data" / "results" / model_type

    if not dir.exists():
        dir.mkdir(parents=True, exist_ok=True)

    return dir


def raw_data_path(name, data_type):
    return root() / "data" / "raw" / name / f"{data_type}.csv"


def processed_data_path(name, data_type):
    return root() / "data" / "processed" / name / f"{data_type}.csv"


def save_csv_data(name, data_type, df):
    dir = root() / "data" / "processed" / name
    if not dir.exists():
        dir.mkdir(parents=True, exist_ok=True)

    path = dir / f"{data_type}.csv"
    df.to_csv(path, index=False)

    return path


def safe_read_csv(path):
    if not Path(path).exists():
        return pd.DataFrame()

    return pd.read_csv(path)


def vietnam_tokenizer(text):
    if not isinstance(text, str):
        return []

    return ViTokenizer.tokenize(text).split()


def normalize_text(text):
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = text.strip().lower()

    text = re.sub(r"[\r\n\t]+", " ", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    text = re.sub(r"\s+", " ", text)

    words = text.split()
    result = []

    for word in words:
        result.append(TEENCODE.get(word, word))

    new_text = " ".join(result)
    new_text = re.sub(r"\s+([!?.,:;])", r"\1", new_text)

    return new_text


VSFC_raw_data = {
    "train": safe_read_csv(raw_data_path("UIT-VSFC", "train")),
    "test": safe_read_csv(raw_data_path("UIT-VSFC", "test")),
    "val": safe_read_csv(raw_data_path("UIT-VSFC", "validation")),
}

ViSFD_raw_data = {
    "train": safe_read_csv(raw_data_path("UIT-ViSFD", "train")),
    "test": safe_read_csv(raw_data_path("UIT-ViSFD", "test")),
    "val": safe_read_csv(raw_data_path("UIT-ViSFD", "validation")),
}

VLSP_raw_data = {
    "train": safe_read_csv(raw_data_path("VLSP", "train")),
    "test": safe_read_csv(raw_data_path("VLSP", "test")),
    "val": safe_read_csv(raw_data_path("VLSP", "validation")),
}

RAW_DATASETS = {
    "UIT-VSFC": VSFC_raw_data,
    "UIT-ViSFD": ViSFD_raw_data,
    "VLSP": VLSP_raw_data,
}


VSFC_processed_data = {
    "train": safe_read_csv(processed_data_path("UIT-VSFC", "train")),
    "test": safe_read_csv(processed_data_path("UIT-VSFC", "test")),
    "val": safe_read_csv(processed_data_path("UIT-VSFC", "validation")),
}

ViSFD_processed_data = {
    "train": safe_read_csv(processed_data_path("UIT-ViSFD", "train")),
    "test": safe_read_csv(processed_data_path("UIT-ViSFD", "test")),
    "val": safe_read_csv(processed_data_path("UIT-ViSFD", "validation")),
}

VLSP_processed_data = {
    "train": safe_read_csv(processed_data_path("VLSP", "train")),
    "test": safe_read_csv(processed_data_path("VLSP", "test")),
    "val": safe_read_csv(processed_data_path("VLSP", "validation")),
}

PROCESSED_DATASETS = {
    "UIT-VSFC": VSFC_processed_data,
    "UIT-ViSFD": ViSFD_processed_data,
    "VLSP": VLSP_processed_data,
}


COLUMN_CONFIG = {
    "UIT-VSFC": {"text": "sentence", "label": "sentiment"},
    "UIT-ViSFD": {"text": "comment", "label": "label"},
    "VLSP": {"text": "Data", "label": "Class"},
}

VSFC_LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}

TEENCODE = {
    "ae": "anh em",
    "bin": "pin",
    "bt": "bình thường",
    "bth": "bình thường",
    "cam": "camera",
    "chg": "chưa",
    "chua": "chưa",
    "cx": "cũng",
    "da": "đã",
    "dc": "được",
    "dt": "điện thoại",
    "fb": "facebook",
    "gv": "giáo viên",
    "hk": "không",
    "hok": "không",
    "ip": "iPhone",
    "k": "không",
    "kc": "không có",
    "kg": "không",
    "kh": "không",
    "khg": "không",
    "khong": "không",
    "ko": "không",
    "kô": "không",
    "mh": "mình",
    "mn": "mọi người",
    "ms": "mili giây",
    "ns": "nói",
    "nv": "nhân viên",
    "okey": "ok",
    "oki": "ok",
    "okie": "ok",
    "pt": "phần trăm",
    "r": "rồi",
    "roi": "rồi",
    "sd": "sử dụng",
    "sp": "sản phẩm",
    "ss": "Samsung",
    "sv": "sinh viên",
    "sài": "xài",
    "tgdd": "Thế Giới Di Động",
    "tgdđ": "Thế Giới Di Động",
    "tks": "cảm ơn",
    "trg": "trong",
    "vs": "với",
    "wf": "wifi",
    "đc": "được",
    "đt": "điện thoại",
}

VEC_PATH = root() / "word2vec_vi_syllables_100dims.txt"
VEC_DIM = 100
FREEZE_EMB = True
