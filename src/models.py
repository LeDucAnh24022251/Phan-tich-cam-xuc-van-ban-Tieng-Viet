from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.utils import (
    FREEZE_EMB,
    VEC_DIM,
    VEC_PATH,
    model_dir,
    normalize_text,
    vietnam_tokenizer,
)


class Vocabulary:
    def __init__(self, min_freq=2, max_size=30000):
        self.min_freq = min_freq
        self.max_size = max_size
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.word2idx = {self.pad_token: 0, self.unk_token: 1}
        self.idx2word = {0: self.pad_token, 1: self.unk_token}

    def build(self, tokenized_texts):
        counter = Counter()
        for tokens in tokenized_texts:
            counter.update(tokens)

        most_common = counter.most_common(self.max_size)
        for word, freq in most_common:
            if freq >= self.min_freq and word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def encode(self, tokens, max_len):
        ids = [
            self.word2idx.get(t, self.word2idx[self.unk_token])
            for t in tokens[:max_len]
        ]
        if len(ids) < max_len:
            ids += [self.word2idx[self.pad_token]] * (max_len - len(ids))
        return ids

    def __len__(self):
        return len(self.word2idx)


class SentimentDataset(Dataset):
    def __init__(self, encoded_texts, labels, is_multilabel=False):
        self.X = torch.tensor(encoded_texts, dtype=torch.long)
        if is_multilabel:
            self.y = torch.tensor(labels, dtype=torch.float32)
        else:
            self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        num_classes,
        embed_dim=128,
        hidden_dim=128,
        num_layers=1,
        dropout=0.3,
        pad_idx=0,
        pretrained_weights=None,
        freeze_emb=True,
    ):
        super().__init__()
        if pretrained_weights is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_weights,
                freeze=freeze_emb,
                padding_idx=pad_idx,
            )
            embed_dim = pretrained_weights.shape[1]
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.emb_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Kết hợp AvgPool và MaxPool trên 2 chiều BiLSTM -> kích thước = hidden_dim * 4
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        # x: (batch_size, seq_len)
        mask = (x != 0).unsqueeze(-1).float()  # (batch_size, seq_len, 1)
        emb = self.emb_dropout(self.embedding(x))
        lstm_out, _ = self.lstm(emb)  # (batch_size, seq_len, hidden_dim * 2)

        # Masked Average Pooling
        sum_out = torch.sum(lstm_out * mask, dim=1)
        lengths = torch.clamp(mask.sum(dim=1), min=1.0)
        avg_pool = sum_out / lengths

        # Masked Max Pooling
        masked_lstm = lstm_out.masked_fill(mask == 0, -1e9)
        max_pool, _ = torch.max(masked_lstm, dim=1)

        feat = torch.cat([avg_pool, max_pool], dim=1)
        logits = self.fc(feat)
        return logits


def format_aspect_label(raw_label, prob):
    if "#" in raw_label:
        aspect, sentiment = raw_label.split("#", 1)
    else:
        aspect, sentiment = raw_label, ""

    return {
        "label": raw_label,
        "aspect": aspect,
        "sentiment": sentiment,
        "prob": prob,
    }


def load_pretrained_embeddings(vocab, vec_path, embed_dim, seed=42):
    rng = np.random.default_rng(seed)
    weights = rng.normal(scale=0.02, size=(len(vocab), embed_dim)).astype(np.float32)
    weights[0] = 0.0

    matched = 0
    with open(Path(vec_path), "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip().split()
        has_header = len(first) == 2 and first[0].isdigit() and first[1].isdigit()
        lines = f if has_header else [first] + list(f)

        for line in lines:
            parts = line if isinstance(line, list) else line.rstrip().split(" ")
            if len(parts) - 1 != embed_dim:
                continue
            idx = vocab.word2idx.get(parts[0])
            if idx is not None and idx != 0:
                weights[idx] = np.asarray(parts[1:], dtype=np.float32)
                matched += 1

    print(f"Khớp {matched}/{len(vocab) - 2} từ vựng (dim={embed_dim})")
    return torch.tensor(weights, dtype=torch.float32)


def load_baseline_bundle(dataset_name):
    path = model_dir("baseline") / f"{dataset_name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")

    return joblib.load(path)


def predict_baseline(bundle, text, dataset_name, threshold=0.5):
    clean_text = normalize_text(text)
    model = bundle["model"]

    if dataset_name == "UIT-ViSFD":
        mlb = bundle["label_binarizer"]
        probs = model.predict_proba([clean_text])[0]
        aspects = [
            format_aspect_label(cls_name, prob)
            for cls_name, prob in zip(mlb.classes_, probs)
            if prob >= threshold
        ]

        aspects.sort(key=lambda x: x["prob"], reverse=True)

        return {"text": clean_text, "aspects": aspects}

    probs = model.predict_proba([clean_text])[0]
    label_names = bundle.get("label_names") or [c for c in bundle["classes"]]
    best_idx = np.argmax(probs)
    prob_map = {name: p for name, p in zip(label_names, probs)}

    return {
        "text": clean_text,
        "label": label_names[best_idx],
        "confidence": probs[best_idx],
        "probabilities": prob_map,
    }


def load_bilstm_bundle(dataset_name, device=None):
    path = model_dir("bilstm") / f"{dataset_name}.pt"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình: {path}")

    if not VEC_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {VEC_PATH}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt = torch.load(path, map_location=device, weights_only=False)
    word2idx = ckpt["vocab_word2idx"]

    vocab = Vocabulary()
    vocab.word2idx = word2idx
    vocab.idx2word = {idx: word for word, idx in word2idx.items()}

    config = ckpt["config"]
    classes = ckpt["classes"]
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        num_classes=len(classes),
        embed_dim=config["embed_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        pretrained_weights=load_pretrained_embeddings(vocab, VEC_PATH, VEC_DIM),
        freeze_emb=FREEZE_EMB,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return {
        "model": model,
        "vocab": vocab,
        "classes": classes,
        "label_names": ckpt.get("label_names", [c for c in classes]),
        "config": config,
        "device": device,
    }


def predict_bilstm(bundle, text, dataset_name, threshold=0.5):
    clean_text = normalize_text(text)
    tokens = vietnam_tokenizer(clean_text)
    vocab = bundle["vocab"]
    max_length = bundle["config"]["max_len"]
    encoded = vocab.encode(tokens, max_length)
    unk_count = sum(1 for t in tokens[:max_length] if t not in vocab.word2idx)

    x_tensor = torch.tensor([encoded], dtype=torch.long, device=bundle["device"])
    with torch.no_grad():
        logits = bundle["model"](x_tensor)

        if dataset_name == "UIT-ViSFD":
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            aspects = [
                format_aspect_label(cls_name, prob)
                for cls_name, prob in zip(bundle["classes"], probs)
                if prob >= threshold
            ]

            aspects.sort(key=lambda x: x["prob"], reverse=True)

            return {
                "text": clean_text,
                "tokens": tokens,
                "unk_count": unk_count,
                "aspects": aspects,
            }

        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        label_names = bundle.get("label_names")
        best_idx = np.argmax(probs)
        prob_map = {name: p for name, p in zip(label_names, probs)}

        return {
            "text": clean_text,
            "tokens": tokens,
            "unk_count": unk_count,
            "label": label_names[best_idx],
            "confidence": probs[best_idx],
            "probabilities": prob_map,
        }
