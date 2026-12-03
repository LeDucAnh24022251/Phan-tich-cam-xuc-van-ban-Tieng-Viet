import json

import numpy as np
import torch
from pyvi import ViTokenizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils import model_dir, normalize_text


def load_phobert_bundle(dataset_name, device=None):
    if dataset_name not in {"UIT-VSFC", "VLSP", "UIT-ViSFD"}:
        raise ValueError(f"PhoBERT chưa hỗ trợ dataset {dataset_name}.")

    checkpoint_dir = model_dir() / "phobert" / dataset_name
    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint PhoBERT: {checkpoint_dir}")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(device)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "metadata": metadata,
        "device": device,
    }


def predict_phobert(bundle, text):
    clean_text = normalize_text(text)
    segmented_text = ViTokenizer.tokenize(clean_text)
    encoded = bundle["tokenizer"](
        segmented_text,
        truncation=True,
        max_length=bundle["metadata"]["max_length"],
        return_tensors="pt",
    )
    encoded = {
        key: value.to(bundle["device"]) for key, value in encoded.items()
    }
    use_amp = str(bundle["device"]).startswith("cuda")

    with torch.no_grad(), torch.amp.autocast(
        device_type="cuda", dtype=torch.float16, enabled=use_amp
    ):
        logits = bundle["model"](**encoded).logits
    classes = bundle["metadata"]["classes"]
    if bundle["metadata"].get("multilabel", False):
        probabilities = torch.sigmoid(logits.float()).squeeze(0).cpu().numpy()
        threshold = bundle["metadata"]["threshold"]
        aspects = []
        for label, probability in zip(classes, probabilities):
            if probability >= threshold:
                aspect, sentiment = label.split("#", 1)
                aspects.append(
                    {
                        "label": label,
                        "aspect": aspect,
                        "sentiment": sentiment,
                        "prob": float(probability),
                    }
                )
        aspects.sort(key=lambda item: item["prob"], reverse=True)
        return {"text": clean_text, "aspects": aspects}

    probabilities = torch.softmax(logits.float(), dim=-1).squeeze(0).cpu().numpy()
    if bundle["metadata"]["dataset"] == "UIT-VSFC":
        display_labels = {"0": "Negative", "1": "Neutral", "2": "Positive"}
    else:
        display_labels = {label: label.capitalize() for label in classes}
    label_names = [display_labels.get(label, label) for label in classes]
    best_idx = int(np.argmax(probabilities))

    return {
        "text": clean_text,
        "label": label_names[best_idx],
        "confidence": float(probabilities[best_idx]),
        "probabilities": {
            label: float(probability)
            for label, probability in zip(label_names, probabilities)
        },
    }
