import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pyvi import ViTokenizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "vinai/phobert-base-v2"
DATASETS = {
    "UIT-VSFC": {"text": "sentence", "label": "sentiment", "multilabel": False},
    "VLSP": {"text": "Data", "label": "Class", "multilabel": False},
    "UIT-ViSFD": {"text": "comment", "label": "label", "multilabel": True},
}
ASPECT_TAG_PATTERN = re.compile(r"\{([^{}]+)\}")


class SentimentDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune PhoBERT for Vietnamese sentiment classification."
    )
    parser.add_argument("--dataset", choices=DATASETS, default="UIT-VSFC")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--require-cuda", action="store_true")
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_split(dataset, split, config):
    path = ROOT / "data" / "processed" / dataset / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu: {path}")

    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = {config["text"], config["label"]}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} thiếu cột bắt buộc: {sorted(missing)}")
    frame = frame.dropna(subset=[config["text"], config["label"]]).copy()
    frame[config["text"]] = frame[config["text"]].astype(str)
    return frame


def segment_text(text):
    return ViTokenizer.tokenize(text)


def parse_aspect_labels(value):
    labels = []
    for tag in ASPECT_TAG_PATTERN.findall(str(value)):
        if "#" not in tag:
            continue
        aspect, sentiment = tag.split("#", 1)
        labels.append(f"{aspect.strip().upper()}#{sentiment.strip().capitalize()}")
    return sorted(set(labels))


def prepare_multilabel_frame(frame, label_column):
    frame = frame.copy()
    frame["_aspect_labels"] = frame[label_column].map(parse_aspect_labels)
    return frame.loc[frame["_aspect_labels"].map(bool)].copy()


def encode_multilabels(label_lists, classes):
    class_to_id = {label: index for index, label in enumerate(classes)}
    encoded = np.zeros((len(label_lists), len(classes)), dtype=np.float32)
    for row_index, labels in enumerate(label_lists):
        unknown = set(labels).difference(class_to_id)
        if unknown:
            raise ValueError(f"Nhãn khía cạnh chưa thấy trong train: {sorted(unknown)}")
        for label in labels:
            encoded[row_index, class_to_id[label]] = 1.0
    return encoded


def collate_batch(batch, tokenizer, max_length, multilabel=False):
    texts, labels = zip(*batch)
    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    label_dtype = torch.float32 if multilabel else torch.long
    return encoded, torch.tensor(np.asarray(labels), dtype=label_dtype)


def predict(model, loader, device, use_amp, multilabel=False):
    model.eval()
    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for encoded, labels in loader:
            encoded = {
                key: value.to(device, non_blocking=use_amp)
                for key, value in encoded.items()
            }
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                logits = model(**encoded).logits
            probabilities = (
                torch.sigmoid(logits.float())
                if multilabel
                else torch.softmax(logits.float(), dim=-1)
            )
            all_labels.append(labels.numpy())
            all_probabilities.append(probabilities.cpu().numpy())

    return np.concatenate(all_labels), np.concatenate(all_probabilities)


def score_single_label(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def score_multilabel(y_true, y_pred):
    return {
        "exact_match_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


def select_multilabel_threshold(y_true, probabilities):
    best_threshold = 0.5
    best_metrics = None
    best_key = None
    for threshold in np.arange(0.1, 0.901, 0.05):
        threshold = round(float(threshold), 2)
        predictions = (probabilities >= threshold).astype(np.int32)
        metrics = score_multilabel(y_true, predictions)
        key = (
            metrics["macro_f1"],
            metrics["micro_f1"],
            -abs(threshold - 0.5),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_metrics = metrics
    return best_threshold, best_metrics


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation_steps < 1:
        raise ValueError("epochs, batch-size và gradient-accumulation-steps phải >= 1")
    if args.max_length < 2:
        raise ValueError("max-length phải >= 2")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã chọn CUDA nhưng PyTorch không nhận diện được GPU.")
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("Yêu cầu CUDA nhưng PyTorch hiện không có CUDA.")
    device = (
        torch.device("cuda")
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else torch.device("cpu")
    )
    use_amp = device.type == "cuda"
    set_seed(args.seed)

    dataset_config = DATASETS[args.dataset]
    train_frame = read_split(args.dataset, "train", dataset_config)
    validation_frame = read_split(args.dataset, "validation", dataset_config)
    test_frame = read_split(args.dataset, "test", dataset_config)
    multilabel = dataset_config["multilabel"]

    if multilabel:
        train_frame = prepare_multilabel_frame(train_frame, dataset_config["label"])
        validation_frame = prepare_multilabel_frame(
            validation_frame, dataset_config["label"]
        )
        test_frame = prepare_multilabel_frame(test_frame, dataset_config["label"])
        classes = sorted(
            {label for labels in train_frame["_aspect_labels"] for label in labels}
        )
        if not classes:
            raise ValueError("Không tìm thấy nhãn khía cạnh hợp lệ trong UIT-ViSFD train.")
        labels_by_split = {
            "train": encode_multilabels(train_frame["_aspect_labels"], classes),
            "validation": encode_multilabels(
                validation_frame["_aspect_labels"], classes
            ),
            "test": encode_multilabels(test_frame["_aspect_labels"], classes),
        }
    else:
        classes = sorted(train_frame[dataset_config["label"]].unique().tolist())
        class_to_id = {label: index for index, label in enumerate(classes)}
        for split_name, frame in (
            ("validation", validation_frame),
            ("test", test_frame),
        ):
            unseen = set(frame[dataset_config["label"]].unique()).difference(class_to_id)
            if unseen:
                raise ValueError(f"Nhãn chưa thấy trong train ở {split_name}: {unseen}")
        labels_by_split = {
            split_name: [
                class_to_id[label]
                for label in frame[dataset_config["label"]].tolist()
            ]
            for split_name, frame in (
                ("train", train_frame),
                ("validation", validation_frame),
                ("test", test_frame),
            )
        }

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def make_dataset(frame, labels):
        texts = [segment_text(text) for text in frame[dataset_config["text"]]]
        return SentimentDataset(texts, labels)

    train_data = make_dataset(train_frame, labels_by_split["train"])
    validation_data = make_dataset(
        validation_frame, labels_by_split["validation"]
    )
    test_data = make_dataset(test_frame, labels_by_split["test"])

    def make_loader(data, shuffle):
        return DataLoader(
            data,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=use_amp,
            collate_fn=lambda batch: collate_batch(
                batch, tokenizer, args.max_length, multilabel=multilabel
            ),
        )

    train_loader = make_loader(train_data, shuffle=True)
    validation_loader = make_loader(validation_data, shuffle=False)
    test_loader = make_loader(test_data, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(classes),
        id2label={index: str(label) for index, label in enumerate(classes)},
        label2id={str(label): index for index, label in enumerate(classes)},
    ).to(device)
    if multilabel:
        model.config.problem_type = "multi_label_classification"
        positive_counts = labels_by_split["train"].sum(axis=0)
        negative_counts = len(train_data) - positive_counts
        positive_weights = torch.tensor(
            np.clip(negative_counts / np.maximum(positive_counts, 1.0), 1.0, 10.0),
            dtype=torch.float32,
            device=device,
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    updates_per_epoch = (
        len(train_loader) + args.gradient_accumulation_steps - 1
    ) // args.gradient_accumulation_steps
    total_steps = updates_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps
    )

    result_dir = ROOT / "data" / "results" / "phobert" / args.dataset
    result_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = ROOT / "data" / "models" / "phobert" / args.dataset
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Dataset={args.dataset} train={len(train_data)} "
        f"validation={len(validation_data)} test={len(test_data)}"
    )
    print(
        f"Device={device}"
        + (
            f" ({torch.cuda.get_device_name(device)})"
            if use_amp
            else ""
        )
    )
    print(
        f"AMP={use_amp}, batch={args.batch_size}, "
        f"effective_batch={args.batch_size * args.gradient_accumulation_steps}, "
        f"max_length={args.max_length}, classes={len(classes)}, "
        f"multilabel={multilabel}"
    )

    best_macro_f1 = -1.0
    best_threshold = 0.5
    best_epoch = 0
    started_at = time.perf_counter()
    validation_records = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        epoch_learning_rate = optimizer.param_groups[0]["lr"]

        for step, (encoded, labels) in enumerate(train_loader, start=1):
            encoded = {
                key: value.to(device, non_blocking=use_amp)
                for key, value in encoded.items()
            }
            labels = labels.to(device, non_blocking=use_amp)
            remainder = len(train_loader) % args.gradient_accumulation_steps
            accumulation_size = (
                remainder
                if remainder
                and step > len(train_loader) - remainder
                else args.gradient_accumulation_steps
            )
            with torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=use_amp
            ):
                if multilabel:
                    logits = model(**encoded).logits
                    loss = F.binary_cross_entropy_with_logits(
                        logits.float(), labels, pos_weight=positive_weights
                    )
                else:
                    loss = model(**encoded, labels=labels).loss
                loss = loss / accumulation_size
            scaler.scale(loss).backward()
            running_loss += loss.item() * accumulation_size

            if (
                step % args.gradient_accumulation_steps == 0
                or step == len(train_loader)
            ):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        y_val, validation_probabilities = predict(
            model,
            validation_loader,
            device=device,
            use_amp=use_amp,
            multilabel=multilabel,
        )
        if multilabel:
            epoch_threshold, metrics = select_multilabel_threshold(
                y_val, validation_probabilities
            )
            record_metrics = {
                "validation_exact_match_accuracy": metrics["exact_match_accuracy"],
                "validation_macro_f1": metrics["macro_f1"],
                "validation_micro_f1": metrics["micro_f1"],
                "validation_hamming_loss": metrics["hamming_loss"],
                "threshold": epoch_threshold,
            }
        else:
            pred_val = validation_probabilities.argmax(axis=1)
            metrics = score_single_label(y_val, pred_val)
            epoch_threshold = 0.5
            record_metrics = {
                "validation_accuracy": metrics["accuracy"],
                "validation_macro_f1": metrics["macro_f1"],
                "threshold": "",
            }
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "learning_rate": epoch_learning_rate,
            **record_metrics,
        }
        validation_records.append(record)
        print(
            f"Epoch {epoch}/{args.epochs}: "
            f"loss={record['train_loss']:.4f} "
            f"val_accuracy={metrics.get('accuracy', metrics.get('exact_match_accuracy')):.4f} "
            f"val_macro_f1={metrics['macro_f1']:.4f}"
        )

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_threshold = epoch_threshold
            best_epoch = epoch
            model.save_pretrained(checkpoint_dir)
            tokenizer.save_pretrained(checkpoint_dir)
            metadata = {
                "dataset": args.dataset,
                "model_name": MODEL_NAME,
                "classes": [str(label) for label in classes],
                "multilabel": multilabel,
                "text_column": dataset_config["text"],
                "label_column": dataset_config["label"],
                "max_length": args.max_length,
                "selected_epoch": best_epoch,
                "validation_macro_f1": best_macro_f1,
                "threshold": best_threshold if multilabel else None,
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device) if use_amp else None,
                "mixed_precision": use_amp,
            }
            (checkpoint_dir / "metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    pd.DataFrame(validation_records).to_csv(
        result_dir / "validation_results.csv", index=False, encoding="utf-8-sig"
    )

    training_seconds = time.perf_counter() - started_at
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir).to(
        device
    )
    y_test, test_probabilities = predict(
        model,
        test_loader,
        device=device,
        use_amp=use_amp,
        multilabel=multilabel,
    )
    result = {
        "model": "PhoBERT",
        "dataset": args.dataset,
        "model_name": MODEL_NAME,
        "best_epoch": best_epoch,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "mixed_precision": use_amp,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if use_amp else "",
        "training_seconds": round(training_seconds, 2),
        "n_test": len(y_test),
        "model_path": str(checkpoint_dir.relative_to(ROOT)),
    }

    if multilabel:
        pred_test = (test_probabilities >= best_threshold).astype(np.int32)
        test_metrics = score_multilabel(y_test, pred_test)
        result.update(
            {
                "threshold": best_threshold,
                "test_accuracy": test_metrics["exact_match_accuracy"],
                "test_exact_match_accuracy": test_metrics["exact_match_accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
                "test_micro_f1": test_metrics["micro_f1"],
                "test_hamming_loss": test_metrics["hamming_loss"],
            }
        )

        confusion_rows = []
        for label_index, label in enumerate(classes):
            tn, fp, fn, tp = confusion_matrix(
                y_test[:, label_index],
                pred_test[:, label_index],
                labels=[0, 1],
            ).ravel()
            confusion_rows.append(
                {"label": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn}
            )
        pd.DataFrame(confusion_rows).to_csv(
            result_dir / "confusion.csv", index=False, encoding="utf-8-sig"
        )

        true_labels = [
            [classes[index] for index in np.flatnonzero(row)]
            for row in y_test
        ]
        predicted_labels = [
            [classes[index] for index in np.flatnonzero(row)]
            for row in pred_test
        ]
        errors = test_frame.drop(columns=["_aspect_labels"]).copy()
        errors["true_aspect_labels"] = [
            json.dumps(labels, ensure_ascii=False) for labels in true_labels
        ]
        errors["predicted_aspect_labels"] = [
            json.dumps(labels, ensure_ascii=False) for labels in predicted_labels
        ]
        errors["false_positive_labels"] = [
            json.dumps(sorted(set(predicted) - set(true)), ensure_ascii=False)
            for true, predicted in zip(true_labels, predicted_labels)
        ]
        errors["false_negative_labels"] = [
            json.dumps(sorted(set(true) - set(predicted)), ensure_ascii=False)
            for true, predicted in zip(true_labels, predicted_labels)
        ]
        errors["probabilities"] = [
            json.dumps(
                {
                    label: float(probability)
                    for label, probability in zip(classes, row)
                },
                ensure_ascii=False,
            )
            for row in test_probabilities
        ]
        error_mask = np.any(y_test != pred_test, axis=1)
        errors.loc[error_mask].to_csv(
            result_dir / "errors.csv", index=False, encoding="utf-8-sig"
        )
        print(
            f"Best validation Macro-F1={best_macro_f1:.4f} at epoch {best_epoch}; "
            f"threshold={best_threshold:.2f}, "
            f"test Exact Match={test_metrics['exact_match_accuracy']:.4f}, "
            f"Macro-F1={test_metrics['macro_f1']:.4f}, "
            f"Micro-F1={test_metrics['micro_f1']:.4f}, "
            f"Hamming Loss={test_metrics['hamming_loss']:.4f}"
        )
    else:
        pred_test = test_probabilities.argmax(axis=1)
        test_metrics = score_single_label(y_test, pred_test)
        result.update(
            {
                "test_accuracy": test_metrics["accuracy"],
                "test_macro_f1": test_metrics["macro_f1"],
            }
        )
        label_ids = list(range(len(classes)))
        matrix = confusion_matrix(y_test, pred_test, labels=label_ids)
        pd.DataFrame(
            matrix,
            index=[str(label) for label in classes],
            columns=[str(label) for label in classes],
        ).to_csv(result_dir / "confusion.csv", encoding="utf-8-sig")

        errors = test_frame.copy()
        errors["predicted_label"] = [classes[index] for index in pred_test]
        errors["predicted_confidence"] = test_probabilities.max(axis=1)
        errors["probabilities"] = [
            json.dumps(
                {str(label): float(probability) for label, probability in zip(classes, row)},
                ensure_ascii=False,
            )
            for row in test_probabilities
        ]
        errors = errors.loc[y_test != pred_test]
        errors.to_csv(result_dir / "errors.csv", index=False, encoding="utf-8-sig")
        print(
            f"Best validation Macro-F1={best_macro_f1:.4f} at epoch {best_epoch}; "
            f"test accuracy={test_metrics['accuracy']:.4f}, "
            f"test Macro-F1={test_metrics['macro_f1']:.4f}"
        )

    pd.DataFrame([result]).to_csv(
        result_dir / "test_results.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Saved checkpoint: {checkpoint_dir}")
    print(f"Saved results: {result_dir}")


if __name__ == "__main__":
    main()
