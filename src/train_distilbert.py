from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src.config import CONFIG
from src.preprocessing import prepare_training_frame
from src.utils import ensure_dir, save_json

MODEL_NAME = "distilbert-base-uncased"


def _lazy_import_transformers():
    try:
        import numpy as np  # noqa: F401
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
        return Dataset, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments
    except Exception as exc:  # pragma: no cover - only hit when dependency missing
        raise ImportError(
            "Transformers dependencies are not installed. Install requirements.txt first."
        ) from exc


def train_distilbert(dataset_path: Path | None = None, epochs: int = 2, batch_size: int = 8) -> dict:
    Dataset, AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments = _lazy_import_transformers()

    dataset_path = Path(dataset_path) if dataset_path else CONFIG.default_dataset
    raw_df = pd.read_csv(dataset_path)
    df = prepare_training_frame(raw_df)

    label2id = {label: idx for idx, label in enumerate(CONFIG.label_order)}
    id2label = {idx: label for label, idx in label2id.items()}

    train_df, test_df = train_test_split(
        df[["text", "label"]],
        test_size=0.2,
        random_state=CONFIG.random_state,
        stratify=df["label"],
    )
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df["label_id"] = train_df["label"].map(label2id)
    test_df["label_id"] = test_df["label"].map(label2id)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_ds = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "label"}), preserve_index=False)
    test_ds = Dataset.from_pandas(test_df[["text", "label_id"]].rename(columns={"label_id": "label"}), preserve_index=False)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True)

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(CONFIG.label_order),
        id2label=id2label,
        label2id=label2id,
    )

    output_dir = CONFIG.distilbert_dir.parent / "training_runs"
    ensure_dir(output_dir)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        report_to=[],
        logging_steps=10,
        save_total_limit=1,
    )

    def compute_metrics(eval_pred):
        import numpy as np
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro"),
            "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
            "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    eval_metrics = trainer.evaluate()

    ensure_dir(CONFIG.distilbert_dir)
    
    # Save the best model explicitly
    best_model_checkpoint = trainer.state.best_model_checkpoint
    if best_model_checkpoint:
        trainer.model.save_pretrained(str(CONFIG.distilbert_dir))
    else:
        trainer.save_model(str(CONFIG.distilbert_dir))
    
    tokenizer.save_pretrained(str(CONFIG.distilbert_dir))

    metrics = {
        "model_name": "distilbert",
        "accuracy": round(float(eval_metrics.get("eval_accuracy", 0.0)), 4),
        "macro_f1": round(float(eval_metrics.get("eval_macro_f1", 0.0)), 4),
        "macro_precision": round(float(eval_metrics.get("eval_macro_precision", 0.0)), 4),
        "macro_recall": round(float(eval_metrics.get("eval_macro_recall", 0.0)), 4),
        "n_samples": int(len(test_df)),
        "base_model": MODEL_NAME,
    }
    save_json(metrics, CONFIG.metrics_dir / "distilbert_metrics.json")
    save_json(
        {
            "ready": True,
            "message": "DistilBERT fine-tuned model available.",
            "path": str(CONFIG.distilbert_dir),
            "base_model": MODEL_NAME,
        },
        CONFIG.distilbert_status_path,
    )
    return metrics
