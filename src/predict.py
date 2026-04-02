from __future__ import annotations

from pathlib import Path
from typing import Iterable

import joblib
import numpy as np

from src.config import CONFIG
from src.model_registry import get_model_specs
from src.preprocessing import prepare_inference_texts

_MODEL_CACHE: dict[str, object] = {}


def _softmax(values):
    values = np.array(values, dtype=float)
    exp = np.exp(values - values.max())
    return exp / exp.sum()


def load_model(model_name: str = "logreg"):
    if model_name in _MODEL_CACHE:
        return _MODEL_CACHE[model_name]

    specs = get_model_specs()
    if model_name not in specs:
        raise ValueError(f"Unknown model_name: {model_name}")

    spec = specs[model_name]
    if not spec.ready:
        raise FileNotFoundError(spec.notes or f"Model '{model_name}' is not available yet.")

    if spec.model_type == "sklearn":
        model = joblib.load(spec.path)
    else:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:  # pragma: no cover - only hit when dependency missing
            raise ImportError("transformers is required for DistilBERT inference") from exc

        tokenizer = AutoTokenizer.from_pretrained(spec.path)
        model = AutoModelForSequenceClassification.from_pretrained(spec.path)
        model.eval()
        model = {"tokenizer": tokenizer, "model": model}

    _MODEL_CACHE[model_name] = model
    return model


def _predict_sklearn(model, texts: list[str]) -> list[dict]:
    labels = model.predict(texts).tolist()
    probabilities = model.predict_proba(texts) if hasattr(model, "predict_proba") else None
    decision_scores = model.decision_function(texts) if hasattr(model, "decision_function") else None

    outputs: list[dict] = []
    for idx, text in enumerate(texts):
        row = {"cleaned_text": text, "predicted_label": labels[idx]}
        if probabilities is not None:
            class_probs = {str(cls): float(probabilities[idx][class_idx]) for class_idx, cls in enumerate(model.classes_)}
            row["probabilities"] = class_probs
            row["confidence"] = float(np.max(probabilities[idx]))
        elif decision_scores is not None:
            scores = decision_scores[idx]
            if np.ndim(scores) == 0:
                row["confidence"] = float(abs(scores))
            else:
                probs = _softmax(scores)
                row["probabilities"] = {str(cls): float(probs[class_idx]) for class_idx, cls in enumerate(model.classes_)}
                row["confidence"] = float(np.max(probs))
        outputs.append(row)
    return outputs


def _predict_distilbert(bundle, texts: list[str]) -> list[dict]:
    import torch

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1).cpu().numpy()

    id2label = model.config.id2label
    outputs: list[dict] = []
    for idx, text in enumerate(texts):
        probs = probabilities[idx]
        pred_idx = int(np.argmax(probs))
        label = id2label[pred_idx]
        row_probs = {id2label[i]: float(probs[i]) for i in range(len(probs))}
        outputs.append(
            {
                "cleaned_text": text,
                "predicted_label": label,
                "probabilities": row_probs,
                "confidence": float(np.max(probs)),
            }
        )
    return outputs


def predict_texts(texts: Iterable[str], model_name: str = "logreg") -> list[dict]:
    cleaned = prepare_inference_texts(texts)
    model = load_model(model_name=model_name)

    if isinstance(model, dict) and "tokenizer" in model:
        raw_outputs = _predict_distilbert(model, cleaned)
    else:
        raw_outputs = _predict_sklearn(model, cleaned)

    outputs: list[dict] = []
    for original_text, prediction in zip(texts, raw_outputs):
        outputs.append(
            {
                "model_name": model_name,
                "text": original_text,
                **prediction,
            }
        )
    return outputs
