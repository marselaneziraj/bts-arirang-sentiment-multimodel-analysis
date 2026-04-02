from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.config import CONFIG


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    display_name: str
    path: Path
    ready: bool
    notes: str = ""


def get_model_specs() -> dict[str, ModelSpec]:
    distilbert_ready = (CONFIG.distilbert_dir / "config.json").exists()
    return {
        "logreg": ModelSpec(
            name="logreg",
            model_type="sklearn",
            display_name="TF-IDF + Logistic Regression",
            path=CONFIG.logreg_model_path,
            ready=CONFIG.logreg_model_path.exists(),
        ),
        "naive_bayes": ModelSpec(
            name="naive_bayes",
            model_type="sklearn",
            display_name="TF-IDF + Multinomial Naive Bayes",
            path=CONFIG.naive_bayes_model_path,
            ready=CONFIG.naive_bayes_model_path.exists(),
        ),
        "svm": ModelSpec(
            name="svm",
            model_type="sklearn",
            display_name="TF-IDF + Linear SVM",
            path=CONFIG.svm_model_path,
            ready=CONFIG.svm_model_path.exists(),
        ),
        "distilbert": ModelSpec(
            name="distilbert",
            model_type="transformer",
            display_name="DistilBERT fine-tuned sentiment model",
            path=CONFIG.distilbert_dir,
            ready=distilbert_ready,
            notes="Run python run_training.py --train-distilbert to download and fine-tune the transformer checkpoint.",
        ),
    }


def list_models() -> list[dict]:
    return [
        {
            "name": spec.name,
            "display_name": spec.display_name,
            "type": spec.model_type,
            "ready": spec.ready,
            "path": str(spec.path),
            "notes": spec.notes,
        }
        for spec in get_model_specs().values()
    ]
