from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from src.config import CONFIG
from src.utils import ensure_parent_dir, save_json


def evaluate_predictions(y_true, y_pred) -> dict:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "n_samples": int(len(y_true)),
    }


def save_classification_report(y_true, y_pred, output_path: Path, title: str) -> None:
    report = classification_report(y_true, y_pred, digits=4)
    ensure_parent_dir(output_path)
    output_path.write_text(
        f"# {title}\n\n```text\n{report}\n```\n",
        encoding="utf-8",
    )


def save_confusion_matrix(y_true, y_pred, output_path: Path, title: str) -> None:
    labels = list(CONFIG.label_order)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    ensure_parent_dir(output_path)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_model_comparison_chart(comparison_df: pd.DataFrame, output_path: Path) -> None:
    ensure_parent_dir(output_path)
    metric = "macro_f1"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(comparison_df["model_name"], comparison_df[metric])
    ax.set_ylim(0, 1)
    ax.set_ylabel(metric)
    ax.set_title("Model Comparison")
    for idx, value in enumerate(comparison_df[metric].tolist()):
        ax.text(idx, value + 0.02, f"{value:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_metrics(metrics: dict, output_path: Path) -> None:
    save_json(metrics, output_path)
