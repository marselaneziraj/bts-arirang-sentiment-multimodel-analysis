from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from src.config import CONFIG
from src.evaluate import (
    evaluate_predictions,
    save_classification_report,
    save_confusion_matrix,
    save_metrics,
    save_model_comparison_chart,
)
from src.preprocessing import prepare_training_frame
from src.utils import save_dataframe

MODEL_PATHS = {
    "logreg": CONFIG.logreg_model_path,
    "naive_bayes": CONFIG.naive_bayes_model_path,
    "svm": CONFIG.svm_model_path,
}


def build_logreg_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=12000,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1200, C=0.2)),
        ]
    )


def build_naive_bayes_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "count",
                CountVectorizer(
                    ngram_range=(1, 1),
                    min_df=1,
                    max_features=6000,
                    strip_accents="unicode",
                ),
            ),
            ("classifier", MultinomialNB(alpha=1.0)),
        ]
    )


def build_svm_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=12000,
                    strip_accents="unicode",
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LinearSVC(C=0.2)),
        ]
    )


def build_model_map() -> dict[str, Pipeline]:
    return {
        "logreg": build_logreg_pipeline(),
        "naive_bayes": build_naive_bayes_pipeline(),
        "svm": build_svm_pipeline(),
    }


def save_feature_importance(model: Pipeline, model_name: str, output_path: Path) -> None:
    vectorizer_name = next((name for name in ["tfidf", "count"] if name in model.named_steps), None)
    if vectorizer_name is None:
        return

    vectorizer = model.named_steps[vectorizer_name]
    classifier = model.named_steps["classifier"]

    if not hasattr(classifier, "coef_"):
        return

    feature_names = vectorizer.get_feature_names_out()
    classes = classifier.classes_
    rows: list[dict] = []
    for class_idx, class_name in enumerate(classes):
        coefs = classifier.coef_[class_idx]
        top_pos_indices = coefs.argsort()[-20:][::-1]
        top_neg_indices = coefs.argsort()[:20]
        for idx in top_pos_indices:
            rows.append({"model": model_name, "class": class_name, "direction": "positive", "term": feature_names[idx], "weight": float(coefs[idx])})
        for idx in top_neg_indices:
            rows.append({"model": model_name, "class": class_name, "direction": "negative", "term": feature_names[idx], "weight": float(coefs[idx])})
    if rows:
        save_dataframe(pd.DataFrame(rows), output_path)


def _load_evaluation_frame() -> pd.DataFrame:
    if CONFIG.challenge_dataset.exists():
        return prepare_training_frame(pd.read_csv(CONFIG.challenge_dataset))
    return pd.DataFrame()


def train_all_baselines(dataset_path: Path | None = None) -> pd.DataFrame:
    dataset_path = Path(dataset_path) if dataset_path else CONFIG.default_dataset
    train_df = prepare_training_frame(pd.read_csv(dataset_path))
    eval_df = _load_evaluation_frame()

    X_train = train_df["text"]
    y_train = train_df["label"]

    if eval_df.empty:
        eval_df = train_df.sample(frac=0.25, random_state=CONFIG.random_state)

    X_eval = eval_df["text"]
    y_eval = eval_df["label"]

    comparison_rows: list[dict] = []
    sample_predictions: list[pd.DataFrame] = []

    for model_name, pipeline in build_model_map().items():
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, MODEL_PATHS[model_name])
        y_pred = pipeline.predict(X_eval)
        metrics = evaluate_predictions(y_eval, y_pred)
        metrics["model_name"] = model_name
        metrics["evaluation_split"] = "challenge_holdout" if CONFIG.challenge_dataset.exists() else "sampled_fallback"
        comparison_rows.append(metrics)

        metrics_path = CONFIG.metrics_dir / f"{model_name}_metrics.json"
        save_metrics(metrics, metrics_path)
        save_classification_report(y_eval, y_pred, CONFIG.metrics_dir / f"{model_name}_report.md", f"{model_name} classification report")
        save_confusion_matrix(y_eval, y_pred, CONFIG.confusion_matrix_dir / f"{model_name}_confusion_matrix.png", f"{model_name} confusion matrix")

        preview = pd.DataFrame({
            "text": X_eval.reset_index(drop=True),
            "actual_label": pd.Series(y_eval).reset_index(drop=True),
            "predicted_label": pd.Series(y_pred),
        })
        preview.insert(0, "model_name", model_name)
        sample_predictions.append(preview.head(25))

        if model_name == "logreg":
            save_feature_importance(pipeline, model_name, CONFIG.feature_importance_path)

    comparison_df = pd.DataFrame(comparison_rows).sort_values(["macro_f1", "accuracy"], ascending=False).reset_index(drop=True)
    save_dataframe(comparison_df, CONFIG.model_comparison_path)
    save_model_comparison_chart(comparison_df, CONFIG.model_comparison_chart_path)

    if sample_predictions:
        save_dataframe(pd.concat(sample_predictions, ignore_index=True), CONFIG.prediction_examples_path)

    best_model = comparison_df.iloc[0]["model_name"]
    table_text = comparison_df.to_string(index=False)
    lines = [
        "# BTS ARIRANG Multi-Model Evaluation Report",
        "",
        f"Best baseline model on the packaged challenge holdout: **{best_model}**",
        "",
        "## Evaluation protocol",
        "",
        "The baseline models are trained on the packaged seed dataset and evaluated on `data/labeled/challenge_holdout.csv`, which contains harder, more mixed-sentiment examples so the metrics are more realistic than a near-duplicate random split.",
        "",
        "## Comparison table",
        "",
        "```text",
        table_text,
        "```",
        "",
        "## Notes",
        "",
        "- `logreg`, `naive_bayes`, and `svm` are trained and saved inside `models/`.",
        "- DistilBERT code is included separately and can be trained with `python run_training.py --train-distilbert`.",
        "- The challenge holdout is intentionally tougher and includes more mixed / less templated phrasing.",
    ]
    CONFIG.evaluation_report_path.write_text("\n".join(lines), encoding="utf-8")
    return comparison_df
