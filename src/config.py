from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LABELED_DIR = DATA_DIR / "labeled"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class AppConfig:
    artist_name: str = "BTS"
    album_name: str = "ARIRANG"
    random_state: int = 42
    label_order: tuple[str, ...] = ("negative", "neutral", "positive")

    default_dataset: Path = LABELED_DIR / "seed_reviews_labeled.csv"
    challenge_dataset: Path = LABELED_DIR / "challenge_holdout.csv"
    demo_dataset: Path = PROCESSED_DIR / "demo_dataset.csv"
    latest_dataset: Path = PROCESSED_DIR / "latest_dataset.csv"
    raw_youtube_path: Path = RAW_DIR / "youtube_comments.csv"
    raw_reddit_path: Path = RAW_DIR / "reddit_comments.csv"

    logreg_model_path: Path = MODELS_DIR / "logreg_pipeline.joblib"
    naive_bayes_model_path: Path = MODELS_DIR / "naive_bayes_pipeline.joblib"
    svm_model_path: Path = MODELS_DIR / "svm_pipeline.joblib"
    distilbert_dir: Path = MODELS_DIR / "distilbert" / "final"
    distilbert_status_path: Path = MODELS_DIR / "distilbert" / "status.json"

    metrics_dir: Path = PROCESSED_DIR / "metrics"
    model_comparison_path: Path = PROCESSED_DIR / "model_comparison.csv"
    feature_importance_path: Path = PROCESSED_DIR / "feature_importance.csv"
    prediction_examples_path: Path = PROCESSED_DIR / "sample_predictions.csv"
    evaluation_report_path: Path = REPORTS_DIR / "evaluation_report.md"
    model_comparison_chart_path: Path = FIGURES_DIR / "model_comparison.png"
    confusion_matrix_dir: Path = FIGURES_DIR / "confusion_matrices"

    youtube_api_key: str = os.getenv("YOUTUBE_API_KEY", "")
    youtube_video_ids: str = os.getenv("YOUTUBE_VIDEO_IDS", "")
    reddit_client_id: str = os.getenv("REDDIT_CLIENT_ID", "")
    reddit_client_secret: str = os.getenv("REDDIT_CLIENT_SECRET", "")
    reddit_user_agent: str = os.getenv("REDDIT_USER_AGENT", "bts-arirang-sentiment-app/0.2")


CONFIG = AppConfig()
