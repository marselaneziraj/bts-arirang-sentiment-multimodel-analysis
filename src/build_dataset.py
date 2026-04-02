from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CONFIG
from src.preprocessing import prepare_training_frame
from src.utils import save_dataframe


def build_latest_dataset(output_path: Path | None = None) -> Path:
    frames: list[pd.DataFrame] = []
    if CONFIG.raw_youtube_path.exists():
        frames.append(pd.read_csv(CONFIG.raw_youtube_path))
    if CONFIG.raw_reddit_path.exists():
        frames.append(pd.read_csv(CONFIG.raw_reddit_path))

    if not frames:
        raise FileNotFoundError("No raw files found. Run collection first or use the included labeled seed dataset.")

    raw = pd.concat(frames, ignore_index=True)
    keep_cols = [col for col in ["source", "text", "author", "created_at", "url", "likes_or_upvotes", "label"] if col in raw.columns]
    latest = raw[keep_cols].copy()

    if "label" not in latest.columns:
        latest["label"] = ""

    # For live collected comments, keep unlabeled rows as a separate inference dataset.
    path = output_path or CONFIG.latest_dataset
    save_dataframe(latest, path)
    return path


def build_demo_dataset(output_path: Path | None = None) -> Path:
    df = pd.read_csv(CONFIG.default_dataset)
    prepared = prepare_training_frame(df)
    path = output_path or CONFIG.demo_dataset
    save_dataframe(prepared, path)
    return path


if __name__ == "__main__":
    out = build_demo_dataset()
    print(f"Saved demo dataset to {out}")
