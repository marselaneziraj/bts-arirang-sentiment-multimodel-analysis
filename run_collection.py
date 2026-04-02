from __future__ import annotations

from src.build_dataset import build_latest_dataset
from src.collect_reddit import collect_reddit_comments
from src.collect_youtube import collect_youtube_comments


if __name__ == "__main__":
    youtube_df = collect_youtube_comments()
    print(f"Collected {len(youtube_df)} YouTube comments")

    reddit_df = collect_reddit_comments()
    print(f"Collected {len(reddit_df)} Reddit comments")

    latest_path = build_latest_dataset()
    print(f"Saved combined raw dataset to {latest_path}")
