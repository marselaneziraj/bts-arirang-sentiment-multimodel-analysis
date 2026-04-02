from __future__ import annotations

from typing import Iterable

import pandas as pd
from googleapiclient.discovery import build

from src.config import CONFIG
from src.utils import save_dataframe

DEFAULT_VIDEO_QUERIES = [
    "BTS ARIRANG official",
    "BTS ARIRANG album reaction",
    "BTS ARIRANG review",
]


def search_video_ids(youtube, queries: Iterable[str], max_results: int = 3) -> list[str]:
    video_ids: list[str] = []
    for query in queries:
        response = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=max_results,
            order="relevance",
        ).execute()

        for item in response.get("items", []):
            video_id = item.get("id", {}).get("videoId")
            if video_id:
                video_ids.append(video_id)

    return list(dict.fromkeys(video_ids))


def fetch_comments_for_video(youtube, video_id: str, max_pages: int = 3) -> list[dict]:
    rows: list[dict] = []
    next_page_token = None
    pages = 0

    while pages < max_pages:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            pageToken=next_page_token,
            textFormat="plainText",
            order="relevance",
        ).execute()

        for item in response.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            rows.append(
                {
                    "source": "youtube",
                    "text": top.get("textDisplay", ""),
                    "author": top.get("authorDisplayName", ""),
                    "created_at": top.get("publishedAt", ""),
                    "likes_or_upvotes": top.get("likeCount", 0),
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "label": "",
                }
            )

        next_page_token = response.get("nextPageToken")
        pages += 1
        if not next_page_token:
            break

    return rows


def collect_youtube_comments(output_path=None) -> pd.DataFrame:
    if not CONFIG.youtube_api_key:
        raise ValueError("Missing YOUTUBE_API_KEY in .env")

    youtube = build("youtube", "v3", developerKey=CONFIG.youtube_api_key)
    configured_ids = [v.strip() for v in CONFIG.youtube_video_ids.split(",") if v.strip()]
    video_ids = configured_ids or search_video_ids(youtube, DEFAULT_VIDEO_QUERIES)

    all_rows: list[dict] = []
    for video_id in video_ids:
        all_rows.extend(fetch_comments_for_video(youtube, video_id=video_id))

    df = pd.DataFrame(all_rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
    path = output_path or CONFIG.raw_youtube_path
    save_dataframe(df, path)
    return df
