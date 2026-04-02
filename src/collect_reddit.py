from __future__ import annotations

from typing import Iterable

import pandas as pd
import praw

from src.config import CONFIG
from src.utils import save_dataframe

DEFAULT_SUBREDDITS = ["bangtan", "kpop", "popheads", "music"]
DEFAULT_SEARCH_QUERY = "BTS ARIRANG"


def get_reddit_client() -> praw.Reddit:
    if not (CONFIG.reddit_client_id and CONFIG.reddit_client_secret and CONFIG.reddit_user_agent):
        raise ValueError("Missing Reddit API credentials in .env")

    return praw.Reddit(
        client_id=CONFIG.reddit_client_id,
        client_secret=CONFIG.reddit_client_secret,
        user_agent=CONFIG.reddit_user_agent,
    )


def collect_reddit_comments(
    search_query: str = DEFAULT_SEARCH_QUERY,
    subreddits: Iterable[str] = DEFAULT_SUBREDDITS,
    limit_per_subreddit: int = 10,
    output_path=None,
) -> pd.DataFrame:
    reddit = get_reddit_client()
    rows: list[dict] = []

    for subreddit_name in subreddits:
        subreddit = reddit.subreddit(subreddit_name)
        for submission in subreddit.search(search_query, limit=limit_per_subreddit, sort="relevance"):
            submission.comments.replace_more(limit=0)
            for comment in submission.comments.list():
                body = getattr(comment, "body", "") or ""
                if len(body.strip()) < 5:
                    continue

                rows.append(
                    {
                        "source": "reddit",
                        "text": body,
                        "author": str(getattr(comment, "author", "")),
                        "created_at": getattr(comment, "created_utc", ""),
                        "likes_or_upvotes": getattr(comment, "score", 0),
                        "url": f"https://www.reddit.com{comment.permalink}",
                        "label": "",
                    }
                )

    df = pd.DataFrame(rows).drop_duplicates(subset=["text"]).reset_index(drop=True)
    path = output_path or CONFIG.raw_reddit_path
    save_dataframe(df, path)
    return df
