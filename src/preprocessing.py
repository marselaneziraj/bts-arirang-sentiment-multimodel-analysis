from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MULTISPACE_PATTERN = re.compile(r"\s+")
NON_WORD_EDGE_PATTERN = re.compile(r"(^\W+|\W+$)")
REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{3,}")


def clean_text(text: str) -> str:
    if text is None:
        return ""
    value = str(text)
    value = value.replace("\n", " ").replace("\r", " ")
    value = URL_PATTERN.sub(" ", value)
    value = value.lower().strip()
    value = REPEATED_CHAR_PATTERN.sub(r"\1\1", value)
    value = MULTISPACE_PATTERN.sub(" ", value)
    value = NON_WORD_EDGE_PATTERN.sub("", value)
    return value.strip()


def prepare_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    required_cols = {"text", "label"}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    prepared = df.copy()
    prepared["text"] = prepared["text"].fillna("").map(clean_text)
    prepared["label"] = prepared["label"].astype(str).str.lower().str.strip()
    prepared = prepared[prepared["label"].isin(["negative", "neutral", "positive"])]
    prepared = prepared[prepared["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)
    return prepared


def prepare_inference_texts(texts: Iterable[str]) -> list[str]:
    return [clean_text(text) for text in texts]
