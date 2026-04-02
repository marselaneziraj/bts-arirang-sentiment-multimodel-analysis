from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.preprocessing import clean_text, prepare_inference_texts


def test_clean_text_removes_url_and_lowercases():
    text = "Amazing album!!! https://example.com"
    assert clean_text(text) == "amazing album"


def test_prepare_inference_texts_returns_same_length():
    texts = ["Great comeback", "Not for me"]
    cleaned = prepare_inference_texts(texts)
    assert len(cleaned) == 2
