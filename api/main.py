from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import CONFIG
from src.model_registry import list_models
from src.predict import predict_texts

app = FastAPI(title="BTS ARIRANG Sentiment API", version="2.0.0")


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to classify")
    model_name: str = Field("logreg", description="One of: logreg, naive_bayes, svm, distilbert")


class BatchPredictRequest(BaseModel):
    texts: list[str]
    model_name: str = Field("logreg", description="One of: logreg, naive_bayes, svm, distilbert")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": list_models()}


@app.get("/models")
def models() -> dict:
    return {"available_models": list_models()}


@app.get("/info")
def info() -> dict:
    return {
        "project": "BTS ARIRANG Sentiment Analysis",
        "artist": CONFIG.artist_name,
        "album": CONFIG.album_name,
        "modes": ["demo", "live collection", "multi-model inference"],
    }


@app.post("/predict")
def predict(payload: PredictRequest) -> dict:
    try:
        result = predict_texts([payload.text], model_name=payload.model_name)[0]
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/batch")
def predict_batch(payload: BatchPredictRequest) -> dict:
    try:
        return {"results": predict_texts(payload.texts, model_name=payload.model_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
