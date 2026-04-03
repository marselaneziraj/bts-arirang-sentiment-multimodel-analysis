
 # BTS ARIRANG Sentiment Analysis

Multi-model NLP project for analyzing public sentiment toward **BTS's ARIRANG** using API-collected review-style text and comments from platforms such as **YouTube** and **Reddit**.

This repository is designed to be **portfolio-ready**, **GitHub-friendly**, and easy to extend from classical machine learning baselines to transformer-based modeling with **DistilBERT**.

---

## Why this project

Most sentiment analysis portfolios stop at a single notebook and one model. This project goes further:

- compares **multiple baseline models** instead of only one
- includes **saved models** and a **model registry**
- exposes predictions through a **FastAPI API**
- provides a **Streamlit dashboard**
- supports **live data collection** through APIs
- includes a **DistilBERT pipeline** for a stronger deep learning extension

This makes it suitable for showcasing skills in:

- NLP
- text preprocessing
- model training and evaluation
- experiment comparison
- API development
- dashboarding
- project structure for GitHub

---

## Project highlights

### Models included

**Baseline models**
- TF-IDF + Logistic Regression
- TF-IDF + Multinomial Naive Bayes
- TF-IDF + Linear SVM

**Advanced model**
- DistilBERT training and inference pipeline included
- fine-tuned DistilBERT weights are **not bundled**, but the code to train them is already included

### Application components
- **FastAPI** prediction API with model switching
- **Streamlit** dashboard for interactive testing and comparison
- **YouTube API** collection script
- **Reddit API** collection script
- packaged **seed dataset** so the project runs immediately

---

## Repository structure

```text
bts-arirang-sentiment-multimodel/
│
├── api/                         # FastAPI app
│   └── main.py
├── app/                         # Streamlit dashboard
│   └── streamlit_app.py
├── data/
│   ├── labeled/                 # labeled seed and harder holdout datasets
│   │   ├── seed_reviews_labeled.csv
│   │   └── challenge_holdout.csv
│   ├── processed/               # metrics, comparisons, sample outputs
│   │   ├── demo_dataset.csv
│   │   ├── feature_importance.csv
│   │   ├── model_comparison.csv
│   │   ├── sample_predictions.csv
│   │   └── metrics/
│   └── raw/                     # collected comments from APIs
│       ├── reddit_comments.csv
│       └── youtube_comments.csv
├── models/
│   ├── distilbert/
│   ├── logreg_pipeline.joblib
│   ├── naive_bayes_pipeline.joblib
│   └── svm_pipeline.joblib
├── notebooks/                   # walkthrough and exploration notebooks
├── reports/                     # evaluation reports and figures
├── src/                         # source code
├── tests/                       # unit tests
├── .env.example                 # environment variable template
├── .gitignore
├── LICENSE
├── requirements.txt
├── run_collection.py
├── run_predict.py
└── run_training.py
```

---

## Included results

The bundled baseline models are evaluated on a **harder challenge holdout** rather than a trivial split, so the metrics look more realistic and are easier to defend in interviews.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Naive Bayes | 0.7315 | 0.7299 |
| SVM | 0.7222 | 0.7213 |
| Logistic Regression | 0.7130 | 0.7150 |

Saved outputs are included in:
- `data/processed/model_comparison.csv`
- `data/processed/metrics/`
- `reports/evaluation_report.md`

---

## Quick start

### 1. Create a virtual environment

**Windows PowerShell**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train or refresh the baseline models

```bash
python run_training.py
```

### 4. Run the API

```bash
uvicorn api.main:app --reload
```

### 5. Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## Command-line prediction

Use any saved baseline model directly from the terminal:

```bash
python run_predict.py "This comeback feels polished and emotional" --model logreg
python run_predict.py "The production sounds messy and forgettable" --model svm
python run_predict.py "It is decent but not my favorite release" --model naive_bayes
```

Available model names:
- `logreg`
- `naive_bayes`
- `svm`
- `distilbert` *(after training or adding the checkpoint locally)*

---

## API example

Start the API:

```bash
uvicorn api.main:app --reload
```

Example request:

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "This album is cohesive and addictive", "model_name": "svm"}'
```

Expected response shape:

```json
{
  "text": "This album is cohesive and addictive",
  "model_name": "svm",
  "label": "positive",
  "confidence": 0.78
}
```

---

## Collect live BTS ARIRANG comments

The repository includes API-based data collection scripts.

### 1. Create a `.env` file

Copy the example file:

```bash
cp .env.example .env
```

On Windows, create `.env` manually from `.env.example` if needed.

### 2. Add your API credentials

Fill in the required keys for:
- YouTube Data API
- Reddit API

### 3. Run collection

```bash
python run_collection.py
```

Collected files will be saved into:
- `data/raw/youtube_comments.csv`
- `data/raw/reddit_comments.csv`

---

## Train DistilBERT

The full DistilBERT workflow is included, but the final checkpoint is not pre-bundled.

Train it locally with:

```bash
python run_training.py --train-distilbert --distilbert-epochs 2 --distilbert-batch-size 8
```

After training, the checkpoint will be stored under:

```text
models/distilbert/final/
```

Once that exists, you can use `distilbert` in the API and dashboard like the other models.

## Notes

- The included data is a **seed/demo dataset** so the project works immediately.
- For a stronger real-world version, collect fresh comments with the provided API scripts.
- DistilBERT is intentionally separated from the baseline workflow so the comparison between classical NLP and transformer NLP is clear.
- This repository is intended for **educational and portfolio use**.

---

