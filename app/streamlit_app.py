from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import json

import pandas as pd
import streamlit as st

from src.config import CONFIG
from src.model_registry import list_models
from src.predict import predict_texts

st.set_page_config(page_title="BTS ARIRANG Multi-Model Dashboard", layout="wide")

st.title("BTS ARIRANG Sentiment Dashboard")
st.caption("Compare multiple baseline sentiment models and optionally add DistilBERT.")

model_table = pd.DataFrame(list_models())
st.sidebar.subheader("Model registry")
st.sidebar.dataframe(model_table[["name", "type", "ready"]], use_container_width=True)

ready_models = model_table[model_table["ready"]]["name"].tolist() or ["logreg"]
model_name = st.selectbox("Choose a model", options=model_table["name"].tolist(), index=model_table["name"].tolist().index(ready_models[0]))

left, right = st.columns([2, 1])

with left:
    user_text = st.text_area(
        "Enter a review or comment",
        value="This album feels emotional, polished, and worth the wait.",
        height=140,
    )
    if st.button("Predict sentiment"):
        try:
            result = predict_texts([user_text], model_name=model_name)[0]
            st.subheader("Prediction")
            st.json(result)
        except Exception as exc:
            st.error(str(exc))

with right:
    st.subheader("Saved metrics")
    comparison_path = CONFIG.model_comparison_path
    if comparison_path.exists():
        comparison_df = pd.read_csv(comparison_path)
        st.dataframe(comparison_df, use_container_width=True)
    else:
        st.info("Run python run_training.py to generate metrics.")

st.divider()

dataset_path = CONFIG.demo_dataset if CONFIG.demo_dataset.exists() else CONFIG.default_dataset
df = pd.read_csv(dataset_path)

tab1, tab2, tab3, tab4 = st.tabs(["Dataset", "Sentiment split", "Feature importance", "Sample predictions"])

with tab1:
    st.subheader("Dataset preview")
    st.dataframe(df.head(25), use_container_width=True)

with tab2:
    st.subheader("Label distribution")
    distribution = df["label"].value_counts().rename_axis("label").reset_index(name="count")
    st.bar_chart(distribution.set_index("label"))
    if CONFIG.model_comparison_chart_path.exists():
        st.image(str(CONFIG.model_comparison_chart_path), caption="Macro F1 comparison")

with tab3:
    st.subheader("Feature importance from Logistic Regression")
    if CONFIG.feature_importance_path.exists():
        features = pd.read_csv(CONFIG.feature_importance_path)
        st.dataframe(features.head(40), use_container_width=True)
    else:
        st.info("Train the baseline models first to generate feature importance.")

with tab4:
    st.subheader("Sample predictions")
    if CONFIG.prediction_examples_path.exists():
        preview = pd.read_csv(CONFIG.prediction_examples_path)
        st.dataframe(preview.head(40), use_container_width=True)
    else:
        st.info("Run training first to generate sample predictions.")
