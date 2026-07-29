"""
===============================================================================
 CreditPulse - Interactive Borrower Risk Classification Dashboard
 M.Tech (AIML/DSE) - Machine Learning - Assignment 2
 Author: Amit Kumar Mishra (2025ac05493)
===============================================================================
Loads 5 pre-trained classification pipelines (each bundling its own one-hot /
scaling preprocessing) trained on the UCI Statlog German Credit dataset, and
lets the evaluator upload a test CSV, pick a model, and inspect its
performance (metrics + confusion matrix + classification report).
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, matthews_corrcoef,
                              precision_score, recall_score, roc_auc_score)

st.set_page_config(page_title="CreditPulse | Risk Classifier", page_icon="\U0001F4B3", layout="wide")

MODEL_DIRECTORY = "model"
TARGET_COLUMN = "credit_verdict"

# Friendly label -> saved pipeline filename
MODEL_REGISTRY = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "K-Nearest Neighbor": "k-nearest_neighbor.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Random Forest (Ensemble)": "random_forest_ensemble.joblib",
}


@st.cache_resource
def load_trained_pipeline(model_filename: str):
    return joblib.load(os.path.join(MODEL_DIRECTORY, model_filename))


@st.cache_data
def load_default_test_ledger() -> pd.DataFrame:
    return pd.read_csv("test_data.csv")


def compute_scorecard(true_labels, predicted_labels, predicted_scores) -> dict:
    return {
        "Accuracy": accuracy_score(true_labels, predicted_labels),
        "AUC Score": roc_auc_score(true_labels, predicted_scores),
        "Precision": precision_score(true_labels, predicted_labels, zero_division=0),
        "Recall": recall_score(true_labels, predicted_labels, zero_division=0),
        "F1 Score": f1_score(true_labels, predicted_labels, zero_division=0),
        "MCC Score": matthews_corrcoef(true_labels, predicted_labels),
    }


# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
st.sidebar.title("\U0001F4B3 CreditPulse Controls")
chosen_model_label = st.sidebar.selectbox("Choose a classification model", list(MODEL_REGISTRY.keys()))

uploaded_csv = st.sidebar.file_uploader(
    "Upload test data (CSV) - optional", type=["csv"],
    help="Must contain the same feature columns as test_data.csv, plus the true 'credit_verdict' column.",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "If no file is uploaded, the bundled `test_data.csv` "
    "(a 20% hold-out slice never seen during training) is used automatically."
)

# -----------------------------------------------------------------------------
# Main page
# -----------------------------------------------------------------------------
st.title("\U0001F4B3 CreditPulse: Borrower Credit Risk Classifier")
st.markdown(
    "Predicts whether a loan applicant is a **Good (0)** or **Bad (1)** credit "
    "risk, using 5 classification models trained on the UCI *Statlog German "
    "Credit Data* dataset."
)

evaluation_ledger = pd.read_csv(uploaded_csv) if uploaded_csv is not None else load_default_test_ledger()

with st.expander("\U0001F4C4 Preview of the test data being evaluated", expanded=False):
    st.dataframe(evaluation_ledger.head(15), use_container_width=True)
    st.caption(f"Total rows loaded: {evaluation_ledger.shape[0]}")

if TARGET_COLUMN not in evaluation_ledger.columns:
    st.error(
        f"The uploaded file must contain a '{TARGET_COLUMN}' column (0 = Good, "
        "1 = Bad) so that evaluation metrics can be computed."
    )
    st.stop()

feature_columns_only = evaluation_ledger.drop(columns=[TARGET_COLUMN])
ground_truth_labels = evaluation_ledger[TARGET_COLUMN]

active_pipeline = load_trained_pipeline(MODEL_REGISTRY[chosen_model_label])
predicted_labels = active_pipeline.predict(feature_columns_only)
predicted_scores = active_pipeline.predict_proba(feature_columns_only)[:, 1]

st.subheader(f"\U0001F4CA Results for: {chosen_model_label}")

scorecard = compute_scorecard(ground_truth_labels, predicted_labels, predicted_scores)
metric_columns = st.columns(len(scorecard))
for column_slot, (metric_name, metric_value) in zip(metric_columns, scorecard.items()):
    column_slot.metric(metric_name, f"{metric_value:.3f}")

left_pane, right_pane = st.columns(2)

with left_pane:
    st.markdown("#### Confusion Matrix")
    confusion_grid = confusion_matrix(ground_truth_labels, predicted_labels)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    sns.heatmap(
        confusion_grid, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Predicted Good", "Predicted Bad"],
        yticklabels=["Actual Good", "Actual Bad"], ax=ax,
    )
    st.pyplot(fig)

with right_pane:
    st.markdown("#### Classification Report")
    report_text = classification_report(
        ground_truth_labels, predicted_labels, target_names=["Good (0)", "Bad (1)"], zero_division=0
    )
    st.code(report_text)

st.markdown("---")
st.markdown("#### \U0001F3C6 All-Model Comparison (from training-time evaluation)")
try:
    scoreboard_df = pd.read_csv(os.path.join(MODEL_DIRECTORY, "model_comparison_scoreboard.csv"))
    st.dataframe(scoreboard_df, use_container_width=True, hide_index=True)
except FileNotFoundError:
    st.info("Run model/train_models.py first to generate the comparison scoreboard.")

st.caption("Built with Streamlit | CreditPulse | BITS Pilani WILP - M.Tech AIML/DSE")
