"""
===============================================================================
 Project      : CreditPulse - Borrower Risk Classification Suite
 Course       : Machine Learning (S2-25_AIMLCZG565) - Assignment 2
 Author       : Amit Kumar Mishra
 Description  : Trains and evaluates 5 classification models on the UCI
                Statlog (German Credit Data) dataset to predict whether a
                loan applicant is a GOOD or BAD credit risk.
===============================================================================

Dataset source (raw, unmodified, hosted mirror of the original UCI dataset):
    https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv
Original source (UCI Machine Learning Repository):
    https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data

The file has NO header row. Column meanings (from the UCI documentation) are
assigned manually below.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                              precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RANDOM_SEED = 42

# -----------------------------------------------------------------------------
# 1. Load the raw ledger of loan applicants
# -----------------------------------------------------------------------------
COLUMN_LABELS = [
    "checking_account_status", "duration_months", "credit_history", "loan_purpose",
    "credit_amount", "savings_account_bonds", "employment_since", "installment_rate_pct",
    "personal_status_sex", "other_debtors_guarantors", "residence_since_years",
    "property_type", "age_years", "other_installment_plans", "housing_type",
    "existing_credits_count", "job_type", "dependents_count", "has_telephone",
    "is_foreign_worker", "credit_verdict",
]

borrower_ledger = pd.read_csv("german_raw.csv", header=None, names=COLUMN_LABELS)

# Original encoding: 1 = Good risk, 2 = Bad risk  ->  remap to 0 = Good, 1 = Bad
borrower_ledger["credit_verdict"] = borrower_ledger["credit_verdict"].map({1: 0, 2: 1})

print("Loaded borrower ledger:", borrower_ledger.shape)
print(borrower_ledger["credit_verdict"].value_counts())

# -----------------------------------------------------------------------------
# 2. Split features / target, then carve out a genuine hold-out test slice
# -----------------------------------------------------------------------------
risk_features_X = borrower_ledger.drop(columns=["credit_verdict"])
risk_verdict_y = borrower_ledger["credit_verdict"]

categorical_cols = [c for c in risk_features_X.columns if not pd.api.types.is_numeric_dtype(risk_features_X[c])]
numeric_cols = [c for c in risk_features_X.columns if c not in categorical_cols]

training_pool_X, holdout_pool_X, training_pool_y, holdout_pool_y = train_test_split(
    risk_features_X, risk_verdict_y, test_size=0.2, random_state=RANDOM_SEED, stratify=risk_verdict_y
)

# Persist the untouched hold-out slice (raw, human-readable feature values) as
# the official test_data.csv required by the assignment. This is the file the
# Streamlit app will let evaluators upload / use by default.
holdout_export = holdout_pool_X.copy()
holdout_export["credit_verdict"] = holdout_pool_y.values
holdout_export.to_csv("../test_data.csv", index=False)
print("Saved test_data.csv with", holdout_export.shape[0], "rows")

# -----------------------------------------------------------------------------
# 3. Build the shared preprocessing alchemist (one-hot + scaling)
# -----------------------------------------------------------------------------
feature_alchemist = ColumnTransformer(
    transformers=[
        ("categorical_encoder", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("numeric_scaler", StandardScaler(), numeric_cols),
    ]
)

# -----------------------------------------------------------------------------
# 4. Assemble the model arsenal - 5 classifiers required by the assignment
# -----------------------------------------------------------------------------
model_arsenal = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=RANDOM_SEED),
    "K-Nearest Neighbor": KNeighborsClassifier(n_neighbors=11),
    "Naive Bayes": GaussianNB(),
    "Random Forest (Ensemble)": RandomForestClassifier(
        n_estimators=300, max_depth=8, random_state=RANDOM_SEED
    ),
}

scoreboard_rows = []

for model_label, raw_estimator in model_arsenal.items():
    guarded_pipeline = Pipeline(steps=[
        ("feature_alchemist", feature_alchemist),
        ("estimator", raw_estimator),
    ])
    guarded_pipeline.fit(training_pool_X, training_pool_y)

    predicted_labels = guarded_pipeline.predict(holdout_pool_X)
    predicted_proba = guarded_pipeline.predict_proba(holdout_pool_X)[:, 1]

    scoreboard_rows.append({
        "ML Model Name": model_label,
        "Accuracy": round(accuracy_score(holdout_pool_y, predicted_labels), 4),
        "AUC": round(roc_auc_score(holdout_pool_y, predicted_proba), 4),
        "Precision": round(precision_score(holdout_pool_y, predicted_labels), 4),
        "Recall": round(recall_score(holdout_pool_y, predicted_labels), 4),
        "F1": round(f1_score(holdout_pool_y, predicted_labels), 4),
        "MCC": round(matthews_corrcoef(holdout_pool_y, predicted_labels), 4),
    })

    # Save each trained pipeline (preprocessing + model bundled together) so
    # the Streamlit app can load any model independently.
    safe_filename = model_label.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(guarded_pipeline, f"{safe_filename}.joblib")
    print(f"Saved model/{safe_filename}.joblib")

scoreboard_df = pd.DataFrame(scoreboard_rows)
scoreboard_df.to_csv("model_comparison_scoreboard.csv", index=False)
print("\n=== Final Comparison Scoreboard ===")
print(scoreboard_df.to_string(index=False))
