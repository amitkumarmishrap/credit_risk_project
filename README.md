# CreditPulse — Borrower Credit Risk Classification

**Course:** Machine Learning - (S2-25_AIMLCZG565) — Assignment 2
**Author:** Amit

---

## a. Problem Statement

Banks and lending institutions need to decide, at the time of loan application,
whether an applicant is likely to be a **good** credit risk (loan repaid) or a
**bad** credit risk (loan defaulted). This project builds and compares five
supervised classification models that predict an applicant's credit risk
category from their financial and demographic profile, and exposes them
through an interactive Streamlit dashboard for evaluation. This is a **binary
classification** problem: `0 = Good risk`, `1 = Bad risk`.

## b. Dataset Description

- **Name:** Statlog (German Credit Data)
- **Source:** UCI Machine Learning Repository —
  https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data
  (raw CSV mirror used for programmatic loading:
  `https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv`)
- **Instances:** 1,000 loan applicants
- **Features:** 20 attributes (13 categorical, 7 numeric), e.g. checking
  account status, credit history, loan purpose, credit amount, savings
  balance, employment duration, installment rate, personal status, property,
  age, housing type, job type, and more.
- **Target:** `credit_verdict` — `0 = Good` (700 applicants), `1 = Bad`
  (300 applicants)
- **Split used:** 80% train (800 rows) / 20% untouched hold-out test set
  (200 rows), stratified on the target. The hold-out slice is exported as
  `test_data.csv` and is what the Streamlit app evaluates by default.

## c. GitHub Repository Link

> https://github.com/amitkumarmishrap/credit_risk_project

## d. Models Used

All 5 models below are trained on the **same** preprocessed dataset (one-hot
encoding for categorical attributes, standardization for numeric attributes,
identical 80/20 stratified split, `random_state = 42`) and evaluated on the
same 200-row hold-out test set.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.780 | 0.804 | 0.667 | 0.533 | 0.593 | 0.450 |
| Decision Tree | 0.610 | 0.646 | 0.388 | 0.517 | 0.443 | 0.156 |
| kNN | 0.735 | 0.741 | 0.600 | 0.350 | 0.442 | 0.302 |
| Naive Bayes | 0.695 | 0.741 | 0.494 | 0.650 | 0.561 | 0.342 |
| Random Forest (Ensemble) | 0.770 | 0.802 | 0.733 | 0.367 | 0.489 | 0.397 |

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strongest all-round performer — highest AUC (0.804) and best F1 (0.593). A linear decision boundary over the one-hot/scaled features generalizes well on this dataset, and it balances precision and recall better than any other model. |
| Decision Tree | Weakest model overall (Accuracy 0.61, MCC 0.156). A single tree at `max_depth=6` overfits noisy categorical splits on this relatively small (800-row) training set, hurting generalization — bagging/ensembling clearly helps (see Random Forest below). |
| kNN | Decent accuracy (0.735) but the lowest recall (0.35) — with `k=11`, the majority "Good" class dominates local neighborhoods, so the model is conservative about flagging "Bad" risk applicants. Sensitive to the curse of dimensionality after one-hot encoding expands ~20 raw features into ~60 columns. |
| Naive Bayes | Best recall (0.65) of all models — good at catching actual "Bad" risk cases — but at the cost of precision (0.494), producing more false alarms. The (unrealistic) feature-independence assumption still works reasonably well here. |
| Random Forest (Ensemble) | Highest precision (0.733) and second-highest AUC (0.802), showing ensembling substantially fixes the single Decision Tree's overfitting problem. However, recall (0.367) is low — the ensemble is conservative, only predicting "Bad" when very confident. |
| **Overall Winner for this dataset** | **Logistic Regression** — it has the best AUC (0.804) and the best F1 score (0.593), the most balanced trade-off between correctly identifying risky borrowers (recall) and not over-flagging safe ones (precision). Random Forest is a close second and is preferable if minimizing false positives (approving genuinely bad-risk loans) matters more than recall. |

> **Note:** `AUC` and MCC scores are computed via `predict_proba` (or decision
> function fallback) against the ground-truth `credit_verdict` column, using
> `sklearn.metrics.roc_auc_score`, `matthews_corrcoef`, etc. Exact numbers
> will differ slightly if you retrain (different random splits/seeds) — the
> code in `model/train_models.py` / `model/train_models.ipynb` is the source
> of truth and regenerates `model/model_comparison_scoreboard.csv`.

---

## Repository Structure

```
project-folder/
│-- app.py                     # Streamlit app (entry point)
│-- requirements.txt
│-- README.md
│-- test_data.csv              # 20% stratified hold-out test set (with true labels)
│-- model/
│   │-- train_models.py        # Training/evaluation script (.py version)
│   │-- train_models.ipynb     # Same pipeline, notebook version (executed, with outputs)
│   │-- german_raw.csv         # Raw source data (UCI German Credit, unmodified)
│   │-- model_comparison_scoreboard.csv
│   │-- logistic_regression.joblib
│   │-- decision_tree.joblib
│   │-- k-nearest_neighbor.joblib
│   │-- naive_bayes.joblib
│   │-- random_forest_ensemble.joblib
```

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit App Features

- **Dataset upload (CSV):** upload your own test CSV (same schema as
  `test_data.csv`, including the true `credit_verdict` column) via the
  sidebar, or let the app fall back to the bundled hold-out `test_data.csv`.
- **Model selection dropdown:** switch between all 5 trained models.
- **Evaluation metrics display:** Accuracy, AUC, Precision, Recall, F1, MCC
  shown live for the selected model on the loaded test data.
- **Confusion matrix + classification report:** visual heatmap and full
  per-class `sklearn` classification report.
- **Cross-model comparison table:** the training-time scoreboard for all 5
  models shown together at the bottom of the page.

## Deployment (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Go to https://streamlit.io/cloud and sign in with GitHub.
3. Click **New app**, select the repository/branch, and set the main file to
   `app.py`.
4. Click **Deploy**.
