# Customer Churn Prediction & Retention Dashboard

**Live demo:**  http://localhost:8501

## Business question
Which telecom customers are most likely to leave, and which retention
campaign is worth running?

## Key results
- Targeting the **top 20% highest-risk customers** (281 of 1,409 in the test
  set) captures **189 of 374 churners (~50%)**, about 2.5x better than
  contacting customers at random.
- Under the assumptions below (25% offer success, $20 per offer,
  12 months of retained revenue), the campaign yields an estimated
  **net benefit of ~$37.9K** on the test set.
- Highest-risk segment: **month-to-month contracts, short tenure
  (first months), fiber optic internet, higher monthly charges**.

**Recommendation:** offer month-to-month customers in their first year a
discounted annual contract.

## Data
IBM Telco Customer Churn dataset, 7,043 customers and 21 features.
Churn rate is 26.5%, so the classes are imbalanced.

## Approach
1. Cleaned `TotalCharges` (11 blank values for new customers).
2. EDA on contract, tenure, payment method, and charges.
3. Preprocessing and modeling in a scikit-learn pipeline, with a stratified
   80/20 split.
4. Compared Logistic Regression, Random Forest and XGBoost on precision,
   recall, F1 and ROC-AUC (accuracy is misleading: predicting "no churn"
   for everyone scores ~74%).
5. Explained predictions with SHAP / feature contributions.
6. Built a Streamlit dashboard with filters, a top-50 at-risk table and a
   campaign impact calculator.

## Model comparison
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.504 | 0.783 | 0.614 | 0.842 |
| Random Forest | 0.529 | 0.770 | 0.627 | 0.842 |
| XGBoost | 0.526 | 0.781 | 0.629 | 0.839 |

All three models perform almost the same (ROC-AUC 0.839 to 0.842), so the choice between them is not driven by accuracy. Logistic Regression, the simplest and most interpretable model, matches the tree-based models on this dataset.

**Chosen model: XGBoost.** It has the best F1 (0.629) while keeping recall near the top (0.781), and it is the model behind the dashboard's risk scores. Logistic Regression is a reasonable alternative if interpretability matters more than the small F1 gain.

**Decision threshold: 0.5 (default).** The dashboard ranks customers by risk score and lets the user choose how many to target, so the campaign size is set by the slider rather than a fixed cutoff. A lower threshold would catch more churners at the cost of more false alarms, which is acceptable when a retention offer is cheap compared with the revenue lost from a churned customer.
is low compared with the revenue lost from a churned customer.

## Dashboard
![Dashboard overview](dashboard/screenshot_1.png)


Run locally:
```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

## Limitations
- Single dataset with no time dimension, so there is no out-of-time validation.
- Scores come from a class-weighted model and are **risk scores, not
  calibrated probabilities**.
- Drivers show association with the model's predictions, not causation.
- Campaign figures depend on assumed success rate, offer cost and retention
  period, and are computed on the test set only.

## Repo structure
```
telco-churn/
├── data/raw/
├── notebooks/
├── outputs/predictions.csv
├── dashboard/app.py
├── train_export.py
├── requirements.txt
└── README.md
```

## Repo structure (diagram)

```mermaid
flowchart TD
    R[telco-churn]
    R --> D[data/raw]
    R --> O[outputs]
    R --> DB[dashboard]
    R --> S1[train_export.py]
    R --> S2[compare_models.py]
    R --> M[model_table.md]
    R --> RQ[requirements.txt]
    R --> RM[README.md]
    D --> D1[Telco-Customer-Churn.csv]
    O --> O1[predictions.csv]
    DB --> DB1[app.py]
    DB --> DB2[screenshot_1.png]
```

## Pipeline

```mermaid
flowchart LR
    A[Telco-Customer-Churn.csv] --> B[Clean and preprocess]
    B --> C[Train XGBoost]
    C --> D[Risk scores and top drivers]
    D --> E[outputs/predictions.csv]
    E --> F[Streamlit dashboard]
    F --> G[Retention campaign impact]
```
