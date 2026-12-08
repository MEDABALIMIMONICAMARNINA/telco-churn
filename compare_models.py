import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

raw = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0)
raw["Churn"] = (raw["Churn"] == "Yes").astype(int)
df = raw.drop(columns=["customerID"])
X, y = df.drop(columns="Churn"), df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]
prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8,
        class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=neg / pos, eval_metric="logloss", random_state=42),
}

lines = ["| Model | Precision | Recall | F1 | ROC-AUC |",
         "|---|---|---|---|---|"]
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)]).fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    pred = (p >= 0.5).astype(int)
    lines.append(f"| {name} | {precision_score(y_test, pred):.3f} | "
                 f"{recall_score(y_test, pred):.3f} | {f1_score(y_test, pred):.3f} | "
                 f"{roc_auc_score(y_test, p):.3f} |")

table = "\n".join(lines)
print(table)
open("model_table.md", "w").write(table + "\n")
