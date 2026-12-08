import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

raw = pd.read_csv("data/raw/Telco-Customer-Churn.csv")
raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce").fillna(0)
raw["Churn"] = (raw["Churn"] == "Yes").astype(int)

ids = raw["customerID"]
df = raw.drop(columns=["customerID"])
X, y = df.drop(columns="Churn"), df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X.columns if c not in num_cols]

prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])

neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
model = Pipeline([
    ("prep", prep),
    ("clf", XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        scale_pos_weight=neg / pos, eval_metric="logloss", random_state=42,
    )),
])
model.fit(X_train, y_train)

proba = model.predict_proba(X_test)[:, 1]
print("ROC-AUC:", round(roc_auc_score(y_test, proba), 3))

# Top churn driver per customer, using XGBoost's built-in SHAP-style contributions
X_t = model.named_steps["prep"].transform(X_test)
names = [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]
booster = model.named_steps["clf"].get_booster()
contribs = booster.predict(xgb.DMatrix(X_t), pred_contribs=True)[:, :-1]
top_driver = [names[i] for i in np.abs(contribs).argmax(axis=1)]

out = X_test.copy()
out.insert(0, "customerID", ids.loc[X_test.index].values)
out["actual_churn"] = y_test.values
out["churn_probability"] = proba.round(4)
out["risk_tier"] = pd.cut(
    proba, bins=[-0.01, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"]
).astype(str)
out["top_driver"] = top_driver

out.to_csv("outputs/predictions.csv", index=False)
print("Saved outputs/predictions.csv", out.shape)
