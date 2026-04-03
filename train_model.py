"""
train_model.py — Loan Default Prediction
Loads real CSV datasets (credit_risk_dataset.csv + Default_Fin.csv),
maps columns to API schema, trains 4 models with SMOTE,
selects the best by ROC-AUC, saves model.pkl and metrics.json.
"""
import json
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score,
                             f1_score, roc_auc_score)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ──────────────────────────────────────────────
#  1. Load & Map credit_risk_dataset.csv
# ──────────────────────────────────────────────
GRADE_TO_SCORE = {"A": 820, "B": 720, "C": 620, "D": 520, "E": 420, "F": 320, "G": 300}
INTENT_MAP     = {
    "EDUCATION": "education", "MEDICAL": "personal", "VENTURE": "business",
    "PERSONAL": "personal", "DEBTCONSOLIDATION": "personal", "HOMEIMPROVEMENT": "home"
}
OWN_TO_EMP = {
    "RENT": "Employed", "OWN": "Self-Employed",
    "MORTGAGE": "Employed", "OTHER": "Unemployed"
}
HIST_LEN_TO_TERM = {
    range(0, 3): 12, range(3, 6): 24, range(6, 10): 36,
    range(10, 15): 48
}

def hist_to_term(v):
    if v < 3:  return 12
    if v < 6:  return 24
    if v < 10: return 36
    if v < 15: return 48
    return 60

print("📦 Loading credit_risk_dataset.csv …")
raw = pd.read_csv("credit_risk_dataset.csv")
print(f"   Shape: {raw.shape}  |  default rate: {raw['loan_status'].mean():.2%}")

# Remove outliers (age > 100, emp_length > 60)
raw = raw[(raw["person_age"] <= 80) & (raw["person_emp_length"] <= 45)]

df = pd.DataFrame({
    "age":               raw["person_age"],
    "employment_status": raw["person_home_ownership"].map(OWN_TO_EMP).fillna("Employed"),
    "years_experience":  raw["person_emp_length"].clip(0, 45),
    "income":            raw["person_income"],
    "loan_amount":       raw["loan_amnt"],
    "existing_debts":    (raw["loan_percent_income"] * raw["person_income"]).clip(lower=0),
    "credit_score":      raw["loan_grade"].map(GRADE_TO_SCORE).fillna(550).astype(int),
    "loan_term":         raw["cb_person_cred_hist_length"].apply(hist_to_term),
    "interest_rate":     raw["loan_int_rate"].clip(1, 36),
    "loan_purpose":      raw["loan_intent"].str.upper().map(INTENT_MAP).fillna("personal"),
    "default":           raw["loan_status"],
})

print(f"   After cleaning: {df.shape}  |  default rate: {df['default'].mean():.2%}")

# ──────────────────────────────────────────────
#  2. Define Features
# ──────────────────────────────────────────────
NUMERIC_FEATURES = [
    "age", "years_experience", "income", "loan_amount",
    "existing_debts", "credit_score", "loan_term", "interest_rate"
]
CATEGORICAL_FEATURES = ["employment_status", "loan_purpose"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "default"

X = df[ALL_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}")

# ──────────────────────────────────────────────
#  3. Preprocessor
# ──────────────────────────────────────────────
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler",  StandardScaler()),
])
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe",     OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", numeric_transformer,     NUMERIC_FEATURES),
    ("cat", categorical_transformer, CATEGORICAL_FEATURES),
])

# ──────────────────────────────────────────────
#  4. Train Models
# ──────────────────────────────────────────────
models = {
    "Logistic Regression": ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote",        SMOTE(random_state=42)),
        ("clf",          LogisticRegression(max_iter=1000, random_state=42)),
    ]),
    "Decision Tree": ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote",        SMOTE(random_state=42)),
        ("clf",          DecisionTreeClassifier(max_depth=6, random_state=42)),
    ]),
    "Random Forest": ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote",        SMOTE(random_state=42)),
        ("clf",          RandomForestClassifier(n_estimators=200,
                                                class_weight="balanced",
                                                random_state=42, n_jobs=-1)),
    ]),
    "XGBoost": ImbPipeline([
        ("preprocessor", preprocessor),
        ("smote",        SMOTE(random_state=42)),
        ("clf",          XGBClassifier(n_estimators=200, learning_rate=0.05,
                                       max_depth=5, use_label_encoder=False,
                                       eval_metric="logloss",
                                       scale_pos_weight=4,
                                       random_state=42)),
    ]),
}

results   = {}
best_name  = None
best_score = 0.0
best_model = None

for name, pipe in models.items():
    print(f"\n🤖 Training: {name} …")
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, y_proba), 4),
    }
    results[name] = metrics
    print(f"   {metrics}")

    if metrics["roc_auc"] > best_score:
        best_score = metrics["roc_auc"]
        best_name  = name
        best_model = pipe

print(f"\n✅ Best model: {best_name} (ROC-AUC = {best_score:.4f})")

# ──────────────────────────────────────────────
#  5. Save Artefacts
# ──────────────────────────────────────────────
output = {
    "best_model":   best_name,
    "best_roc_auc": best_score,
    "dataset":      "credit_risk_dataset.csv",
    "dataset_rows": int(df.shape[0]),
    "default_rate": round(float(df[TARGET].mean()), 4),
    "models":       results,
}
with open("metrics.json", "w") as f:
    json.dump(output, f, indent=2)

joblib.dump(best_model, "model.pkl")
print("✅ Saved model.pkl and metrics.json")
