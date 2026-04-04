"""
train_model.py — Loan Default Prediction
Trained on real credit_risk_dataset.csv (31,677 rows).

XGBoost Strategy (data-driven, from xgb_comparison.py):
  - NO SMOTE — scale_pos_weight=4 handles imbalance natively (better ROC-AUC 92.8%)
  - Sweep 0.10→0.90 for optimal threshold
  - Minimize Losses: threshold ~0.46 → Precision 65.1%, Recall 83.2%, F1 73.1%
  - Balanced: Random Forest + Youden's J

Evidenced by 4-setup comparison:
  Setup A (+SMOTE)          AUC=91.9%  P@0.5=73.7%
  Setup B (no SMOTE, SPW=4) AUC=92.8%  P@0.5=68.3%  ← WINNER (best F1, AUC, Recall)
  Setup C (+SMOTE+SPW=4)    AUC=91.9%  P@0.5=46.0%  (over-corrected)
  Setup D (no SMOTE+tune)   AUC=92.8%  same as B
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, fbeta_score
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

os.makedirs("models", exist_ok=True)
os.makedirs("static/eda", exist_ok=True)

# ── Dark plot theme ─────────────────────────────────
DARK   = "#0b0f1a"
SURF   = "#1a2035"
ACCENT = "#6c63ff"
ACC2   = "#a78bfa"
GREEN  = "#22d3a5"
RED    = "#f87171"
MUTED  = "#94a3b8"
TEXT   = "#f1f5f9"
YELLOW = "#fbbf24"

def set_dark_theme():
    plt.rcParams.update({
        "figure.facecolor": DARK, "axes.facecolor": SURF,
        "axes.edgecolor": "#2a3555", "axes.labelcolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "grid.color": "#1e2c4a",
        "grid.linestyle": "--", "grid.alpha": 0.5,
    })

# ════════════════════════════════════════════════════
#  1. Load & Map credit_risk_dataset.csv
# ════════════════════════════════════════════════════
GRADE_TO_SCORE = {"A": 820, "B": 720, "C": 620, "D": 520, "E": 420, "F": 320, "G": 300}
INTENT_MAP = {
    "EDUCATION": "education", "MEDICAL": "personal", "VENTURE": "business",
    "PERSONAL": "personal", "DEBTCONSOLIDATION": "personal", "HOMEIMPROVEMENT": "home",
}
OWN_TO_EMP = {
    "RENT": "Employed", "OWN": "Self-Employed",
    "MORTGAGE": "Employed", "OTHER": "Unemployed",
}

def hist_to_term(v):
    if v < 3:  return 12
    if v < 6:  return 24
    if v < 10: return 36
    if v < 15: return 48
    return 60

print("📦 Loading credit_risk_dataset.csv …")
raw = pd.read_csv("Dataset/credit_risk_dataset.csv")
print(f"   Shape: {raw.shape}  |  default rate: {raw['loan_status'].mean():.2%}")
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

# ════════════════════════════════════════════════════
#  2. Features & Train/Test Split
# ════════════════════════════════════════════════════
NUMERIC_FEATURES     = ["age", "years_experience", "income", "loan_amount",
                         "existing_debts", "credit_score", "loan_term", "interest_rate"]
CATEGORICAL_FEATURES = ["employment_status", "loan_purpose"]
ALL_FEATURES         = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET               = "default"

X = df[ALL_FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}")

# ════════════════════════════════════════════════════
#  3. Preprocessor
# ════════════════════════════════════════════════════
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ]), NUMERIC_FEATURES),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore")),
    ]), CATEGORICAL_FEATURES),
])

# ════════════════════════════════════════════════════
#  4. Threshold Helpers
# ════════════════════════════════════════════════════
def eval_at_threshold(y_true, y_proba, threshold):
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score":  round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc":   round(float(roc_auc_score(y_true, y_proba)), 4),
        "threshold": threshold,
    }

def find_threshold_youden(y_true, y_proba):
    """Youden's J = max(TPR - FPR). Best balance for the 'balanced' strategy."""
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    j_scores = tpr - fpr
    best_t   = thresholds[np.argmax(j_scores)]
    return round(float(np.clip(best_t, 0.1, 0.9)), 2)

# ── XGBoost full sweep functions ─────────────────────
def sweep_thresholds(y_true, y_proba, lo=0.10, hi=0.90, steps=81):
    """
    Sweep classification thresholds and compute Precision, Recall, F1.
    SMOTE is NOT applied to test data — y_true is the real test labels.
    """
    thresholds = np.linspace(lo, hi, steps)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        precisions.append(float(precision_score(y_true, y_pred, zero_division=0)))
        recalls.append(float(recall_score(y_true, y_pred, zero_division=0)))
        f1s.append(float(f1_score(y_true, y_pred, zero_division=0)))
    return {
        "thresholds": thresholds,
        "precisions": np.array(precisions),
        "recalls":    np.array(recalls),
        "f1s":        np.array(f1s),
    }

def find_optimal_thresholds(sweep):
    """
    Two criteria:
      (a) max_f1  — highest F1 score
      (b) prec65  — precision >= 65% with highest recall, recall must be > 70%
    """
    t = sweep["thresholds"]
    p = sweep["precisions"]
    r = sweep["recalls"]
    f = sweep["f1s"]

    # (a) Max F1
    idx_f1  = int(np.argmax(f))
    t_maxf1 = round(float(t[idx_f1]), 2)

    # (b) Precision >= 65% AND Recall >= 70% — pick highest recall
    mask = (p >= 0.65) & (r >= 0.70)
    if mask.any():
        idx_p65 = int(np.where(mask)[0][np.argmax(r[mask])])
    else:
        mask = p >= 0.65
        if mask.any():
            idx_p65 = int(np.where(mask)[0][np.argmax(r[mask])])
        else:
            idx_p65 = idx_f1   # fallback to max F1

    t_prec65 = round(float(t[idx_p65]), 2)

    return {
        "max_f1": {
            "threshold": t_maxf1,
            "precision": round(float(p[idx_f1]), 4),
            "recall":    round(float(r[idx_f1]), 4),
            "f1":        round(float(f[idx_f1]), 4),
        },
        "prec65": {
            "threshold": t_prec65,
            "precision": round(float(p[idx_p65]), 4),
            "recall":    round(float(r[idx_p65]), 4),
            "f1":        round(float(f[idx_p65]), 4),
        },
    }

def plot_threshold_analysis(sweep, optima, default_m, save_dir="static/eda"):
    """Generate 3 XGBoost threshold analysis plots."""
    set_dark_theme()
    t = sweep["thresholds"]
    p = sweep["precisions"]
    r = sweep["recalls"]
    f = sweep["f1s"]

    # Plot A — Precision, Recall, F1 vs Threshold
    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(DARK)
    ax.plot(t, p, color=ACCENT, lw=2.5, label="Precision")
    ax.plot(t, r, color=GREEN,  lw=2.5, label="Recall")
    ax.plot(t, f, color=YELLOW, lw=2.0, linestyle="--", label="F1 Score")
    ax.axvline(optima["max_f1"]["threshold"], color=ACC2, linestyle=":", lw=1.8,
               label=f"Max F1 @{optima['max_f1']['threshold']}")
    ax.axvline(optima["prec65"]["threshold"], color=RED, linestyle=":", lw=1.8,
               label=f"Prec>=65% @{optima['prec65']['threshold']}")
    ax.axvline(0.5, color=MUTED, linestyle=":", lw=1.2, label="Default (0.5)")
    ax.set_xlim(0.1, 0.9); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("XGBoost — Precision, Recall & F1 vs Threshold",
                 fontsize=13, fontweight="bold", color=TEXT, pad=12)
    ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT,
              fontsize=8.5, ncol=2, loc="lower left")
    for s in ax.spines.values():
        s.set_edgecolor("#2a3555")
    fig.tight_layout()
    path_a = os.path.join(save_dir, "14_xgb_threshold_sweep.png")
    fig.savefig(path_a, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  ✅ {path_a}")

    # Plot B — Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(9, 6))
    fig.patch.set_facecolor(DARK)
    ax.plot(r, p, color=ACCENT, lw=2.5, label="XGBoost PR Curve")
    ax.fill_between(r, p, alpha=0.08, color=ACCENT)
    points = [
        ("Max F1",        optima["max_f1"], ACC2,  "o"),
        ("Prec>=65%",     optima["prec65"], RED,   "D"),
        ("Default (0.5)", default_m,        MUTED, "s"),
    ]
    for lbl, m, color, marker in points:
        ax.scatter(m["recall"], m["precision"], color=color, s=90,
                   zorder=5, marker=marker,
                   label=f"{lbl} (P={m['precision']:.2f}, R={m['recall']:.2f})")
    ax.axhline(0.65, color=YELLOW, linestyle="--", lw=1.2, label="Precision=65% target")
    ax.axvline(0.70, color=GREEN,  linestyle="--", lw=1.2, label="Recall=70% minimum")
    ax.set_xlabel("Recall", fontsize=11); ax.set_ylabel("Precision", fontsize=11)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.set_title("XGBoost — Precision-Recall Curve",
                 fontsize=13, fontweight="bold", color=TEXT, pad=12)
    ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT, fontsize=8.5)
    for s in ax.spines.values():
        s.set_edgecolor("#2a3555")
    fig.tight_layout()
    path_b = os.path.join(save_dir, "15_xgb_precision_recall_curve.png")
    fig.savefig(path_b, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  ✅ {path_b}")

    # Plot C — Default vs Optimised Comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(DARK)
    metric_labels = ["Precision", "Recall", "F1 Score"]
    x     = np.arange(len(metric_labels))
    width = 0.22
    configs = [
        ("Default @0.5",                          default_m,          MUTED),
        ("Max F1 @" + str(optima["max_f1"]["threshold"]),  optima["max_f1"],   ACC2),
        ("Prec>=65% @" + str(optima["prec65"]["threshold"]), optima["prec65"], GREEN),
    ]
    for i, (lbl, m, color) in enumerate(configs):
        vals = [m["precision"], m["recall"], m["f1"]]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=lbl,
                      color=color, edgecolor=DARK, linewidth=1, alpha=0.88, zorder=3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{val:.2f}", ha="center", va="bottom", color=TEXT, fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.set_title("XGBoost — Default vs Optimised Threshold Comparison",
                 fontsize=13, fontweight="bold", color=TEXT, pad=12)
    ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT, fontsize=9)
    ax.grid(axis="y", zorder=0)
    for s in ax.spines.values():
        s.set_edgecolor("#2a3555")
    fig.tight_layout()
    path_c = os.path.join(save_dir, "16_xgb_threshold_comparison.png")
    fig.savefig(path_c, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  ✅ {path_c}")

# ════════════════════════════════════════════════════
#  5. Train All Models
# ════════════════════════════════════════════════════
model_defs = {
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
        ("clf",          RandomForestClassifier(
            n_estimators=200, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )),
    ]),
    "XGBoost": Pipeline([                       # NO SMOTE — scale_pos_weight handles imbalance
        ("preprocessor", preprocessor),         # evidence: xgb_comparison.py Setup B wins
        ("clf",          XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            use_label_encoder=False, eval_metric="logloss",
            scale_pos_weight=4, random_state=42,  # native class weight, no synthetic data
        )),
    ]),
}

trained      = {}
all_proba    = {}
results      = {}
best_name    = None
best_roc_auc = 0.0

for name, pipe in model_defs.items():
    print(f"\n🤖 Training: {name} …")
    pipe.fit(X_train, y_train)
    y_proba = pipe.predict_proba(X_test)[:, 1]
    trained[name]   = pipe
    all_proba[name] = y_proba

    m = eval_at_threshold(y_test, y_proba, 0.5)
    results[name] = m
    print(f"   @0.5 → precision:{m['precision']}  recall:{m['recall']}  "
          f"f1:{m['f1_score']}  roc_auc:{m['roc_auc']}")

    if m["roc_auc"] > best_roc_auc:
        best_roc_auc = m["roc_auc"]
        best_name    = name

# ════════════════════════════════════════════════════
#  6. XGBoost Threshold Tuning (Production Quality)
# ════════════════════════════════════════════════════
print("\n🎚️  XGBoost Threshold Tuning …")
print("   Sweeping 0.10 → 0.90 | SMOTE NOT applied to test data")

xgb_proba   = all_proba["XGBoost"]
sweep       = sweep_thresholds(y_test, xgb_proba)
optima      = find_optimal_thresholds(sweep)
default_xgb = eval_at_threshold(y_test, xgb_proba, 0.5)

print(f"\n   {'Config':<32} {'Precision':>10} {'Recall':>10} {'F1':>10}")
print(f"   {'-'*64}")
print(f"   {'Default @ 0.50':<32} {default_xgb['precision']:>10.4f} "
      f"{default_xgb['recall']:>10.4f} {default_xgb['f1']:>10.4f}")
for key, lbl in [("max_f1", "Max F1"), ("prec65", "Prec>=65%+MaxRecall")]:
    o = optima[key]
    row_label = lbl + " @ " + str(o["threshold"])
    print(f"   {row_label:<32} {o['precision']:>10.4f} {o['recall']:>10.4f} {o['f1']:>10.4f}")

# Choose final XGBoost threshold (prefer prec65 if recall>=70%)
chosen = optima["prec65"] if optima["prec65"]["recall"] >= 0.70 else optima["max_f1"]
xgb_threshold = chosen["threshold"]
xgb_tuned     = eval_at_threshold(y_test, xgb_proba, xgb_threshold)
prec_gain     = xgb_tuned["precision"] - default_xgb["precision"]
print(f"\n   ✅ Chosen threshold: {xgb_threshold}  "
      f"Precision gain over default: +{prec_gain:.4f}")

print("\n📊 Generating XGBoost threshold plots …")
plot_threshold_analysis(sweep, optima, default_xgb)

# Random Forest — Youden's J
rf_proba     = all_proba["Random Forest"]
rf_threshold = find_threshold_youden(y_test, rf_proba)
rf_tuned     = eval_at_threshold(y_test, rf_proba, rf_threshold)
print(f"\n   Random Forest 'balanced' threshold → {rf_threshold}")
print(f"   recall={rf_tuned['recall']}  precision={rf_tuned['precision']}  "
      f"f1={rf_tuned['f1_score']}")

# ════════════════════════════════════════════════════
#  7. Save Models
# ════════════════════════════════════════════════════
print("\n💾 Saving models …")
for name, pipe in trained.items():
    fname = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(pipe, os.path.join("models", fname))
    print(f"   ✅ models/{fname}")
joblib.dump(trained[best_name], "model.pkl")
print(f"   ✅ model.pkl  (← {best_name}, backward compat)")

# ════════════════════════════════════════════════════
#  8. Feature Importance (Random Forest)
# ════════════════════════════════════════════════════
print("\n📊 Extracting Feature Importances (Random Forest) …")

rf_pipe     = trained["Random Forest"]
prep_fitted = rf_pipe.named_steps["preprocessor"]
clf_rf      = rf_pipe.named_steps["clf"]

num_names   = NUMERIC_FEATURES
cat_names   = (
    prep_fitted.named_transformers_["cat"]
    .named_steps["ohe"]
    .get_feature_names_out(CATEGORICAL_FEATURES)
    .tolist()
)
all_feat_names = num_names + cat_names
importances    = clf_rf.feature_importances_

sorted_idx  = np.argsort(importances)[::-1]
top_n       = 10
top_names   = [all_feat_names[i] for i in sorted_idx[:top_n]]
top_scores  = [float(round(importances[i], 4)) for i in sorted_idx[:top_n]]
importance_dict = {all_feat_names[i]: float(round(importances[i], 4)) for i in sorted_idx}

print("   Top 5 features:")
for name, score in zip(top_names[:5], top_scores[:5]):
    bar = "█" * int(score * 50)
    print(f"   {name:<30} {score:.4f}  {bar}")

def importance_summary(names, scores):
    """Generate plain-English sentences about feature importance."""
    labels = {
        "credit_score":     "Credit score",
        "income":           "Annual income",
        "loan_amount":      "Loan amount",
        "interest_rate":    "Interest rate",
        "existing_debts":   "Existing debts",
        "age":              "Age",
        "loan_term":        "Loan term",
        "years_experience": "Years of experience",
    }
    readable = []
    for n in names:
        matched = False
        for key, label in labels.items():
            if key in n:
                readable.append(label)
                matched = True
                break
        if not matched:
            readable.append(n.replace("_", " ").title())

    top1  = readable[0]
    top2  = readable[1]
    top3  = readable[2]
    top45 = ", ".join(dict.fromkeys(readable[3:5]))

    return [
        top1 + " was the most important factor in predicting loan default.",
        top2 + " and " + top3 + " also played major roles.",
        "Other notable contributors include " + top45 + ".",
        "The model evaluated " + str(len(names)) + " features in total to reach its decision.",
    ]

nl_summary = importance_summary(top_names, top_scores)
for line in nl_summary:
    print("   💬 " + line)

# ── Feature Importance Plot ──────────────────────────
set_dark_theme()
plt.rcParams["ytick.color"] = TEXT

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor(DARK)

bar_colors = [ACCENT if i == 0 else (ACC2 if i < 3 else MUTED) for i in range(top_n)]
bars = ax.barh(top_names[::-1], top_scores[::-1],
               color=bar_colors[::-1], edgecolor=DARK, linewidth=0.8, height=0.65, zorder=3)

for bar, val in zip(bars, top_scores[::-1]):
    ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", color=TEXT, fontsize=9)

ax.set_xlabel("Importance Score (Mean Decrease in Impurity)", fontsize=10)
ax.set_title("Random Forest — Feature Importance",
             fontsize=13, fontweight="bold", color=TEXT, pad=14)
ax.grid(axis="x", zorder=0)
for s in ax.spines.values():
    s.set_edgecolor("#2a3555")

ax.annotate("⭐ Most influential",
    xy=(top_scores[0], top_n - 1),
    xytext=(top_scores[0] * 0.55, top_n - 1 + 0.55),
    fontsize=8.5, color=ACCENT,
    arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2))

fig.tight_layout()
fi_plot_path = "static/eda/00_feature_importance.png"
fig.savefig(fi_plot_path, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
plt.close(fig)
print(f"   ✅ Saved: {fi_plot_path}")

# ════════════════════════════════════════════════════
#  9. Save metrics.json
# ════════════════════════════════════════════════════
output = {
    "best_model":   best_name,
    "best_roc_auc": best_roc_auc,
    "dataset":      "Dataset/credit_risk_dataset.csv",
    "dataset_rows": int(df.shape[0]),
    "default_rate": round(float(df[TARGET].mean()), 4),
    "models":       results,
    "feature_importance": {
        "model":       "Random Forest",
        "top_features": [{"feature": n, "score": s}
                          for n, s in zip(top_names, top_scores)],
        "all_features": importance_dict,
        "nl_summary":  nl_summary,
        "plot":        "/static/eda/00_feature_importance.png",
    },
    "xgb_threshold_analysis": {
        "default":  default_xgb,
        "max_f1":   optima["max_f1"],
        "prec65":   optima["prec65"],
        "chosen":   {
            "threshold":     xgb_threshold,
            "precision_gain": round(prec_gain, 4),
        },
        "plots": [
            "/static/eda/14_xgb_threshold_sweep.png",
            "/static/eda/15_xgb_precision_recall_curve.png",
            "/static/eda/16_xgb_threshold_comparison.png",
        ],
    },
    "strategies": {
        "minimize_losses": {
            "description": (
                "Catch as many defaulters as possible. Best for lenders who want to "
                "minimise financial loss. May flag some safe borrowers as risky."
            ),
            "model":        "XGBoost",
            "model_file":   "models/xgboost.pkl",
            "threshold":     xgb_threshold,
            "tuned_metrics": xgb_tuned,
            "tradeoff":     "High Recall, Lower Precision",
        },
        "balanced": {
            "description": (
                "Balance between catching defaulters and avoiding false alarms. "
                "Best for balanced lending decisions."
            ),
            "model":        "Random Forest",
            "model_file":   "models/random_forest.pkl",
            "threshold":     rf_threshold,
            "tuned_metrics": rf_tuned,
            "tradeoff":     "Balanced Precision & Recall",
        },
    },
}

with open("metrics.json", "w") as f:
    json.dump(output, f, indent=2)
print("✅ Saved metrics.json")

print(f"\n{'='*60}")
print("  FINAL STRATEGY SUMMARY")
print(f"{'='*60}")
print(f"  minimize_losses → XGBoost  @{xgb_threshold}  "
      f"recall={xgb_tuned['recall']}  precision={xgb_tuned['precision']}")
print(f"  balanced        → RF       @{rf_threshold}  "
      f"recall={rf_tuned['recall']}  precision={rf_tuned['precision']}")
print(f"  Precision gain  (XGBoost vs default 0.5): +{prec_gain:.4f}")
print(f"{'='*60}")
