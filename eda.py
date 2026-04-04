"""
eda.py — Loan Default EDA on Real Datasets
Uses:
  - credit_risk_dataset.csv  (32,581 rows — primary, full feature set)
  - Default_Fin.csv          (10,000 rows — supplementary financial view)
Generates 13 dark-themed Matplotlib plots → static/eda/
Runs full preprocessing + baseline model training.
"""
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score
)

os.makedirs("static/eda", exist_ok=True)

# ── Dark Theme ───────────────────────────────────────
DARK   = "#0b0f1a"
SURF   = "#1a2035"
ACCENT = "#6c63ff"
ACC2   = "#a78bfa"
GREEN  = "#22d3a5"
RED    = "#f87171"
MUTED  = "#94a3b8"
TEXT   = "#f1f5f9"
PALETTE = [ACCENT, GREEN, RED, ACC2, "#fbbf24", "#34d399"]

plt.rcParams.update({
    "figure.facecolor": DARK, "axes.facecolor": SURF,
    "axes.edgecolor": "#2a3555", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": TEXT, "grid.color": "#1e2c4a",
    "grid.linestyle": "--", "grid.alpha": 0.5,
})

def save(fig, name):
    path = f"static/eda/{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=DARK, edgecolor="none")
    plt.close(fig)
    print(f"  ✅ {path}")

# ════════════════════════════════════════════════════
#  1. LOAD DATASETS
# ════════════════════════════════════════════════════
print("\n📦 Loading datasets …")

# ── Credit Risk Dataset ──────────────────────────────
GRADE_TO_SCORE = {"A": 820, "B": 720, "C": 620, "D": 520, "E": 420, "F": 320, "G": 300}
INTENT_MAP = {
    "EDUCATION": "education", "MEDICAL": "personal", "VENTURE": "business",
    "PERSONAL": "personal", "DEBTCONSOLIDATION": "personal", "HOMEIMPROVEMENT": "home"
}
OWN_TO_EMP = {
    "RENT": "Employed", "OWN": "Self-Employed",
    "MORTGAGE": "Employed", "OTHER": "Unemployed"
}

def hist_to_term(v):
    if v < 3:  return 12
    if v < 6:  return 24
    if v < 10: return 36
    if v < 15: return 48
    return 60

raw_cr = pd.read_csv("Dataset/credit_risk_dataset.csv")
raw_cr = raw_cr[(raw_cr["person_age"] <= 80) & (raw_cr["person_emp_length"] <= 45)]

cr = pd.DataFrame({
    "age":               raw_cr["person_age"],
    "employment_status": raw_cr["person_home_ownership"].map(OWN_TO_EMP).fillna("Employed"),
    "years_experience":  raw_cr["person_emp_length"].clip(0, 45),
    "income":            raw_cr["person_income"],
    "loan_amount":       raw_cr["loan_amnt"],
    "existing_debts":    (raw_cr["loan_percent_income"] * raw_cr["person_income"]).clip(lower=0),
    "credit_score":      raw_cr["loan_grade"].map(GRADE_TO_SCORE).fillna(550).astype(int),
    "loan_term":         raw_cr["cb_person_cred_hist_length"].apply(hist_to_term),
    "interest_rate":     raw_cr["loan_int_rate"].clip(1, 36),
    "loan_purpose":      raw_cr["loan_intent"].str.upper().map(INTENT_MAP).fillna("personal"),
    "loan_grade":        raw_cr["loan_grade"],
    "cb_default_on_file":raw_cr["cb_person_default_on_file"],
    "default":           raw_cr["loan_status"],
})
print(f"  Credit Risk: {cr.shape} | default rate: {cr['default'].mean():.2%}")

# ── Default_Fin Dataset ──────────────────────────────
fin = pd.read_csv("Dataset/Default_Fin.csv")
fin.rename(columns={"Defaulted?": "default", "Annual Salary": "income",
                     "Bank Balance": "bank_balance", "Employed": "is_employed"}, inplace=True)
fin["default"] = fin["default"].astype(int)
print(f"  Default_Fin: {fin.shape} | default rate: {fin['default'].mean():.2%}")

# ════════════════════════════════════════════════════
#  2. EDA PLOTS
# ════════════════════════════════════════════════════
print("\n🎨 Generating EDA plots …")
df = cr.copy()
TARGET = "default"

# ── Plot 01: Default Distribution (both datasets) ───
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.patch.set_facecolor(DARK)

for ax, (label, d), col in zip(
    axes[:2],
    [("Credit Risk\n(32K rows)", cr), ("Default_Fin\n(10K rows)", fin)],
    [ACCENT, GREEN]
):
    counts = d[TARGET].value_counts().sort_index()
    bars   = ax.bar(["Safe (0)", "Default (1)"], counts.values,
                    color=[GREEN, RED], edgecolor=DARK, linewidth=1.5, width=0.5, zorder=3)
    ax.set_title(f"{label}", fontsize=12, fontweight="bold", color=TEXT)
    ax.set_ylabel("Count", color=MUTED)
    ax.grid(axis="y", zorder=0)
    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f"{v:,}\n({v/len(d)*100:.1f}%)", ha="center", va="bottom", color=TEXT, fontsize=9)
    for s in ax.spines.values(): s.set_edgecolor("#2a3555")

# Pie for Credit Risk
counts_cr = cr[TARGET].value_counts().sort_index()
axes[2].pie(counts_cr, labels=["Safe", "Default"], colors=[GREEN, RED],
            autopct="%1.1f%%", startangle=140, wedgeprops={"edgecolor": DARK, "linewidth": 2},
            textprops={"color": TEXT, "fontsize": 11})
axes[2].set_title("Credit Risk Default Rate", fontsize=12, fontweight="bold", color=TEXT)

fig.suptitle("Default Distribution — Both Datasets", fontsize=14, fontweight="bold", color=ACC2)
fig.tight_layout()
save(fig, "01_default_distribution")

# ── Plot 02: Loan Grade vs Default Rate ─────────────
fig, ax = plt.subplots(figsize=(10, 5))
grade_rate = (cr.groupby("loan_grade")["default"].mean().reset_index()
               .sort_values("loan_grade"))
colors_g   = [RED if r > cr["default"].mean() * 1.2 else GREEN for r in grade_rate["default"]]
bars = ax.bar(grade_rate["loan_grade"], grade_rate["default"] * 100,
              color=colors_g, edgecolor=DARK, linewidth=1.2, width=0.55, zorder=3)
ax.axhline(cr["default"].mean() * 100, color=ACC2, linestyle="--", lw=1.5,
           label=f"Avg: {cr['default'].mean()*100:.1f}%")
ax.set_xlabel("Loan Grade (A=Best → G=Worst)", fontsize=11)
ax.set_ylabel("Default Rate (%)", fontsize=11)
ax.set_title("Default Rate by Loan Grade", fontsize=13, fontweight="bold", color=TEXT, pad=12)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for bar, v in zip(bars, grade_rate["default"]):
    ax.text(bar.get_x() + bar.get_width()/2, v*100 + 0.3,
            f"{v*100:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=9)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
ax.grid(axis="y", zorder=0)
fig.tight_layout()
save(fig, "02_loan_grade_default_rate")

# ── Plot 03: Credit Score Distribution ─────────────
fig, ax = plt.subplots(figsize=(11, 5))
safe_cs = cr.loc[cr[TARGET] == 0, "credit_score"]
risk_cs = cr.loc[cr[TARGET] == 1, "credit_score"]
ax.hist(safe_cs, bins=7, color=GREEN, alpha=0.75, label="Safe",   edgecolor=DARK, lw=0.5, density=True)
ax.hist(risk_cs, bins=7, color=RED,   alpha=0.75, label="Default", edgecolor=DARK, lw=0.5, density=True)
ax.axvline(safe_cs.median(), color=GREEN, linestyle="--", lw=1.5, label=f"Safe median: {safe_cs.median():.0f}")
ax.axvline(risk_cs.median(), color=RED,   linestyle="--", lw=1.5, label=f"Default median: {risk_cs.median():.0f}")
ax.set_xlabel("Credit Score (Grade-derived)")
ax.set_title("Credit Score Distribution — Safe vs Default", fontsize=13, fontweight="bold", color=TEXT)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
fig.tight_layout()
save(fig, "03_credit_score_distribution")

# ── Plot 04: Income & Loan Amount ──────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
cap_i = cr["income"].quantile(0.99)
cr_c  = cr[cr["income"] <= cap_i]

for ax, col, xlabel, div in [
    (axes[0], "income",      "Annual Income ($)", 1_000),
    (axes[1], "loan_amount", "Loan Amount ($)",   1_000),
]:
    ax.hist(cr_c.loc[cr_c[TARGET] == 0, col] / div, bins=35, color=GREEN, alpha=0.75,
            label="Safe",   edgecolor=DARK, lw=0.4, density=True)
    ax.hist(cr_c.loc[cr_c[TARGET] == 1, col] / div, bins=35, color=RED,   alpha=0.75,
            label="Default", edgecolor=DARK, lw=0.4, density=True)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT, fontsize=9)
    for s in ax.spines.values(): s.set_edgecolor("#2a3555")

axes[0].set_title("Income Distribution", fontsize=12, fontweight="bold", color=TEXT)
axes[1].set_title("Loan Amount Distribution", fontsize=12, fontweight="bold", color=TEXT)
fig.suptitle("Income & Loan Amount — Safe vs Default", fontsize=14, fontweight="bold", color=ACC2)
fig.tight_layout()
save(fig, "04_income_loan_distribution")

# ── Plot 05: Correlation Heatmap ────────────────────
NUMERIC = ["age", "years_experience", "income", "loan_amount",
           "existing_debts", "credit_score", "loan_term", "interest_rate", "default"]
fig, ax = plt.subplots(figsize=(11, 8))
corr = cr[NUMERIC].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(260, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap=cmap, center=0,
            linewidths=0.4, linecolor=DARK, ax=ax,
            annot_kws={"size": 9, "color": TEXT},
            cbar_kws={"shrink": 0.75})
ax.set_title("Feature Correlation Heatmap — Credit Risk Dataset",
             fontsize=13, fontweight="bold", color=TEXT, pad=16)
ax.tick_params(colors=MUTED, labelsize=9)
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(colors=MUTED, labelsize=8)
fig.tight_layout()
save(fig, "05_correlation_heatmap")

# ── Plot 06: Box Plots ──────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.patch.set_facecolor(DARK)
for ax, (col, label, div) in zip(axes.flatten(), [
    ("credit_score",  "Credit Score",     1),
    ("income",        "Annual Income ($k)", 1_000),
    ("loan_amount",   "Loan Amount ($k)",  1_000),
    ("interest_rate", "Interest Rate (%)", 1),
]):
    d0 = cr.loc[cr[TARGET] == 0, col].dropna() / div
    d1 = cr.loc[cr[TARGET] == 1, col].dropna() / div
    bp = ax.boxplot([d0, d1], patch_artist=True, notch=True,
                    medianprops={"color": "#fbbf24", "linewidth": 2},
                    whiskerprops={"color": MUTED}, capprops={"color": MUTED},
                    flierprops={"marker": "o", "markersize": 2, "markerfacecolor": MUTED, "alpha": 0.3})
    for patch, color in zip(bp["boxes"], [GREEN, RED]):
        patch.set_facecolor(color); patch.set_alpha(0.65)
    ax.set_xticklabels(["Safe", "Default"], color=TEXT)
    ax.set_title(label, fontsize=10, fontweight="bold", color=TEXT)
    ax.set_ylabel("Value", fontsize=9, color=MUTED)
    for s in ax.spines.values(): s.set_edgecolor("#2a3555")
fig.suptitle("Key Feature Box Plots — Safe vs Default", fontsize=14, fontweight="bold", color=ACC2)
fig.tight_layout()
save(fig, "06_boxplots")

# ── Plot 07: Loan Purpose Default Rate ─────────────
fig, ax = plt.subplots(figsize=(12, 5))
purp = (raw_cr.groupby("loan_intent")["loan_status"].mean()
               .sort_values(ascending=False).reset_index())
colors_p = [PALETTE[i % len(PALETTE)] for i in range(len(purp))]
bars = ax.bar(purp["loan_intent"].str.title(), purp["loan_status"] * 100,
              color=colors_p, edgecolor=DARK, linewidth=1.2, width=0.55, zorder=3)
ax.axhline(raw_cr["loan_status"].mean() * 100, color=ACC2, linestyle="--",
           lw=1.5, label=f"Avg: {raw_cr['loan_status'].mean()*100:.1f}%")
ax.set_xlabel("Loan Intent / Purpose")
ax.set_ylabel("Default Rate (%)")
ax.set_title("Default Rate by Loan Purpose", fontsize=13, fontweight="bold", color=TEXT, pad=12)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for bar, v in zip(bars, purp["loan_status"]):
    ax.text(bar.get_x() + bar.get_width()/2, v*100 + 0.2,
            f"{v*100:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=9)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
ax.grid(axis="y", zorder=0)
fig.tight_layout()
save(fig, "07_purpose_default_rate")

# ── Plot 08: Home Ownership Default Rate ────────────
fig, ax = plt.subplots(figsize=(10, 5))
own = (raw_cr.groupby("person_home_ownership")["loan_status"].mean()
              .sort_values(ascending=False).reset_index())
bars = ax.bar(own["person_home_ownership"], own["loan_status"] * 100,
              color=[PALETTE[i % len(PALETTE)] for i in range(len(own))],
              edgecolor=DARK, linewidth=1.2, width=0.5, zorder=3)
ax.axhline(raw_cr["loan_status"].mean() * 100, color=ACC2, linestyle="--", lw=1.5,
           label=f"Avg: {raw_cr['loan_status'].mean()*100:.1f}%")
ax.set_xlabel("Home Ownership")
ax.set_ylabel("Default Rate (%)")
ax.set_title("Default Rate by Home Ownership", fontsize=13, fontweight="bold", color=TEXT)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for bar, v in zip(bars, own["loan_status"]):
    ax.text(bar.get_x() + bar.get_width()/2, v*100 + 0.2,
            f"{v*100:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=9)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
ax.grid(axis="y", zorder=0)
fig.tight_layout()
save(fig, "08_home_ownership_default")

# ── Plot 09: Default_Fin — Salary & Balance ─────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.patch.set_facecolor(DARK)
for ax, col, xlabel in [
    (axes[0], "income",       "Annual Salary"),
    (axes[1], "bank_balance", "Bank Balance"),
]:
    cap = fin[col].quantile(0.99)
    fin_c = fin[fin[col] <= cap]
    ax.hist(fin_c.loc[fin_c["default"] == 0, col], bins=35, color=GREEN, alpha=0.75,
            label="No Default", edgecolor=DARK, lw=0.4, density=True)
    ax.hist(fin_c.loc[fin_c["default"] == 1, col], bins=35, color=RED, alpha=0.75,
            label="Default", edgecolor=DARK, lw=0.4, density=True)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT, fontsize=9)
    for s in ax.spines.values(): s.set_edgecolor("#2a3555")
axes[0].set_title("Salary Distribution", fontsize=12, fontweight="bold", color=TEXT)
axes[1].set_title("Bank Balance Distribution", fontsize=12, fontweight="bold", color=TEXT)
fig.suptitle("Default_Fin Dataset — Salary & Balance", fontsize=14, fontweight="bold", color=ACC2)
fig.tight_layout()
save(fig, "09_fin_salary_balance")

# ── Plot 10: Default_Fin — Employment vs Default ────
fig, ax = plt.subplots(figsize=(8, 5))
emp_rate = fin.groupby("is_employed")["default"].mean()
colors_e = [RED, GREEN]
bars = ax.bar(["Not Employed (0)", "Employed (1)"], emp_rate.values * 100,
              color=colors_e, edgecolor=DARK, linewidth=1.2, width=0.4, zorder=3)
ax.set_ylabel("Default Rate (%)")
ax.set_title("Default Rate by Employment Status (Default_Fin)", fontsize=12, fontweight="bold", color=TEXT)
for bar, v in zip(bars, emp_rate.values):
    ax.text(bar.get_x() + bar.get_width()/2, v*100 + 0.3,
            f"{v*100:.1f}%", ha="center", va="bottom", color=TEXT, fontsize=11)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
ax.grid(axis="y", zorder=0)
fig.tight_layout()
save(fig, "10_fin_employment_default")

# ── Plot 11: Interest Rate Distribution ─────────────
fig, ax = plt.subplots(figsize=(11, 5))
ax.hist(cr.loc[cr[TARGET] == 0, "interest_rate"], bins=35, color=GREEN, alpha=0.75,
        label="Safe", edgecolor=DARK, lw=0.4, density=True)
ax.hist(cr.loc[cr[TARGET] == 1, "interest_rate"], bins=35, color=RED,   alpha=0.75,
        label="Default", edgecolor=DARK, lw=0.4, density=True)
ax.set_xlabel("Interest Rate (%)")
ax.set_ylabel("Density")
ax.set_title("Interest Rate Distribution — Safe vs Default", fontsize=13, fontweight="bold", color=TEXT)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
fig.tight_layout()
save(fig, "11_interest_rate_distribution")

# ════════════════════════════════════════════════════
#  3. PREPROCESSING
# ════════════════════════════════════════════════════
print("\n⚙️  Data Preprocessing …")
FEAT_NUM = ["age", "years_experience", "income", "loan_amount",
            "existing_debts", "credit_score", "loan_term", "interest_rate"]
FEAT_CAT = ["employment_status", "loan_purpose"]
ALL_FEAT = FEAT_NUM + FEAT_CAT

df_model = cr[ALL_FEAT + [TARGET]].copy()
le = LabelEncoder()
for col in FEAT_CAT:
    df_model[col] = le.fit_transform(df_model[col].fillna("Unknown").astype(str))

imputer = SimpleImputer(strategy="median")
df_model[FEAT_NUM] = imputer.fit_transform(df_model[FEAT_NUM])
print(f"  Missing after imputation: {df_model.isnull().sum().sum()}")

X = df_model.drop(TARGET, axis=1)
y = df_model[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler()
Xtr = sc.fit_transform(X_train)
Xte = sc.transform(X_test)
print(f"  Train: {Xtr.shape} | Test: {Xte.shape} | Default rate: {y_train.mean():.2%}")

# ════════════════════════════════════════════════════
#  4. BASELINE MODELS
# ════════════════════════════════════════════════════
print("\n🤖 Training Baseline Models …")
baseline_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
}
results  = {}
all_prob = {}
for name, clf in baseline_models.items():
    clf.fit(Xtr, y_train)
    pred  = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:, 1]
    all_prob[name] = proba
    m = {
        "precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "recall":    round(recall_score(y_test, pred, zero_division=0), 4),
        "f1_score":  round(f1_score(y_test, pred, zero_division=0), 4),
        "roc_auc":   round(roc_auc_score(y_test, proba), 4),
    }
    results[name] = m
    print(f"  {name}: {m}")

# ── Plot 12: ROC Curve ──────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))
for (name, proba), color in zip(all_prob.items(), [ACCENT, GREEN]):
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{name} (AUC={auc:.3f})")
ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1.5, label="Random (AUC=0.5)")
ax.fill_between([0, 1], [0, 1], alpha=0.05, color=MUTED)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Baseline Models on Real Dataset", fontsize=13, fontweight="bold", color=TEXT)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
fig.tight_layout()
save(fig, "12_roc_curve")

# ── Plot 13: Metric Comparison ──────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
metric_names = ["precision", "recall", "f1_score", "roc_auc"]
x = np.arange(len(metric_names))
width = 0.35
for i, (name, color) in enumerate(zip(results.keys(), [ACCENT, GREEN])):
    vals = [results[name][m] for m in metric_names]
    bars = ax.bar(x + i*width - width/2, vals, width, label=name,
                  color=color, edgecolor=DARK, linewidth=1.2, alpha=0.85, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", color=TEXT, fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(["Precision", "Recall", "F1 Score", "ROC-AUC"], fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_title("Baseline Model Metric Comparison — Real Dataset", fontsize=13, fontweight="bold", color=TEXT)
ax.legend(facecolor=SURF, edgecolor=ACCENT, labelcolor=TEXT)
ax.grid(axis="y", zorder=0)
for s in ax.spines.values(): s.set_edgecolor("#2a3555")
fig.tight_layout()
save(fig, "13_metric_comparison")

best = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\n✅ EDA complete! 13 plots saved to static/eda/")
print(f"   Best baseline: {best} (ROC-AUC = {results[best]['roc_auc']:.4f})")
print(f"   Dataset: credit_risk_dataset.csv ({cr.shape[0]:,} rows)")
print(f"   Dataset: Default_Fin.csv ({fin.shape[0]:,} rows)")
