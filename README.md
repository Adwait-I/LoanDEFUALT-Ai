# ⚡ LoanGuard AI — Loan Default Prediction System

A full-stack machine learning web application that predicts whether a borrower is likely to **default on a loan** (fail to repay it). Built for financial institutions to make smarter, data-driven lending decisions.

---

## 🌐 Live Demo

Start the server and open your browser:

```bash
# Step 1 — Train the ML model (only needed once)
.venv/bin/python train_model.py

# Step 2 — Generate EDA visualisations (only needed once)
.venv/bin/python eda.py

# Step 3 — Start the web app
.venv/bin/python app.py
```

Then open → **http://127.0.0.1:5000**

---

## 📁 Project Structure

```
Loan proj/
├── app.py                  # Web server (Flask API)
├── train_model.py          # ML training script
├── eda.py                  # Data analysis & visualisation script
├── model.pkl               # Saved trained model (auto-generated)
├── metrics.json            # Model performance scores (auto-generated)
├── credit_risk_dataset.csv # Real credit risk dataset (32,581 rows)
├── Default_Fin.csv         # Financial default dataset (10,000 rows)
├── requirements.txt        # Python dependencies
├── templates/
│   └── index.html          # Web UI (3-tab single-page app)
└── static/
    ├── style.css           # Styling
    ├── app.js              # Frontend logic
    └── eda/                # EDA plot images (auto-generated)
```

---

## 🧠 What Does This System Do?

When a bank or lender receives a loan application, they need to decide: **"Will this person pay us back?"**

This system takes 10 pieces of information about the borrower and outputs:
- ✅ **Safe (Low Risk)** — the borrower is likely to repay
- 🔴 **High Risk** — the borrower is likely to default
- 📊 A **probability score** (e.g. 0.82 = 82% chance of defaulting)

### Output Format (JSON)

```json
{
  "prediction": 1,
  "risk_label": "High Risk 🔴",
  "default_probability": 0.82,
  "safe_probability": 0.18,
  "interpretation": "There is a 82.0% chance this borrower will default."
}
```

---

## 📥 Input Features

| Feature | What It Means |
|---|---|
| **Age** | Borrower's age |
| **Employment Status** | Employed / Self-Employed / Unemployed / Student |
| **Years of Experience** | How long they've been working |
| **Annual Income (₹)** | How much they earn per year |
| **Loan Amount (₹)** | How much money they are borrowing |
| **Existing Debts (₹)** | Money they already owe to other lenders |
| **Credit Score** | A number from 300–850. Higher = more trustworthy. Banks use this to judge past financial behaviour |
| **Loan Term** | How many months they have to repay (12–60) |
| **Interest Rate (%)** | The cost of borrowing, as a percentage |
| **Loan Purpose** | Why they need the loan (home, car, education, etc.) |

---

## 📊 What is EDA? *(Explained Simply)*

**EDA = Exploratory Data Analysis**

Think of it like **"getting to know your data before teaching a computer with it."**

Before training the AI model, we look at the data visually to answer questions like:
- What percentage of borrowers actually defaulted? *(Plot 01)*
- Do people with lower credit scores default more? *(Plot 03)*
- Which loan purpose has the highest default rate? *(Plot 07)*
- Are income and loan amount related to defaults? *(Plot 04)*

> **Real-world analogy**: Before a doctor treats a patient, they first study the test results and charts. EDA is the same — we "study" the data before making any decisions.

EDA generates **13 visualisation plots** (saved to `static/eda/`) covering:

| Plot | What It Shows |
|---|---|
| 00 | **Feature Importance** — which features the model relies on most |
| 01 | Default rates in both datasets |
| 02 | How loan grade (A–G) affects default risk |
| 03 | Credit score distribution for safe vs. defaulters |
| 04 | Income and loan amount distributions |
| 05 | Correlation heatmap — which features are related |
| 06 | Box plots of key financial features |
| 07 | Default rate by loan purpose |
| 08 | Default rate by home ownership |
| 09 | Salary & bank balance (Default_Fin dataset) |
| 10 | Employment vs default (Default_Fin dataset) |
| 11 | Interest rate distribution |
| 12 | ROC Curve — model evaluation |
| 13 | Metric comparison chart |
| 14 | **XGBoost** — Precision, Recall & F1 vs Threshold (sweep) |
| 15 | **XGBoost** — Precision-Recall Curve |
| 16 | **XGBoost** — Default vs Optimised Threshold Comparison |

---

## 🤖 Machine Learning Models

The system trains **4 models** and picks the best one automatically.

### Baseline Models (Simpler)
| Model | What It Does |
|---|---|
| **Logistic Regression** | Uses a mathematical formula to draw a line between "safe" and "risky" borrowers. Fast and interpretable |
| **Decision Tree** | Like a flowchart of yes/no questions: "Credit score < 600? → High risk" |

### Advanced Models (More Powerful)
| Model | What It Does |
|---|---|
| **Random Forest** | Builds 200 decision trees and takes a vote. More accurate, less likely to make mistakes |
| **XGBoost** | One of the most powerful ML models used in industry. Learns from its own mistakes repeatedly to improve |

**Winner on real data: Random Forest (ROC-AUC = 92.2%)**

---

## 🎯 Prediction Strategies

Instead of a fixed 0.5 threshold, the system offers two strategies tailored to different business needs:

| Strategy | Model | Threshold | Recall | Precision | When to use |
|---|---|---|---|---|---|
| ⚖️ **Balanced** | Random Forest | 0.37 | 82.3% | 65.3% | Standard lending — avoid false alarms while catching most defaulters |
| 🛡️ **Minimize Losses** | XGBoost | 0.71 | 80.1% | 66.2% | Conservative lending — absolute minimum financial risk |

### What is Threshold? *(Explained Simply)*

Every prediction starts as a probability. The threshold is the **cutoff line**:

```
Probability 0.82  ──── Threshold 0.50 ──→  FLAGGED as Default
Probability 0.42  ──── Threshold 0.50 ──→  Safe

Probability 0.82  ──── Threshold 0.71 ──→  FLAGGED as Default
Probability 0.42  ──── Threshold 0.71 ──→  Safe  (more selective)
```

- **Lower threshold** → flags more people as risky → higher Recall, lower Precision
- **Higher threshold** → only flags the clearly risky → higher Precision, lower Recall

### How the Optimal Threshold is Found

XGBoost threshold is tuned by **sweeping all values from 0.10 to 0.90** (81 steps) and picking the best using two criteria:

| Criterion | Method | Goal |
|---|---|---|
| **Max F1** | Highest F1-score across all thresholds | Best overall balance |
| **Prec≥65%** | Highest Recall where Precision ≥ 65% AND Recall ≥ 70% | Meet precision target while catching enough defaulters |

**Precision gain from tuning XGBoost: +0.2025** (from 46% → 66.2%)

Random Forest uses **Youden's J statistic** = max(True Positive Rate − False Positive Rate), which finds the point on the ROC curve furthest from random chance.

---

## 📌 Feature Importance

**Feature Importance** tells us: *which pieces of information did the model rely on most when making its decision?*

Random Forest calculates this using **Mean Decrease in Impurity** — essentially, how much does each feature help split borrowers into "safe" vs "default" groups across all 200 decision trees.

### Results on Real Data

| Rank | Feature | Importance Score | Interpretation |
|---|---|---|---|
| 🥇 1st | **Annual income** | 0.2498 (~25%) | Most powerful predictor — higher earners rarely default |
| 🥈 2nd | **Credit score** | 0.1388 (~14%) | Reflects past repayment behaviour |
| 🥉 3rd | **Interest rate** | 0.1382 (~14%) | Higher rates go to riskier borrowers |
| 4th | **Existing debts** | 0.1045 (~10%) | Heavy debt burden increases default risk |
| 5th | **Loan amount** | 0.0988 (~10%) | Larger loans = higher stakes |

### Natural Language Insights

> 💬 **Annual income** was the most important factor in predicting loan default.
>
> 💬 **Credit score** and **interest rate** also played major roles.
>
> 💬 Other notable contributors include **existing debts** and **loan amount**.
>
> 💬 The model evaluated **10 features** in total to reach its decision.

### What This Means in Practice

When a borrower applies, the bank should focus on:
1. **Income first** — 25% of the model's decision weight
2. **Credit score + interest rate** — together ~28% of the decision; a low score with a high-rate loan is a strong default signal
3. **Debt + loan amount** — together ~20%; debt-to-income ratio is critical

---

## ⚖️ Handling Imbalanced Data — SMOTE


### The Problem: Imbalanced Classes

In our real dataset (`credit_risk_dataset.csv`), the data is uneven:

```
Safe borrowers  ████████████████████████████████  ~78%
Defaulters      ███████                           ~22%
```

If we train a model on this lopsided data **without fixing it**, the model takes a lazy shortcut — it just predicts **"Safe"** for everyone. That gives it 78% accuracy on paper, but it **catches zero real defaulters**. For a bank, that would be catastrophic.

---

### The Solution: SMOTE

**SMOTE = Synthetic Minority Over-sampling Technique**

Full name: **S**ynthetic **M**inority **O**ver-sampling **TE**chnique

In simple words: **SMOTE creates new, artificial examples of the rare class (defaulters) so the model has enough examples to learn from.**

---

### 🔍 How SMOTE Works — Step by Step

**Step 1 — Find a real defaulter in the data**
> e.g. Person A: income ₹3L, credit score 520, loan ₹8L → Defaulted

**Step 2 — Find their nearest "neighbour" defaulters**
> People with similar profiles who also defaulted (Person B, C, D…)

**Step 3 — Create a new artificial borrower between them**
> New person = somewhere between Person A and Person B.
> e.g. income ₹3.5L, credit score 510, loan ₹7.8L → Also treated as a defaulter

**Step 4 — Repeat until the dataset is balanced**
> SMOTE keeps creating synthetic defaulters until we have roughly equal numbers of both classes.

```
Before SMOTE:   Safe ████████████████████  78%   Default ███  22%
After  SMOTE:   Safe ████████████████████  50%   Default ████████████████████  50%
```

> ⚠️ SMOTE only creates synthetic data **for training** — it never touches the real test data. So the model is tested on genuine real-world cases.

---

### 🏫 Real-World Analogy

Imagine you're teaching a child to recognise cats vs. dogs. You show them:
- **800 photos of dogs** 🐕
- **200 photos of cats** 🐈

The child might just say "dog" to everything and be right 80% of the time — without actually learning what a cat looks like.

**SMOTE is like drawing extra cat pictures** (based on the real ones) so the child has enough examples to genuinely learn the difference.

---

### ✅ Why It Matters

| Without SMOTE | With SMOTE |
|---|---|
| Model predicts "Safe" for almost everyone | Model learns to distinguish defaulters |
| High accuracy, but useless | Lower raw accuracy, but actually catches defaulters |
| Recall ≈ 0% (misses all defaulters) | Recall ≈ 75%+ (catches most defaulters) |
| Dangerous for real lending decisions | Useful for real lending decisions |

---

## 📏 How We Measure the Model *(Explained Simply)*

We **never rely on Accuracy** alone. Here's why, and what we use instead:

### ❌ Why Accuracy Is Misleading
If 78% of borrowers are safe, a model that always says "Safe" is **78% accurate but completely wrong** for detecting defaults.

### ✅ What We Use Instead

| Metric | Simple Explanation | Why It Matters |
|---|---|---|
| **Precision** | "Of all the borrowers we flagged as risky, how many actually were?" | Avoids falsely rejecting good borrowers |
| **Recall** | "Of all the real defaulters, how many did we catch?" | Most important — missing a defaulter costs the bank money |
| **F1 Score** | Balance between Precision and Recall — a single summary score | Good when both false alarms and missed defaults matter |
| **ROC-AUC** | See below ↓ | **The most important metric** |

---

## 📈 What is ROC-AUC? *(Explained Simply)*

**ROC** = Receiver Operating Characteristic Curve  
**AUC** = Area Under that Curve

Sounds complex — here's the simple version:

Imagine you could adjust a "sensitivity dial" on your model:
- Turn it up → catches more defaulters, but also wrongly flags more safe borrowers
- Turn it down → fewer false alarms, but misses more real defaulters

**ROC-AUC measures how well the model performs across ALL possible dial settings.**

| AUC Score | Meaning |
|---|---|
| **1.0** | Perfect model — catches every defaulter with zero false alarms |
| **0.9+** | Excellent |
| **0.8–0.9** | Very good |
| **0.7–0.8** | Acceptable |
| **0.5** | No better than a random coin flip — useless |

> **Real-world analogy**: AUC is like measuring how good a doctor is at diagnosing a disease — not just for one test threshold, but across all possible thresholds. A perfect doctor always correctly separates sick from healthy patients.

**Our model: ROC-AUC = 0.922 → Excellent ✅**

---

## 🗄️ Datasets Used

### 1. Credit Risk Dataset (`credit_risk_dataset.csv`)
- **Source**: Kaggle — Credit Bureau Simulation Data
- **Rows**: 32,581 borrowers
- **Default Rate**: ~21.8%
- **Features**: loan grade, intent, home ownership, employment length, income, credit history length

### 2. Default_Fin Dataset (`Default_Fin.csv`)
- **Source**: Synthetic data based on real financial institution records (Kaggle)
- **Rows**: 10,000 borrowers
- **Default Rate**: ~3.3%
- **Features**: employment status, bank balance, annual salary

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web UI |
| `POST` | `/predict` | Returns default prediction as JSON (accepts `strategy` field) |
| `GET` | `/metrics` | Returns full model performance scores |
| `GET` | `/strategies` | Returns both strategies with thresholds and tuned metrics |
| `GET` | `/feature-importance` | Returns RF importances, NL summary, and XGBoost threshold analysis |
| `GET` | `/eda-plots` | Returns list of all 17 EDA plot image URLs |

### Example `/predict` Request

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "employment_status": "Employed",
    "years_experience": 10,
    "income": 600000,
    "loan_amount": 500000,
    "existing_debts": 100000,
    "credit_score": 650,
    "loan_term": 36,
    "interest_rate": 10.5,
    "loan_purpose": "personal"
  }'
```

---

## ⚙️ Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Train model & generate EDA
python train_model.py
python eda.py

# Start the app
python app.py
```

---

## 🖥️ Web UI — 3 Tabs

| Tab | What's There |
|---|---|
| 🔍 **Predict** | Fill in borrower details → get instant risk score with animated probability bar + JSON output |
| 📊 **EDA & Training** | Gallery of 13 data visualisation plots + model performance comparison table |
| ℹ️ **System Info** | Full architecture walkthrough, pipeline explanation, model cards, metric definitions, JSON format guide |

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `flask` | Web server |
| `scikit-learn` | ML models, preprocessing |
| `xgboost` | Gradient boosting model |
| `imbalanced-learn` | SMOTE oversampling |
| `pandas` / `numpy` | Data handling |
| `matplotlib` / `seaborn` | EDA visualisations |
| `joblib` | Saving/loading model |

---

*LoanGuard AI — For academic and demonstration purposes only. Not intended as financial advice.*
