"""
app.py — Loan Default Prediction API (Flask)
Supports two prediction strategies:
  "minimize_losses" → XGBoost + F2-tuned threshold  (high Recall)
  "balanced"        → Random Forest + Youden threshold (Precision/Recall balance)
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

BASE       = os.path.dirname(__file__)
METRICS_PATH = os.path.join(BASE, "metrics.json")

with open(METRICS_PATH, "r") as f:
    METRICS = json.load(f)

# ── Load both strategy models at startup ──────────────────────
STRATEGIES = {
    "minimize_losses": {
        "model":     joblib.load(os.path.join(BASE, "models", "xgboost.pkl")),
        "threshold": METRICS["strategies"]["minimize_losses"]["threshold"],
        "label":     "Minimize Losses",
        "model_name":"XGBoost",
        "tradeoff":  "High Recall — catches the most defaulters",
    },
    "balanced": {
        "model":     joblib.load(os.path.join(BASE, "models", "random_forest.pkl")),
        "threshold": METRICS["strategies"]["balanced"]["threshold"],
        "label":     "Balanced",
        "model_name":"Random Forest",
        "tradeoff":  "Balanced Precision & Recall",
    },
}

FEATURE_ORDER = [
    "age", "years_experience", "income", "loan_amount",
    "existing_debts", "credit_score", "loan_term", "interest_rate",
    "employment_status", "loan_purpose",
]


# ─────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        payload  = request.get_json(force=True)
        strategy = payload.get("strategy", "balanced")

        if strategy not in STRATEGIES:
            return jsonify({"error": f"Unknown strategy '{strategy}'. Use 'minimize_losses' or 'balanced'."}), 400

        strat    = STRATEGIES[strategy]
        model    = strat["model"]
        threshold = strat["threshold"]

        # Build feature DataFrame
        row = {feat: [payload.get(feat)] for feat in FEATURE_ORDER}
        df  = pd.DataFrame(row)

        default_prob = float(model.predict_proba(df)[0][1])
        prediction   = int(default_prob >= threshold)
        safe_prob    = round(1 - default_prob, 4)
        default_prob = round(default_prob, 4)

        risk_label = "High Risk 🔴" if prediction == 1 else "Low Risk 🟢"

        return jsonify({
            "prediction":          prediction,
            "risk_label":          risk_label,
            "default_probability": default_prob,
            "safe_probability":    safe_prob,
            "threshold_used":      threshold,
            "strategy":            strategy,
            "model_used":          strat["model_name"],
            "tradeoff":            strat["tradeoff"],
            "interpretation": (
                f"There is a {default_prob * 100:.1f}% chance this borrower will default. "
                f"(Decision threshold: {threshold}, Strategy: {strat['label']})"
            ),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify(METRICS)


@app.route("/strategies", methods=["GET"])
def strategies():
    return jsonify({
        k: {
            "description": METRICS["strategies"][k]["description"],
            "model":       METRICS["strategies"][k]["model"],
            "threshold":   METRICS["strategies"][k]["threshold"],
            "tradeoff":    METRICS["strategies"][k]["tradeoff"],
            "tuned_metrics": METRICS["strategies"][k]["tuned_metrics"],
        }
        for k in METRICS["strategies"]
    })


@app.route("/feature-importance", methods=["GET"])
def feature_importance():
    """Return Random Forest feature importances with NL summary."""
    fi = METRICS.get("feature_importance", {})
    return jsonify({
        "model":        fi.get("model", "Random Forest"),
        "top_features": fi.get("top_features", []),
        "nl_summary":   fi.get("nl_summary", []),
        "plot":         fi.get("plot", ""),
        "xgb_analysis": METRICS.get("xgb_threshold_analysis", {}),
    })


@app.route("/eda-plots", methods=["GET"])
def eda_plots():
    eda_dir = os.path.join(BASE, "static", "eda")
    if not os.path.isdir(eda_dir):
        return jsonify({"plots": [], "message": "No EDA plots found. Run eda.py first."})
    files = sorted(f for f in os.listdir(eda_dir) if f.endswith(".png"))
    return jsonify({
        "plots": [f"/static/eda/{f}" for f in files],
        "count": len(files),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
