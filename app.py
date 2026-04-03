"""
app.py — Loan Default Prediction API (Flask)
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load model once at startup
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "model.pkl")
METRICS_PATH = os.path.join(os.path.dirname(__file__), "metrics.json")

model   = joblib.load(MODEL_PATH)
with open(METRICS_PATH, "r") as f:
    METRICS = json.load(f)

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
        payload = request.get_json(force=True)

        # Build a single-row DataFrame in the correct column order
        row = {feat: [payload.get(feat)] for feat in FEATURE_ORDER}
        df  = pd.DataFrame(row)

        prediction       = int(model.predict(df)[0])
        default_prob     = float(model.predict_proba(df)[0][1])
        safe_prob        = round(1 - default_prob, 4)
        default_prob     = round(default_prob, 4)

        risk_label = "High Risk 🔴" if prediction == 1 else "Low Risk 🟢"

        return jsonify({
            "prediction":          prediction,
            "risk_label":          risk_label,
            "default_probability": default_prob,
            "safe_probability":    safe_prob,
            "interpretation": (
                f"There is a {default_prob * 100:.1f}% chance this borrower will default."
            ),
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/metrics", methods=["GET"])
def metrics():
    return jsonify(METRICS)


@app.route("/eda-plots", methods=["GET"])
def eda_plots():
    """Return sorted list of EDA plot URLs from static/eda/."""
    eda_dir = os.path.join(os.path.dirname(__file__), "static", "eda")
    if not os.path.isdir(eda_dir):
        return jsonify({"plots": [], "message": "No EDA plots found. Run eda.py first."})
    files = sorted(f for f in os.listdir(eda_dir) if f.endswith(".png"))
    return jsonify({
        "plots": [f"/static/eda/{f}" for f in files],
        "count": len(files),
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)

