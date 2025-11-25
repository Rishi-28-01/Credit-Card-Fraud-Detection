from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("fraud_detection_model.pkl")
scaler = joblib.load("scaler.pkl")

app = Flask(__name__)
CORS(app)

# 👉 These are the exact feature names used during training in Colab
FEATURE_COLUMNS = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8", "V9",
    "V10", "V11", "V12", "V13", "V14", "V15", "V16", "V17", "V18", "V19",
    "V20", "V21", "V22", "V23", "V24", "V25", "V26", "V27", "V28",
    "Amount"
]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # data has only Time, Amount, V1–V5

    # Convert to DataFrame
    df = pd.DataFrame([data])

    # 👉 Make sure ALL columns exist; if missing, fill with 0.0
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0

    # 👉 Reorder columns to match training order
    df = df[FEATURE_COLUMNS]

    # Scale Time and Amount (same as in training)
    df[["Amount", "Time"]] = scaler.transform(df[["Amount", "Time"]])

    # Predict
    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    return jsonify({
        "prediction": prediction,
        "probability": round(probability, 4)
    })

@app.route("/", methods=["GET"])
def home():
    return "Fraud Detection API is running"

if __name__ == "__main__":
    app.run(debug=True)
