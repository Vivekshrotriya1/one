from pathlib import Path

import joblib
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "fake_news_model.joblib"
model = None


def load_model():
    global model
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Run training script first."
        )
    model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "message": "Fake News Detection API is running."})


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded."}), 500

    data = request.get_json(silent=True) or {}
    text = data.get("text", "")

    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide non-empty text in 'text' field."}), 400

    word_count = len(text.split())
    probability = model.predict_proba([text])[0]
    proba_fake = float(probability[0])
    proba_true = float(probability[1])
    confidence = max(proba_fake, proba_true)

    if word_count < 25:
        return jsonify(
            {
                "prediction": -1,
                "label": "Need More Content",
                "confidence": round(confidence, 4),
                "message": "Please enter at least 25 words. The model is trained on full-length articles.",
            }
        )

    prediction = 1 if proba_true >= 0.5 else 0
    label = "True News" if prediction == 1 else "Fake News"
    return jsonify(
        {
            "prediction": prediction,
            "label": label,
            "confidence": round(confidence, 4),
            "prob_true": round(proba_true, 4),
            "prob_fake": round(proba_fake, 4),
        }
    )


if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=True)
