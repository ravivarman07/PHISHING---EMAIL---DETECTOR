"""
predict.py
----------
Loads the trained model and classifies new email text as
"Phishing" or "Safe", with a confidence score.

Usage (CLI):
    python model/predict.py "Dear user, your account will be suspended..."

Usage (as a module):
    from model.predict import load_model, predict_email
    model = load_model("outputs/phishing_model.joblib")
    label, confidence = predict_email(model, "some email text")
"""

import argparse
import os
import sys

import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.feature_extractor import PhishingFeatureExtractor  # noqa: F401 (needed for joblib unpickling)


def load_model(path: str = "outputs/phishing_model.joblib"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Run `python model/train.py` first."
        )
    return joblib.load(path)


def predict_email(model, text: str):
    """Return (label: 'Phishing'|'Safe', confidence: float 0-1)."""
    prediction = model.predict([text])[0]

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba([text])[0]
        confidence = float(proba[prediction])

    label = "Phishing" if prediction == 1 else "Safe"
    return label, confidence


def main():
    parser = argparse.ArgumentParser(description="Classify an email as Phishing or Safe.")
    parser.add_argument("text", help="Email text to classify (wrap in quotes)")
    parser.add_argument("--model", default="outputs/phishing_model.joblib", help="Path to trained model")
    args = parser.parse_args()

    model = load_model(args.model)
    label, confidence = predict_email(model, args.text)

    print(f"\nPrediction: {label}")
    if confidence is not None:
        print(f"Confidence: {confidence:.1%}")


if __name__ == "__main__":
    main()
