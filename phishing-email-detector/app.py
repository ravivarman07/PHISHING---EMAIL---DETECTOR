#!/usr/bin/env python3
"""
app.py
------
Flask web dashboard for the Phishing Email Detector. Paste email text in
the browser and get a Phishing/Safe classification with a confidence score.
Reuses the exact same trained model as the CLI (model/predict.py).

Run:
    python model/train.py      # train the model first (only needed once)
    python app.py
Then open http://127.0.0.1:5000
"""

from flask import Flask, render_template, request, flash, redirect, url_for

from model.predict import load_model, predict_email

app = Flask(__name__)
app.secret_key = "dev-only-secret-key-change-if-deploying"  # fine for a local mini project

_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model("outputs/phishing_model.joblib")
    return _model


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/classify", methods=["POST"])
def classify():
    email_text = request.form.get("email_text", "").strip()

    if not email_text:
        flash("Please paste some email text to classify.", "error")
        return redirect(url_for("index"))

    try:
        model = get_model()
    except FileNotFoundError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))

    label, confidence = predict_email(model, email_text)
    return render_template(
        "result.html", label=label, confidence=confidence, email_text=email_text
    )


if __name__ == "__main__":
    app.run(debug=True, port=5000)
