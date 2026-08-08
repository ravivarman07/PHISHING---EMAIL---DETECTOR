"""
train.py
--------
Trains and evaluates phishing-detection classifiers.

Pipeline:
    Raw email text
        -> FeatureUnion(
               TF-IDF vectorizer (word n-grams),
               PhishingFeatureExtractor (URL count, urgency keywords, etc.)
           )
        -> Classifier (Logistic Regression / Naive Bayes / Random Forest)

Trains all three models, compares accuracy on a held-out test split, and
saves the best-performing model + a confusion matrix plot + a text report
to outputs/.

Usage:
    python model/train.py
    python model/train.py --data data/sample_emails.csv --outputs outputs
"""

import argparse
import os
import sys

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MaxAbsScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    ConfusionMatrixDisplay,
)
import matplotlib
matplotlib.use("Agg")  # headless-safe backend for saving plots to file
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features.feature_extractor import PhishingFeatureExtractor


def build_pipeline(classifier):
    """
    Build a Pipeline combining TF-IDF text features + custom phishing features.

    IMPORTANT: the hand-engineered features (email_length, url count, etc.)
    live on very different numeric scales than the sparse [0,1]-ish TF-IDF
    weights. Left unscaled, a feature like email_length (values in the
    hundreds) can dominate the optimization and produce a badly-fit model
    even though it reports high training accuracy. MaxAbsScaler is used
    (rather than StandardScaler) because it keeps all values non-negative,
    which MultinomialNB requires.
    """
    return Pipeline([
        ("features", FeatureUnion([
            ("tfidf", TfidfVectorizer(
                max_features=1500, ngram_range=(1, 2), stop_words="english", min_df=2
            )),
            ("phishing_features", Pipeline([
                ("extract", PhishingFeatureExtractor()),
                ("scale", MaxAbsScaler()),
            ])),
        ])),
        ("classifier", classifier),
    ])


CANDIDATE_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42),
}


def load_dataset(path: str):
    df = pd.read_csv(path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must have 'text' and 'label' columns (label: 1=phishing, 0=legit).")
    return df["text"].tolist(), df["label"].tolist()


def evaluate_model(name, pipeline, X_test, y_test):
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["Legitimate", "Phishing"])
    cm = confusion_matrix(y_test, y_pred)
    return acc, report, cm, y_pred


def save_confusion_matrix(cm, model_name, out_path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Legitimate", "Phishing"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# Hand-written sanity-check emails - phrased differently from the synthetic
# training templates, used to verify the model generalizes rather than
# just memorizing training text.
SANITY_CHECK_EMAILS = [
    ("We noticed unusual sign-in activity on your account. To keep your account "
     "safe, confirm it's really you at http://account-check-secure.info/confirm "
     "within 24 hours or your access will be restricted.", 1),
    ("Your package could not be delivered due to an unpaid customs fee of $2.99. "
     "Pay now at http://parcel-delivery-fee.net/pay to release your shipment "
     "before it is returned to sender.", 1),
    ("Your streaming subscription payment was declined. Update your card details "
     "at http://billing-renew-now.co/update to keep watching without interruption.", 1),
    ("Hey, are we still on for lunch tomorrow at 1pm? Let me know if you need to "
     "reschedule.", 0),
    ("Attached is the invoice for this month's services. Let us know if you have "
     "any questions about the charges.", 0),
    ("Reminder: the design review moved to 3pm today in the main conference room. "
     "See you there.", 0),
    ("URGENT!!! Your account access will be REVOKED. Click http://192.168.5.99/login "
     "now!!!", 1),
    ("Here is the link to the shared drive folder with the Q3 slides: "
     "http://drive.company.com/q3-slides. Let me know if access is an issue.", 0),
    ("Dear user, unusual activity detected. Confirm your identity at "
     "http://44.201.9.87/id-check within 1 hour.", 1),
]


def run_sanity_checks(pipeline):
    """Evaluate the trained pipeline on hand-written, out-of-template examples."""
    correct = 0
    lines = []
    for text, true_label in SANITY_CHECK_EMAILS:
        pred = pipeline.predict([text])[0]
        ok = "correct" if pred == true_label else "WRONG"
        correct += (pred == true_label)
        expected = "Phishing" if true_label == 1 else "Legitimate"
        got = "Phishing" if pred == 1 else "Legitimate"
        lines.append(f"  [{ok}] expected={expected:<10} predicted={got:<10} \"{text[:70]}...\"")
    lines.append(f"  {correct}/{len(SANITY_CHECK_EMAILS)} hand-written sanity checks correct")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Train the phishing email detection model.")
    parser.add_argument("--data", default="data/sample_emails.csv", help="Path to training CSV (text,label)")
    parser.add_argument("--outputs", default="outputs", help="Directory to save model + reports")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction of data held out for testing")
    args = parser.parse_args()

    os.makedirs(args.outputs, exist_ok=True)

    print(f"[1/4] Loading dataset from {args.data} ...")
    X, y = load_dataset(args.data)
    print(f"      {len(X)} emails loaded ({sum(y)} phishing, {len(y) - sum(y)} legitimate)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    print(f"      Train: {len(X_train)}  |  Test: {len(X_test)}")

    print("\n[2/4] Training candidate models ...")
    results = {}
    for name, clf in CANDIDATE_MODELS.items():
        pipeline = build_pipeline(clf)
        pipeline.fit(X_train, y_train)
        acc, report, cm, _ = evaluate_model(name, pipeline, X_test, y_test)
        results[name] = {"pipeline": pipeline, "accuracy": acc, "report": report, "cm": cm}
        print(f"      {name:<20} accuracy = {acc:.3f}")

    print("\n[3/5] Selecting best model ...")
    best_name = max(results, key=lambda n: results[n]["accuracy"])
    best = results[best_name]
    print(f"      Best model: {best_name} (accuracy = {best['accuracy']:.3f})")

    print("\n[4/5] Running generalization sanity checks (hand-written, non-template emails) ...")
    sanity_report = run_sanity_checks(best["pipeline"])
    print(sanity_report)

    print("\n[5/5] Saving model, confusion matrix, and report ...")
    model_path = os.path.join(args.outputs, "phishing_model.joblib")
    joblib.dump(best["pipeline"], model_path)

    cm_path = os.path.join(args.outputs, "confusion_matrix.png")
    save_confusion_matrix(best["cm"], best_name, cm_path)

    report_path = os.path.join(args.outputs, "classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Phishing Email Detection - Model Evaluation Report\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Best model: {best_name}\n")
        f.write(f"Test accuracy: {best['accuracy']:.4f}\n\n")
        f.write("All models compared:\n")
        for name, r in results.items():
            f.write(f"  - {name}: {r['accuracy']:.4f}\n")
        f.write("\nClassification report (best model):\n")
        f.write(best["report"])
        f.write("\nConfusion matrix (rows=actual, cols=predicted) [Legit, Phishing]:\n")
        f.write(str(best["cm"]))
        f.write("\n\nGeneralization sanity checks (hand-written, non-template emails):\n")
        f.write(sanity_report)

    print(f"\nSaved:")
    print(f"  Model               -> {model_path}")
    print(f"  Confusion matrix    -> {cm_path}")
    print(f"  Classification report -> {report_path}")
    print(f"\n{best['report']}")


if __name__ == "__main__":
    main()
