"""Classify a message locally with the trained, threshold-aware model."""
import argparse
import json
from pathlib import Path
import sys

import joblib

DEFAULT_MODEL = Path(__file__).resolve().parent / "results" / "refined_classifier.joblib"


def classify(model, threshold, message):
    message = message.strip()
    if not message:
        raise ValueError("A non-empty message is required.")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one.")
    score = float(model.predict_proba([message])[0][list(model.classes_).index(1)])
    return {"label": "spam" if score >= threshold else "ham",
            "spam_score": score, "threshold": float(threshold)}


def load_bundle(path=DEFAULT_MODEL):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError("Run python refine.py first, or specify a trained bundle.")
    return joblib.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    bundle = load_bundle(args.model)
    message = sys.stdin.read() if not sys.stdin.isatty() else input("Message: ")
    print(json.dumps(classify(bundle["model"], bundle["threshold"], message), indent=2))


if __name__ == "__main__":
    main()
