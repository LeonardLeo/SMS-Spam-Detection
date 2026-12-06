"""Recall-oriented model development using training-only cross-validation."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from train import DEFAULT_DATA, ROOT, load_messages, split_messages


def candidate(use_characters):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=60000)
    features = word
    if use_characters:
        features = FeatureUnion([
            ("word", word),
            ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                         min_df=1, sublinear_tf=True, max_features=60000)),
        ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=2000,
                                          random_state=42)),
    ])


def select_threshold(labels, scores):
    """Maximise F2 on out-of-fold training scores; resolve ties by higher precision."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    if len(thresholds) == 0:
        raise ValueError("At least one threshold is required.")
    precision, recall = precision[:-1], recall[:-1]
    denominator = 4 * precision + recall
    f2 = np.divide(5 * precision * recall, denominator,
                   out=np.zeros_like(denominator), where=denominator != 0)
    best = max(range(len(thresholds)), key=lambda i: (f2[i], precision[i], thresholds[i]))
    return {"threshold": float(thresholds[best]), "f2": float(f2[best]),
            "precision": float(precision[best]), "recall": float(recall[best])}


def fit_refined(train):
    """Choose features and threshold without using held-out messages."""
    folds = min(3, int(train["label"].value_counts().min()))
    if folds < 2:
        raise ValueError("Insufficient training examples for stratified validation.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    trials = {}
    for name, use_characters in (("balanced_word", False), ("balanced_word_character", True)):
        scores = cross_val_predict(candidate(use_characters), train["text"], train["label"],
                                   cv=cv, method="predict_proba")[:, 1]
        trials[name] = select_threshold(train["label"], scores)
    name = max(trials, key=lambda n: (trials[n]["f2"], trials[n]["precision"]))
    model = candidate(name == "balanced_word_character")
    model.fit(train["text"], train["label"])
    return {"model": model, "threshold": trials[name]["threshold"], "name": name}, trials, folds


def evaluate(bundle, text, labels):
    scores = bundle["model"].predict_proba(text)[:, 1]
    predictions = (scores >= bundle["threshold"]).astype(int)
    return {
        "classification_report": classification_report(
            labels, predictions, labels=[0, 1], target_names=["ham", "spam"],
            output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def run(data, output):
    frame, counts = load_messages(data)
    train, test = split_messages(frame)
    bundle, trials, folds = fit_refined(train)
    metrics = evaluate(bundle, test["text"], test["label"])
    result = {
        "dataset_sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        "sklearn_version": sklearn.__version__,
        "data": counts, "split": {"train": len(train), "test": len(test)},
        "selection": {"folds": folds, "objective": "training out-of-fold F2",
                      "candidates": trials, "chosen": bundle["name"],
                      "threshold": bundle["threshold"]},
        "test": metrics,
    }
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output / "refined_classifier.joblib")
    (output / "refined_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(5.5, 4.5), constrained_layout=True)
    ConfusionMatrixDisplay(np.array(metrics["confusion_matrix"]),
                           display_labels=["Ham", "Spam"]).plot(ax=ax, cmap="Blues")
    ax.set_title("Recall-oriented classifier: reused test split")
    fig.savefig(output / "refined_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
