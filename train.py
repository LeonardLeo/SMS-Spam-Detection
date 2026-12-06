"""Train and evaluate text classifiers without test-set vocabulary leakage."""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, classification_report, ConfusionMatrixDisplay,
    confusion_matrix, precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "SMS Spam Detection/spam.csv"
TEXT_COLUMN = "message"
LABEL_COLUMN = "class"
LABEL_MAP = {"ham": 0, "spam": 1}


def load_messages(path):
    """Return unique, consistently labelled messages and cleaning counts."""
    raw = pd.read_csv(path, encoding="latin-1")
    missing = {TEXT_COLUMN, LABEL_COLUMN} - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame = raw[[TEXT_COLUMN, LABEL_COLUMN]].rename(
        columns={TEXT_COLUMN: "text", LABEL_COLUMN: "label"}
    ).copy()
    frame["label"] = frame["label"].astype("string").str.strip().str.lower().map(LABEL_MAP)
    frame["text"] = frame["text"].astype("string").str.strip()
    frame = frame.dropna(subset=["text", "label"])
    frame = frame[frame["text"].ne("")]
    valid = len(frame)
    frame["key"] = frame["text"].str.casefold().str.replace(r"\s+", " ", regex=True)
    conflicting = frame.groupby("key")["label"].transform("nunique").gt(1)
    conflicts = int(conflicting.sum())
    frame = frame.loc[~conflicting].drop_duplicates("key").copy()
    frame["label"] = frame["label"].astype(int)
    frame = frame.sort_values("key").reset_index(drop=True)
    if frame["label"].nunique() != 2 or frame["label"].value_counts().min() < 5:
        raise ValueError("Both classes need at least five unique messages.")
    counts = {
        "source_rows": len(raw), "invalid_or_empty": len(raw) - valid,
        "conflicting_rows": conflicts, "duplicate_rows": valid - conflicts - len(frame),
        "usable_rows": len(frame),
        "class_counts": {str(k): int(v) for k, v in frame["label"].value_counts().items()},
    }
    return frame, counts


def split_messages(frame):
    train, test = train_test_split(
        frame, test_size=0.25, random_state=42, stratify=frame["label"]
    )
    if set(train["key"]) & set(test["key"]):
        raise RuntimeError("Duplicate messages crossed the split.")
    return train, test


def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("classifier", classifier),
    ])


def run(data, output):
    frame, counts = load_messages(data)
    train, test = split_messages(frame)
    output.mkdir(parents=True, exist_ok=True)
    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
    }
    results = {"data": counts, "split": {"train": len(train), "test": len(test)}, "models": {}}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    pr_fig, pr_ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for (name, classifier), ax in zip(models.items(), axes):
        model = make_pipeline(classifier)
        model.fit(train["text"], train["label"])
        predictions = model.predict(test["text"])
        probabilities = model.predict_proba(test["text"])[:, list(model.classes_).index(1)]
        matrix = confusion_matrix(test["label"], predictions, labels=[0, 1])
        ap = average_precision_score(test["label"], probabilities)
        results["models"][name] = {
            "classification_report": classification_report(
                test["label"], predictions, labels=[0, 1], target_names=["ham", "spam"],
                output_dict=True, zero_division=0
            ),
            "confusion_matrix": matrix.tolist(), "average_precision": float(ap),
        }
        ConfusionMatrixDisplay(matrix, display_labels=["Ham", "Spam"]).plot(
            ax=ax, colorbar=False, cmap="Blues"
        )
        ax.set_title(name.replace("_", " ").title())
        precision, recall, _ = precision_recall_curve(test["label"], probabilities)
        pr_ax.plot(recall, precision, label=f"{name.replace('_', ' ')} (AP={ap:.3f})")
        if name == "logistic_regression":
            joblib.dump(model, output / "spam_classifier.joblib")
    pr_ax.axhline(test["label"].mean(), linestyle="--", color="grey", label="Spam prevalence")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Held-out precision and recall", xlim=(0, 1), ylim=(0, 1.03))
    pr_ax.legend()
    fig.savefig(output / "confusion_matrices.png", dpi=160)
    pr_fig.savefig(output / "precision_recall.png", dpi=160)
    plt.close(fig)
    plt.close(pr_fig)
    (output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))


if __name__ == "__main__":
    main()
