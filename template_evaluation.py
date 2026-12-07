"""Evaluate spam detection with similar message templates kept together."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from train import DEFAULT_DATA, ROOT, load_messages, split_messages
from refine import candidate, select_threshold


def normalise(text):
    text = text.casefold()
    text = re.sub(r"https?://[^\s]+|www\.[^\s]+", " URLTOKEN ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " EMAILTOKEN ", text)
    text = re.sub(r"\d+", " NUMTOKEN ", text)
    return " ".join(text.split())


def template_groups(messages, similarity=.90, chunk=128):
    """Connected components of exact templates and high character similarity."""
    if not 0 < similarity <= 1 or chunk < 1:
        raise ValueError("Invalid similarity or chunk size")
    messages = [normalise(text) for text in messages]
    n = len(messages)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for i, text in enumerate(messages):
        if text in seen:
            join(i, seen[text])
        else:
            seen[text] = i
    if n == 0:
        return np.array([], dtype=int)
    # Fixed hashing is used only to define evaluation groups, not model features.
    vectors = HashingVectorizer(analyzer="char", ngram_range=(3, 5),
                                n_features=2**20, alternate_sign=False,
                                norm="l2", lowercase=False).transform(messages)
    for start in range(0, n, chunk):
        products = (vectors[start:start+chunk] @ vectors.T).tocoo()
        for a, b, score in zip(products.row, products.col, products.data):
            a += start
            if a < b and score >= similarity:
                join(int(a), int(b))
    return np.array([root(i) for i in range(n)])


def group_folds(frame, groups, n_splits, seed):
    folds = list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed).split(frame, frame.label, groups))
    for a, b in folds:
        if set(groups[a]) & set(groups[b]):
            raise RuntimeError("Template group crossed split")
        if frame.label.iloc[a].nunique() != 2 or frame.label.iloc[b].nunique() != 2:
            raise ValueError("Not enough independent groups of each class")
    return folds


def score_partition(train, test, cv):
    model = candidate(True)
    oof = cross_val_predict(model, train.text, train.label, cv=cv,
                            method="predict_proba")[:, 1]
    selection = select_threshold(train.label, oof)
    model.fit(train.text, train.label)
    scores = model.predict_proba(test.text)[:, 1]
    tn, fp, fn, tp = confusion_matrix(test.label,
        scores >= selection["threshold"], labels=[0, 1]).ravel()
    result = dict(train_rows=len(train), test_rows=len(test),
                  threshold=selection["threshold"], training_f2=selection["f2"],
                  prevalence=float(test.label.mean()),
                  average_precision=float(average_precision_score(test.label, scores)),
                  true_negative=int(tn), false_positive=int(fp),
                  false_negative=int(fn), true_positive=int(tp),
                  precision=float(tp/(tp+fp)) if tp+fp else None,
                  recall=float(tp/(tp+fn)) if tp+fn else None)
    precision, recall, _ = precision_recall_curve(test.label, scores)
    return result, (recall, precision)


def run(data, output):
    frame, cleaning = load_messages(data)
    groups = template_groups(frame.text)
    _, sizes = np.unique(groups, return_counts=True)
    a, b = group_folds(frame, groups, 4, 42)[0]
    grouped_train, grouped_test = frame.iloc[a], frame.iloc[b]
    grouped_cv = group_folds(grouped_train, groups[a], 3, 73)
    grouped, grouped_curve = score_partition(grouped_train, grouped_test, grouped_cv)
    from sklearn.model_selection import StratifiedKFold
    random_train, random_test = split_messages(frame)
    random_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=73)
    random_result, random_curve = score_partition(random_train, random_test, random_cv)
    seen = set(groups[random_train.index])
    crossing = np.isin(groups[random_test.index], list(seen))
    report = {
        "dataset_sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest(),
        "cleaning": cleaning, "similarity_threshold": .90,
        "template_groups": int(len(sizes)),
        "multi_message_groups": int((sizes > 1).sum()),
        "largest_group": int(sizes.max()),
        "random_test_rows_with_training_group": int(crossing.sum()),
        "random_test_spam_with_training_group": int((crossing & (random_test.label.to_numpy()==1)).sum()),
        "grouped_train_groups": int(len(set(groups[a]))),
        "grouped_test_groups": int(len(set(groups[b]))),
        "grouped_overlap": 0,
        "random_split": random_result, "grouped_split": grouped,
        "note": "Similarity is a proxy for templates, not verified campaign identity. Splits contain different messages."
    }
    output.mkdir(parents=True, exist_ok=True)
    (output/"template_metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    for name, result, curve, color in (
        ("Random split", random_result, random_curve, "#8c583b"),
        ("Template holdout", grouped, grouped_curve, "#354e71")):
        ax.step(*curve, where="post", color=color, linewidth=1.8,
                label=f'{name} (AP {result["average_precision"]:.3f})')
        ax.axhline(result["prevalence"], color=color, linestyle=":", alpha=.65)
    ax.set(xlabel="Spam recall", ylabel="Spam precision", xlim=(0,1), ylim=(0,1.04))
    ax.set_title("Precision and recall with message templates held out", loc="left")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=.15)
    fig.savefig(output/"template_precision_recall.svg")
    plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))
