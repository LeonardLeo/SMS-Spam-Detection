import json
from pathlib import Path

import pandas as pd
import pytest

from train import LABEL_COLUMN, LABEL_MAP, TEXT_COLUMN, load_messages, run, split_messages


def write_data(tmp_path):
    labels = {value: key for key, value in LABEL_MAP.items()}
    rows = [
        {TEXT_COLUMN: f"{'meeting schedule' if label == 0 else 'cash prize claim'} item {i}",
         LABEL_COLUMN: labels[label]}
        for label in (0, 1) for i in range(24)
    ]
    rows += [rows[0].copy(), {TEXT_COLUMN: rows[1][TEXT_COLUMN].upper(),
                             LABEL_COLUMN: labels[1]}, {TEXT_COLUMN: "", LABEL_COLUMN: labels[0]}]
    path = tmp_path / "messages.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_cleaning_and_split(tmp_path):
    frame, counts = load_messages(write_data(tmp_path))
    assert counts["duplicate_rows"] == 1
    assert counts["conflicting_rows"] == 2
    assert counts["invalid_or_empty"] == 1
    assert len(frame) == 47
    train, test = split_messages(frame)
    assert set(train.key).isdisjoint(test.key)
    assert train.label.nunique() == test.label.nunique() == 2


def test_end_to_end(tmp_path):
    output = tmp_path / "results"
    result = run(write_data(tmp_path), output)
    assert set(result["models"]) == {"majority_baseline", "naive_bayes", "logistic_regression"}
    for model in result["models"].values():
        assert sum(sum(row) for row in model["confusion_matrix"]) == result["split"]["test"]
    assert json.loads((output / "metrics.json").read_text()) == result
    for name in ("confusion_matrices.png", "precision_recall.png", "spam_classifier.joblib"):
        assert (output / name).stat().st_size > 0


def test_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"wrong": ["text"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_messages(path)
