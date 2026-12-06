import joblib
import numpy as np
import pandas as pd

from refine import select_threshold, run, evaluate
from train import LABEL_COLUMN, LABEL_MAP, TEXT_COLUMN


def test_threshold_is_applied_inclusively():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    chosen = select_threshold(labels, scores)
    assert chosen["threshold"] == 0.3
    assert chosen["f2"] == 1.0


def test_refinement_end_to_end(tmp_path):
    inverse = {v: k for k, v in LABEL_MAP.items()}
    messages = pd.DataFrame([
        {TEXT_COLUMN: f"{'project meeting tomorrow' if label == 0 else 'claim cash prize now'} reference {i}",
         LABEL_COLUMN: inverse[label]}
        for label in (0, 1) for i in range(24)
    ])
    data = tmp_path / "source.csv"
    messages.to_csv(data, index=False)
    out = tmp_path / "results"
    result = run(data, out)
    assert result["selection"]["chosen"] in result["selection"]["candidates"]
    assert result["selection"]["folds"] == 3
    assert sum(map(sum, result["test"]["confusion_matrix"])) == result["split"]["test"]
    assert (out / "refined_confusion_matrix.png").stat().st_size > 0
    bundle = joblib.load(out / "refined_classifier.joblib")
    assert bundle["threshold"] == result["selection"]["threshold"]
    assert len(bundle["model"].predict_proba(["claim cash"])) == 1
    assert evaluate(bundle, ["project meeting", "claim cash"], [0, 1])["confusion_matrix"] == [[1, 0], [0, 1]]
