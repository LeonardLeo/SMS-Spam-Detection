import numpy as np
import pytest

from predict import classify, load_bundle


class ExampleModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, messages):
        return np.array([[0.6, 0.4]])


def test_threshold_applied_not_default_classifier_label():
    model = ExampleModel()
    assert classify(model, 0.4, "test message")["label"] == "spam"
    assert classify(model, 0.41, "test message")["label"] == "ham"


def test_blank_message_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        classify(ExampleModel(), 0.5, " ")


def test_missing_bundle(tmp_path):
    with pytest.raises(FileNotFoundError, match="refine.py"):
        load_bundle(tmp_path / "missing.joblib")
