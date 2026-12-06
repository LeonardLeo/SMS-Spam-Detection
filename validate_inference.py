"""Validate the persisted model and actual prediction interface after training."""
import json
from pathlib import Path

from predict import load_bundle, classify

bundle = load_bundle()
model, threshold = bundle["model"], bundle["threshold"]
assert 0 <= threshold <= 1
messages = ["Reminder: the meeting starts tomorrow at ten.",
            "Congratulations! Claim your free cash prize now."]
predictions = [classify(model, threshold, message) for message in messages]
for message, result in zip(messages, predictions):
    score = float(model.predict_proba([message])[0][list(model.classes_).index(1)])
    assert result["spam_score"] == score
    assert result["label"] == ("spam" if score >= threshold else "ham")
    assert result["threshold"] == threshold
from app import create_app
client = create_app().test_client()
assert client.get("/").status_code == 200
for message, result in zip(messages, predictions):
    response = client.post("/", data={"message": message})
    assert response.status_code == 200
    expected = b"Likely spam" if result["label"] == "spam" else b"Likely legitimate"
    assert expected in response.data
    assert f"{result['spam_score']:.1%}".encode() in response.data
    assert f"{threshold:.1%}".encode() in response.data

report = {"persisted_model": "pass", "threshold": threshold,
          "cases": len(messages), "web_interface": "pass"}
Path("results/inference_validation.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
print(json.dumps(report))
