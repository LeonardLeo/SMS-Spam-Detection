"""Local SMS classifier web application."""
from pathlib import Path

import joblib
from flask import Flask, render_template, request

DEFAULT_MODEL = Path(__file__).resolve().parent / "results" / "spam_classifier.joblib"


def create_app(model_path=DEFAULT_MODEL, model=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    if model is None:
        if not Path(model_path).is_file():
            raise FileNotFoundError("Run python train.py before starting the application.")
        model = joblib.load(model_path)

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "GET":
            return render_template("index.html")
        message = request.form.get("message", "").strip()
        if not message or len(message) > 5000:
            return render_template("index.html", error="Enter a message between 1 and 5,000 characters."), 400
        label = int(model.predict([message])[0])
        probability = float(model.predict_proba([message])[0][list(model.classes_).index(1)])
        return render_template("index.html", label="Likely spam" if label else "Likely legitimate",
                               score=f"{probability:.1%}", message=message)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
