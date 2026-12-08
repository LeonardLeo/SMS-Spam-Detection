"""Local SMS classifier web application."""
from flask import Flask, render_template, request

from predict import DEFAULT_MODEL, classify, load_bundle


def create_app(model_path=DEFAULT_MODEL, model=None, threshold=0.5):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    if model is None:
        bundle = load_bundle(model_path)
        model, threshold = bundle["model"], bundle["threshold"]

    examples = {"ordinary": "Can you pick up some milk on your way home?",
                "promotion": "Congratulations! Claim your free prize now. Reply WIN today."}

    @app.route("/", methods=["GET", "POST"])
    def home():
        if request.method == "GET":
            return render_template("index.html", threshold=f"{threshold:.1%}", threshold_value=threshold)
        message = examples.get(request.form.get("example"), request.form.get("message", "")).strip()
        if not message or len(message) > 5000:
            return render_template("index.html", error="Enter a message between 1 and 5,000 characters.", threshold=f"{threshold:.1%}", threshold_value=threshold), 400
        result = classify(model, threshold, message)
        return render_template("index.html",
            label="Likely spam" if result["label"] == "spam" else "Likely legitimate",
            score=f'{result["spam_score"]:.1%}', threshold=f'{threshold:.1%}',
            score_value=result["spam_score"], threshold_value=threshold, message=message)

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False)
