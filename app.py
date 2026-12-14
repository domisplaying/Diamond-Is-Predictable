"""Flask web application for Diamond Is Predictable."""

import os
from pathlib import Path
import joblib
import numpy as np
from flask import Flask, render_template, request

from train import MODEL_PATH, train_and_save

CUT_OPTIONS = ["Fair", "Good", "Ideal", "Premium", "Very Good"]
COLOR_OPTIONS = ["D", "E", "F", "G", "H", "I", "J"]
CLARITY_OPTIONS = ["I1", "IF", "SI1", "SI2", "VS1", "VS2", "VVS1", "VVS2"]

app = Flask(__name__)


def load_or_train_model(model_path: Path = MODEL_PATH):
    if model_path.exists():
        try:
            loaded = joblib.load(model_path)
            # Smoke-test prediction to catch scikit-learn pickle incompatibility
            loaded.predict(np.zeros((1, 26)))
            return loaded
        except Exception as exc:
            print(f"Could not load existing model.pkl ({exc}); retraining from data/diamonds.csv...")
    return train_and_save(model_path)


model = load_or_train_model()


def one_hot(value: str, options: list[str]) -> list[int]:
    if value not in options:
        raise ValueError(f"Invalid option '{value}'. Expected one of: {', '.join(options)}")
    return [1 if opt == value else 0 for opt in options]


def parse_positive_float(raw_value: str, field_name: str) -> float:
    try:
        val = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number.") from exc
    if val <= 0:
        raise ValueError(f"{field_name} must be greater than 0.")
    return val


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html", form_values={})


@app.route("/predict", methods=["POST"])
def predict():
    form_values = request.form.to_dict()
    try:
        carat = parse_positive_float(form_values.get("carat"), "Carat")
        depth = parse_positive_float(form_values.get("depth"), "Depth")
        table = parse_positive_float(form_values.get("table"), "Table")
        length = parse_positive_float(form_values.get("length"), "Length")
        width = parse_positive_float(form_values.get("width"), "Width")
        height = parse_positive_float(form_values.get("height"), "Height")

        cut = one_hot(form_values.get("cut", ""), CUT_OPTIONS)
        color = one_hot(form_values.get("color", ""), COLOR_OPTIONS)
        clarity = one_hot(form_values.get("clarity", ""), CLARITY_OPTIONS)

        features = np.array([[carat, depth, table, length, width, height, *cut, *color, *clarity]])
        prediction = max(0.0, float(model.predict(features)[0]))

        return render_template(
            "index.html",
            price=f"Price: ${prediction:,.2f}",
            form_values=form_values,
        )
    except ValueError as err:
        return (
            render_template(
                "index.html",
                error=str(err),
                form_values=form_values,
            ),
            400,
        )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
