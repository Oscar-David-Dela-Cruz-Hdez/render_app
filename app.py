from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_pipeline.pkl"

app = Flask(__name__)
model = joblib.load(MODEL_PATH)

STRUCTURE_TYPES = ["Residential", "Commercial", "Mixed-use", "Industrial"]

FIELDS = [
    {
        "name": "site area",
        "label": "Site area",
        "unit": "m2",
        "min": 1,
        "step": 1,
        "example": "2758",
    },
    {
        "name": "water consumption",
        "label": "Water consumption",
        "unit": "liters",
        "min": 0,
        "step": 0.01,
        "example": "3494",
    },
    {
        "name": "recycling rate",
        "label": "Recycling rate",
        "unit": "%",
        "min": 0,
        "max": 100,
        "step": 0.01,
        "example": "50",
    },
    {
        "name": "utilisation rate",
        "label": "Utilisation rate",
        "unit": "%",
        "min": 0,
        "max": 100,
        "step": 0.01,
        "example": "65",
    },
    {
        "name": "air qality index",
        "label": "Air qality index",
        "unit": "AQI",
        "min": 0,
        "step": 1,
        "example": "99",
    },
    {
        "name": "issue reolution time",
        "label": "Issue reolution time",
        "unit": "hours",
        "min": 0,
        "step": 0.01,
        "example": "36",
    },
    {
        "name": "resident count",
        "label": "Resident count",
        "unit": "people",
        "min": 0,
        "step": 1,
        "example": "86",
    },
]


def parse_input(form):
    values = {}
    errors = []

    for field in FIELDS:
        raw_value = form.get(field["name"], "").strip()
        if raw_value == "":
            errors.append(f"El campo {field['label']} es obligatorio.")
            continue

        try:
            value = float(raw_value)
        except ValueError:
            errors.append(f"El campo {field['label']} debe ser numerico.")
            continue

        if "min" in field and value < field["min"]:
            errors.append(f"El campo {field['label']} no puede ser menor que {field['min']}.")
        if "max" in field and value > field["max"]:
            errors.append(f"El campo {field['label']} no puede ser mayor que {field['max']}.")

        values[field["name"]] = value

    structure_type = form.get("structure type", "").strip()
    if structure_type not in STRUCTURE_TYPES:
        errors.append("Selecciona un tipo de estructura valido.")
    else:
        values["structure type"] = structure_type

    return values, errors


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    errors = []
    values = {}

    if request.method == "POST":
        values, errors = parse_input(request.form)

        if not errors:
            input_data = pd.DataFrame([values])
            prediction = float(model.predict(input_data)[0])

    return render_template(
        "index.html",
        fields=FIELDS,
        structure_types=STRUCTURE_TYPES,
        prediction=prediction,
        errors=errors,
        values=values,
    )


if __name__ == "__main__":
    app.run(debug=True)
