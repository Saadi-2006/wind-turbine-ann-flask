"""Flask web app that serves the Lab Task 4 ANN (wind turbine sensor data, regression)."""
import json
import math
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from tensorflow import keras

app = Flask(__name__)

# ---------- load the saved model and preprocessing objects once, at start-up ----------
model = keras.models.load_model("model/ann_model.keras")
scaler_x = joblib.load("model/scaler_x.pkl")
scaler_y = joblib.load("model/scaler_y.pkl")
info = json.load(open("model/feature_info.json"))

FEATURE_COLUMNS = info["feature_columns"]      # exact column order used during training
SENSORS = info["sensor_columns"]
RANGES = info["ranges"]
TURBINES = info["turbines"]

LABELS = {
    "active_power_calculated_by_converter": "Active power (calculated by converter)",
    "active_power_raw": "Active power (raw)",
    "ambient_temperature": "Ambient temperature",
    "generator_speed": "Generator speed",
    "generator_winding_temp_max": "Generator winding temperature (max)",
    "grid_power10min_average": "Grid power (10-min average)",
    "nc1_inside_temp": "NC1 inside temperature",
    "nacelle_temp": "Nacelle temperature",
    "reactice_power_calculated_by_converter": "Reactive power (calculated by converter)",
    "reactive_power": "Reactive power",
    "wind_direction_raw": "Wind direction (raw)",
    "wind_speed_raw": "Wind speed (raw)",
    "wind_speed_turbulence": "Wind speed turbulence",
}
FIELDS = [{"name": c, "label": LABELS.get(c, c), "min": RANGES[c]["min"],
           "max": RANGES[c]["max"], "example": RANGES[c]["median"]} for c in SENSORS]


def validate(form):
    """Check every input. Returns (clean_values, errors)."""
    values, errors = {}, {}

    for c in SENSORS:
        raw = form.get(c, "").strip()
        if raw == "":
            errors[c] = "This field is required."
            continue
        try:
            num = float(raw)
        except ValueError:
            errors[c] = "Please enter a valid number."
            continue
        if not math.isfinite(num):
            errors[c] = "Please enter a valid number."
        elif not RANGES[c]["min"] <= num <= RANGES[c]["max"]:
            errors[c] = "Value must be between %g and %g (range seen in the training data)." % (
                RANGES[c]["min"], RANGES[c]["max"])
        else:
            values[c] = num

    turbine = form.get("turbine_id", "")
    if turbine not in TURBINES:
        errors["turbine_id"] = "Please choose a turbine from the list."

    try:
        when = datetime.strptime(form.get("timestamp", ""), "%Y-%m-%dT%H:%M")
        values["month"], values["hour"] = when.month, when.hour
    except ValueError:
        errors["timestamp"] = "Please choose a valid date and time."

    values["turbine_id"] = turbine
    return values, errors


def predict_value(values):
    """Build the feature row exactly like training, scale it, run the ANN."""
    row = dict.fromkeys(FEATURE_COLUMNS, 0.0)          # one-hot columns start at 0
    for c in SENSORS + ["month", "hour"]:
        row[c] = values[c]
    row["turbine_id_" + values["turbine_id"]] = 1.0     # one-hot encode the turbine
    X = pd.DataFrame([row], columns=FEATURE_COLUMNS)    # same feature order as training
    X_scaled = scaler_x.transform(X)                    # same scaler as training
    y_scaled = model.predict(X_scaled.astype("float32"), verbose=0)
    return float(scaler_y.inverse_transform(y_scaled)[0][0])   # back to original units


@app.route("/")
def home():
    return render_template("home.html", info=info)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("predict.html", fields=FIELDS, turbines=TURBINES,
                               form={}, errors={})
    values, errors = validate(request.form)
    if errors:
        return render_template("predict.html", fields=FIELDS, turbines=TURBINES,
                               form=request.form, errors=errors), 400
    result = predict_value(values)
    return render_template("result.html", result=result, values=values, fields=FIELDS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860, debug=False)
