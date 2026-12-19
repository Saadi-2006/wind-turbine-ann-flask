"""
Train the ANN from Lab Task 4 and save everything the Flask app needs.

Usage:  python train_model.py            (needs wind_turbine_sensor_data_csv.csv in this folder)
Saves:  model/ann_model.keras, model/scaler_x.pkl, model/scaler_y.pkl, model/feature_info.json
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers

CSV = "wind_turbine_sensor_data_csv.csv"
ACTIVATION = "tanh"          # best hidden activation found in Lab Task 4

# ---------- same preprocessing as Lab Task 4 ----------
df = pd.read_csv(CSV).dropna().drop_duplicates()
time = pd.to_datetime(df["timestamp"])
df["month"] = time.dt.month
df["hour"] = time.dt.hour
df = df.drop(columns=["timestamp"])

sensor_cols = [c for c in df.columns if c not in ("Target", "turbine_id", "month", "hour")]
turbines = sorted(df["turbine_id"].unique())

df = pd.get_dummies(df, columns=["turbine_id"], dtype=float)
X = df.drop(columns=["Target"])
y = df[["Target"]]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

x_scaler = StandardScaler().fit(X_train)             # fitted on training data only
y_scaler = StandardScaler().fit(y_train)

# ---------- ANN (31 -> 64 -> 32 -> 1) ----------
keras.utils.set_random_seed(42)
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation=ACTIVATION),
    layers.Dense(32, activation=ACTIVATION),
    layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(x_scaler.transform(X_train), y_scaler.transform(y_train),
          validation_split=0.1, epochs=20, batch_size=1024, verbose=2)

pred = y_scaler.inverse_transform(model.predict(x_scaler.transform(X_test), verbose=0))
rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
print("TEST  MAE: %.4f  RMSE: %.4f  R2: %.4f" %
      (mean_absolute_error(y_test, pred), rmse, r2_score(y_test, pred)))

# ---------- save the model and the preprocessing objects ----------
model.save("model/ann_model.keras")
joblib.dump(x_scaler, "model/scaler_x.pkl")
joblib.dump(y_scaler, "model/scaler_y.pkl")

info = {
    "feature_columns": list(X.columns),              # exact order used in training
    "sensor_columns": sensor_cols,
    "turbines": turbines,
    "ranges": {c: {"min": float(df[c].min()), "max": float(df[c].max()),
                   "median": float(df[c].median())} for c in sensor_cols},
    "test_rmse": round(rmse, 4),
    "test_r2": round(float(r2_score(y_test, pred)), 4),
}
json.dump(info, open("model/feature_info.json", "w"), indent=2)
print("Saved model and preprocessing files in model/")
