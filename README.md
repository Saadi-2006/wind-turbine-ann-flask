---
title: Wind Turbine ANN Predictor
emoji: 🌬️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Wind Turbine ANN Predictor (Flask)

A small web app that uses an Artificial Neural Network (ANN) to predict the `Target` value of a wind turbine
from its sensor readings. It was built for **AI Lab Task 5** (SZABIST) and deploys the ANN trained in Lab Task 4.

- **Problem type:** regression (the prediction is a number)
- **Dataset:** Wind Turbine Sensor Data, 909,604 rows, 16 turbines — source: **Wind Turbine Sensor Data for Power Prediction**
- **Model:** 31 inputs → 64 → 32 → 1 neurons, Tanh hidden layers, MSE loss, Adam optimizer
- **Test performance:** RMSE 0.9277, R² 0.8740 (80/20 split, random_state = 42)

## How it works

1. The user fills in the form (turbine, date/time and 13 sensor values) on the `/predict` page.
2. Flask validates every field (not empty, a valid number, inside the range seen in training).
3. The values are arranged in the same 31-column order used in training (month and hour from the date/time,
   turbine one-hot encoded) and scaled with the saved `StandardScaler`.
4. The saved Keras model predicts, and the saved target scaler converts the output back to the original units.
5. The result page shows the predicted value and the submitted inputs.

## Project structure

```
app.py                  Flask application (routes, validation, prediction)
train_model.py          Trains the ANN and saves the model + preprocessing files
model/
  ann_model.keras       Trained ANN
  scaler_x.pkl          StandardScaler for the input features
  scaler_y.pkl          StandardScaler for the target
  feature_info.json     Feature order, turbine list, value ranges
templates/              HTML pages (base, home, predict, result)
static/style.css        Styling
requirements.txt        Python dependencies
Dockerfile              Container setup used by Hugging Face Spaces
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860 in your browser.

## Retrain the model (optional)

Download the dataset, save it as `wind_turbine_sensor_data_csv.csv` in this folder, then run:

```bash
python train_model.py
```

## Run with Docker

```bash
docker build -t wind-turbine-ann .
docker run -p 7860:7860 wind-turbine-ann
```

## How to use the app

Open the **Predict** page, choose a turbine and a date/time, enter the 13 sensor values
(or press *Fill example values*) and press **Predict**. If a field is empty or outside the allowed range,
an error message is shown next to it.

## Deployment

The app is deployed as a Docker Space on Hugging Face Spaces (port 7860, served by gunicorn).

- Live app: **[ADD HUGGING FACE SPACE URL]**

## Author

M. Saad Kamran — BS (AI), SZABIST Islamabad
