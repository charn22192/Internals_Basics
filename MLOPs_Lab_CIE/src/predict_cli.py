import argparse
import joblib
import numpy as np
import json
import os

# Load model
model = joblib.load("models/best_model.pkl")

# Argument parser
parser = argparse.ArgumentParser()

parser.add_argument("--temperature_c", type=float, required=True)
parser.add_argument("--pressure_atm", type=float, required=True)
parser.add_argument("--catalyst_type_index", type=int, required=True)
parser.add_argument("--flow_rate_lph", type=float, required=True)

args = parser.parse_args()

# Prepare input
features = np.array([[
    args.temperature_c,
    args.pressure_atm,
    args.catalyst_type_index,
    args.flow_rate_lph
]])

# Prediction
prediction = float(model.predict(features)[0])

# Print (still needed)
print(prediction)

# ✅ Create results folder if not exists
os.makedirs("results", exist_ok=True)

# ✅ Save JSON automatically
output = {
    "image_name": "chemreact-predictor",
    "image_tag": "v1",
    "base_image": "python:3.12-slim",
    "test_input": {
        "temperature_c": args.temperature_c,
        "pressure_atm": args.pressure_atm,
        "catalyst_type_index": args.catalyst_type_index,
        "flow_rate_lph": args.flow_rate_lph
    },
    "prediction": prediction
}

with open("results/step2_s3.json", "w") as f:
    json.dump(output, f, indent=4)