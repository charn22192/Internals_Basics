from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import json
import os
from datetime import datetime

app = FastAPI()

# Load model
model = joblib.load("models/best_model.pkl")

# Input validation
class InputData(BaseModel):
    temperature_c: float = Field(..., ge=50, le=200)
    pressure_atm: float = Field(..., ge=1, le=10)
    catalyst_type_index: int = Field(..., ge=1, le=4)
    flow_rate_lph: float = Field(..., ge=10, le=200)

# Health endpoint
@app.get("/status")
def status():
    return {
        "status": "running",
        "model": "best_model",
        "version": "1.0"
    }

# Prediction endpoint
@app.post("/forecast")
def forecast(data: InputData):

    features = np.array([[
        data.temperature_c,
        data.pressure_atm,
        data.catalyst_type_index,
        data.flow_rate_lph
    ]])

    prediction = float(model.predict(features)[0])

    # ✅ Logging (for Step 4)
    os.makedirs("logs", exist_ok=True)

    log_entry = {
        "timestamp": str(datetime.now()),
        "input": data.dict(),
        "prediction": prediction
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    # ✅ SAVE STEP 3 JSON AUTOMATICALLY
    os.makedirs("results", exist_ok=True)

    output = {
        "health_endpoint": "/status",
        "predict_endpoint": "/forecast",
        "port": 8500,
        "health_response": {
            "status": "running",
            "model": "best_model",
            "version": "1.0"
        },
        "test_input": data.dict(),
        "prediction": prediction
    }

    with open("results/step3_s4.json", "w") as f:
        json.dump(output, f, indent=4)

    return {"prediction": prediction}