import pandas as pd
import json

# Load training data
train = pd.read_csv("data/training_data.csv")

# Load prediction logs
logs = []
with open("logs/predictions.jsonl") as f:
    for line in f:
        logs.append(json.loads(line))

df_live = pd.DataFrame([l["input"] for l in logs])

# Compute mean prediction
mean_prediction = sum([l["prediction"] for l in logs]) / len(logs)

alerts = []

# Temperature check
train_temp = train["temperature_c"].mean()
live_temp = df_live["temperature_c"].mean()
shift_temp = abs(live_temp - train_temp)

alerts.append({
    "feature": "temperature_c",
    "train_mean": train_temp,
    "live_mean": live_temp,
    "shift": shift_temp,
    "threshold": 43.2,
    "status": "ALERT" if shift_temp > 43.2 else "OK"
})

# Pressure check
train_press = train["pressure_atm"].mean()
live_press = df_live["pressure_atm"].mean()
shift_press = abs(live_press - train_press)

alerts.append({
    "feature": "pressure_atm",
    "train_mean": train_press,
    "live_mean": live_press,
    "shift": shift_press,
    "threshold": 2.0,
    "status": "ALERT" if shift_press > 2.0 else "OK"
})

# Final output
output = {
    "total_predictions": len(logs),
    "mean_prediction": mean_prediction,
    "drift_detected": any(a["status"] == "ALERT" for a in alerts),
    "alerts": alerts
}

# Save JSON
with open("results/step4_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Monitoring complete")