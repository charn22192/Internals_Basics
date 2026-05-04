import requests
import pandas as pd
import time

train = pd.read_csv("data/training_data.csv")
new = pd.read_csv("data/new_data.csv")

url = "http://127.0.0.1:8500/forecast"

# 35 normal
for _ in range(35):
    row = train.sample(1).iloc[0]

    payload = {
        "temperature_c": float(row["temperature_c"]),
        "pressure_atm": float(row["pressure_atm"]),
        "catalyst_type_index": int(row["catalyst_type_index"]),
        "flow_rate_lph": float(row["flow_rate_lph"])
    }

    requests.post(url, json=payload)
    time.sleep(0.05)

# 15 drifted
for _ in range(15):
    row = new.sample(1).iloc[0]

    payload = {
        "temperature_c": float(row["temperature_c"]),
        "pressure_atm": float(row["pressure_atm"]),
        "catalyst_type_index": int(row["catalyst_type_index"]),
        "flow_rate_lph": float(row["flow_rate_lph"])
    }

    requests.post(url, json=payload)
    time.sleep(0.05)

print("✅ 50 requests sent")