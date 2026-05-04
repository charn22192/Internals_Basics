import pandas as pd
import json
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import joblib
import os

# ✅ FIX 1: Force MLflow to use local folder (VERY IMPORTANT)
mlflow.set_tracking_uri("file:./mlruns")

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("reaction_yield_pct", axis=1)
y = df["reaction_yield_pct"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set experiment
mlflow.set_experiment("chemreact-reaction-yield-pct")

results = []

def evaluate_model(name, model):
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / y_test)) * 100

        # Log params + metrics
        mlflow.log_params(model.get_params())
        mlflow.log_metrics({
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })

        # Tag
        mlflow.set_tag("experiment_type", "baseline_comparison")

        # Log model
        mlflow.sklearn.log_model(model, name)

        return {
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        }, model

# Train models
lasso_res, lasso_model = evaluate_model("Lasso", Lasso())
rf_res, rf_model = evaluate_model("RandomForest", RandomForestRegressor())

results.append(lasso_res)
results.append(rf_res)

# Select best model
best = min(results, key=lambda x: x["mae"])

best_model = rf_model if best["name"] == "RandomForest" else lasso_model

# ✅ FIX 2: Ensure folders exist
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Save model
joblib.dump(best_model, "models/best_model.pkl")

# Save JSON
output = {
    "experiment_name": "chemreact-reaction-yield-pct",
    "models": results,
    "best_model": best["name"],
    "best_metric_name": "mae",
    "best_metric_value": best["mae"]
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Step 1 completed!")