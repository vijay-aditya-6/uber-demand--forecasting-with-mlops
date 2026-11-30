import json
from pathlib import Path

import dagshub
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from yaml import safe_load


def wape(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total_demand = np.abs(actual).sum()
    if total_demand == 0:
        raise ValueError("WAPE is undefined when all actual counts are zero.")
    return float(100 * np.abs(actual - predicted).sum() / total_demand)


if __name__ == "__main__":
    root_path = Path(__file__).resolve().parents[2]
    with open(root_path / "params.yaml") as file:
        params = safe_load(file)

    train_data = pd.read_csv(root_path / "data/processed/train.csv",
                             parse_dates=["tpep_pickup_datetime"])
    validation_data = pd.read_csv(root_path / "data/processed/test.csv",
                                  parse_dates=["tpep_pickup_datetime"])
    train_data = train_data.set_index("tpep_pickup_datetime")
    validation_data = validation_data.set_index("tpep_pickup_datetime")

    encoder = joblib.load(root_path / "models/encoder.joblib")
    model = joblib.load(root_path / "models/model.joblib")
    # Save both preprocessing and the model in MLflow, as separate artifacts.
    # The existing app loads the encoder separately, so keep that model contract.
    pipeline = Pipeline([("encoder", encoder), ("model", model)])
    X_train = train_data.drop(columns="total_pickups")
    X_validation = validation_data.drop(columns="total_pickups")
    train_predictions = np.maximum(0, pipeline.predict(X_train))
    validation_predictions = np.maximum(0, pipeline.predict(X_validation))

    metrics = {
        "train_wape_percent": wape(train_data["total_pickups"], train_predictions),
        "validation_wape_percent": wape(validation_data["total_pickups"], validation_predictions),
        "baseline_validation_wape_percent": wape(validation_data["total_pickups"], validation_data["lag_1"]),
    }
    # March was used in model selection, so this is validation, not a fresh test.
    metrics_path = root_path / "reports/pipeline_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=2)
    print(metrics)

    # A percentage threshold is configurable in params.yaml. Do not register a
    # candidate that fails the agreed validation threshold.
    if metrics["validation_wape_percent"] > params["evaluate"]["max_wape_percent"]:
        raise ValueError("Validation WAPE exceeds the threshold in params.yaml.")

    tracking = params["tracking"]
    dagshub.init(repo_owner=tracking["repo_owner"], repo_name=tracking["repo_name"], mlflow=True)
    tracking_uri = f"https://dagshub.com/{tracking['repo_owner']}/{tracking['repo_name']}.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(tracking["experiment"])

    with mlflow.start_run(run_name="xgboost_lags_ewma_wape") as run:
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_dict(params, "pipeline_parameters.json")
        mlflow.log_input(mlflow.data.from_pandas(train_data, targets="total_pickups"), "training")
        mlflow.log_input(mlflow.data.from_pandas(validation_data, targets="total_pickups"), "validation")
        mlflow.log_artifact(str(root_path / "models/encoder.joblib"))
        mlflow.log_artifact(str(root_path / "models/scaler.joblib"))
        mlflow.log_artifact(str(root_path / "models/mb_kmeans.joblib"))

        encoded_sample = encoder.transform(X_validation.head())
        signature = mlflow.models.infer_signature(encoded_sample, model.predict(encoded_sample))
        logged_model = mlflow.sklearn.log_model(
            model, "demand_prediction", signature=signature,
            pip_requirements=str(root_path / "requirements.txt"),
        )

        run_information = {
            "run_id": run.info.run_id,
            "artifact_path": "demand_prediction",
            "model_uri": logged_model.model_uri,
        }

    with open(root_path / "run_information.json", "w") as file:
        json.dump(run_information, file, indent=2)
    print("Evaluation and DagsHub logging complete.")
