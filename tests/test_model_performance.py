import pytest
import mlflow
import dagshub
import json
from pathlib import Path
from sklearn.pipeline import Pipeline
import joblib
import pandas as pd
from src.models.evaluate import wape
import numpy as np
from yaml import safe_load
from sklearn import set_config


set_config(transform_output="pandas")

import dagshub
dagshub.init(repo_owner='BayesianDecoder', repo_name='uber-demand-forecasting-with-mlops', mlflow=True)

# set the mlflow tracking uri
mlflow.set_tracking_uri("https://dagshub.com/BayesianDecoder/uber-demand-forecasting-with-mlops.mlflow")


def load_model_information(file_path):
    with open(file_path) as f:
        run_info = json.load(f)
        
    return run_info

# set model name
model_path = load_model_information("run_information.json")["model_uri"]

# load the latest model from model registry
model = mlflow.sklearn.load_model(model_path)

# current path
current_path = Path(__file__)
# set the root path
root_path = current_path.parent.parent
# data_path
train_data_path = root_path / "data/processed/train.csv"
test_data_path = root_path / "data/processed/test.csv"

# path for the encoder
encoder_path = root_path / "models/encoder.joblib"
encoder = joblib.load(encoder_path)

# build the model pipeline
model_pipe = Pipeline(steps=[
    ("encoder",encoder),
    ("regressor",model)
])

# WAPE is a percentage, so 12 means 12%, not 0.12.
with open(root_path / "params.yaml") as file:
    max_wape = safe_load(file)["evaluate"]["max_wape_percent"]


@pytest.mark.parametrize("data_path", [train_data_path, test_data_path])
def test_performance(data_path):
    data = pd.read_csv(data_path, parse_dates=["tpep_pickup_datetime"])
    data = data.set_index("tpep_pickup_datetime")
    X = data.drop(columns="total_pickups")
    predictions = np.maximum(0, model_pipe.predict(X))
    score = wape(data["total_pickups"], predictions)
    assert score <= max_wape, f"WAPE {score:.2f}% exceeds {max_wape:.2f}%"
