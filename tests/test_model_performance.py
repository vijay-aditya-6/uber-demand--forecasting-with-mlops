import pytest
import mlflow
import dagshub
import json
from pathlib import Path
from sklearn.pipeline import Pipeline
import joblib
import numpy as np
import pandas as pd
from sklearn import set_config


set_config(transform_output="pandas")


def wape(actual, predicted):
    """Total absolute error as a percentage of total demand.

    WAPE is safe when some actual values are zero, because it divides
    by the total demand instead of by each single value.
    A result of 10.0 means 10%.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    total_demand = np.abs(actual).sum()
    if total_demand == 0:
        raise ValueError("WAPE is undefined when every actual value is zero.")

    total_error = np.abs(actual - predicted).sum()
    return 100 * total_error / total_demand

import dagshub
dagshub.init(repo_owner='BayesianDecoder', repo_name='uber-demand-forecasting-with-mlops', mlflow=True)

# set the mlflow tracking uri
tracking_uri = "https://dagshub.com/BayesianDecoder/uber-demand-forecasting-with-mlops.mlflow"
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_registry_uri(tracking_uri)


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

# test function
# the threshold is a WAPE percentage, so 12.0 means "reject if worse than 12%"
# measured on this pipeline: train 9.28%, test 10.57%; lag_1 baseline 11.51%
@pytest.mark.parametrize(argnames="data_path,threshold",
                         argvalues=[(train_data_path,12.0),
                                    (test_data_path,12.0)])
def test_performance(data_path, threshold):
    # load the data from path
    data = pd.read_csv(data_path, parse_dates=["tpep_pickup_datetime"]).set_index("tpep_pickup_datetime")
    # make X and y
    X = data.drop(columns=["total_pickups"])
    y = data["total_pickups"]
    # do predictions
    y_pred = model_pipe.predict(X)
    # pickup counts cannot be negative
    y_pred = np.maximum(0, y_pred)
    # calculate the loss
    loss = wape(y, y_pred)
    # check the performance
    assert loss <= threshold,  f"The model WAPE is {loss:.2f}%, which does not pass the threshold of {threshold}%"