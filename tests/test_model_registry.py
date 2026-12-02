import mlflow
import dagshub
import json

import dagshub
dagshub.init(repo_owner='BayesianDecoder', repo_name='uber-demand--forecasting-with-mlops', mlflow=True)

# set the mlflow tracking uri
tracking_uri = "https://dagshub.com/BayesianDecoder/uber-demand--forecasting-with-mlops.mlflow"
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


def test_load_model_from_registry():
    assert model is not None, "Failed to load model from registry"
    