import mlflow
import dagshub
import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import logging
from sklearn import set_config


import dagshub
dagshub.init(repo_owner='BayesianDecoder', repo_name='uber-demand-forecasting-with-mlops', mlflow=True)

# set the mlflow tracking uri
tracking_uri = "https://dagshub.com/BayesianDecoder/uber-demand-forecasting-with-mlops.mlflow"
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_registry_uri(tracking_uri)

# set the experiment name
mlflow.set_experiment("DVC Pipeline - WAPE")

set_config(transform_output="pandas")

# create a logger
logger = logging.getLogger("evaluate_model")
logger.setLevel(logging.INFO)

# attach a console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
logger.addHandler(handler)

# make a formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

def load_model(model_path):
    model = joblib.load(model_path)
    return model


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


def save_run_information(run_id, artifact_path, model_uri, path):
    run_information = {
        "run_id": run_id,
        "artifact_path": artifact_path,
        "model_uri": model_uri
    }
    with open(path, "w") as f:
        json.dump(run_information, f, indent=4)


if __name__ == "__main__":
    # current path
    current_path = Path(__file__)
    # set the root path
    root_path = current_path.parent.parent.parent
    # data_path
    train_data_path = root_path / "data/processed/train.csv"
    test_data_path = root_path / "data/processed/test.csv"
    
    # read the data
    df = pd.read_csv(test_data_path, parse_dates=["tpep_pickup_datetime"])
    logger.info("Data read successfully")
    
    # set the datetime column as index
    df.set_index("tpep_pickup_datetime", inplace=True)
    
    # make X_test and y_test
    X_test = df.drop(columns=["total_pickups"])
    y_test = df["total_pickups"]
    
    # load the encoder
    encoder_path = root_path / "models/encoder.joblib"
    encoder = joblib.load(encoder_path)
    logger.info("Encoder loaded successfully")
    
    # transform the test data
    X_test_encoded = encoder.transform(X_test)
    logger.info("Data transformed successfully")
    
    # load the model
    model_path = root_path / "models/model.joblib"
    model = load_model(model_path)
    logger.info("Model loaded successfully")
    
    # make predictions
    y_pred = model.predict(X_test_encoded)
    # pickup counts cannot be negative
    y_pred = np.maximum(0, y_pred)

    # calculate the loss
    loss = wape(y_test, y_pred)
    logger.info(f"WAPE: {loss:.2f}%")
    
    # mlflow tracking
    with mlflow.start_run(run_name="model"):    
        # log the model parameters
        mlflow.log_params(model.get_params())
        
        # log the mertic
        mlflow.log_metric("wape_percent", loss)
        
        # converts the datasets into mlfow datasets
        training_data = mlflow.data.from_pandas(pd.read_csv(train_data_path, parse_dates=["tpep_pickup_datetime"]).set_index("tpep_pickup_datetime"), targets="total_pickups")
        
        validation_data = mlflow.data.from_pandas(pd.read_csv(test_data_path, parse_dates=["tpep_pickup_datetime"]).set_index("tpep_pickup_datetime"), targets="total_pickups")
        
        # log the datasets
        mlflow.log_input(training_data, "training")
        mlflow.log_input(validation_data, "validation")
        
        # model signature
        model_signature = mlflow.models.infer_signature(X_test_encoded, y_pred)
        
        # log sklearn model
        logged_model = mlflow.sklearn.log_model(model, "demand_prediction", 
                                 signature=model_signature,
                                 pip_requirements="requirements.txt")
        
        
    # get the run id and arifact uri
    run_id = logged_model.run_id
    artifact_path = logged_model.artifact_path
    model_uri = logged_model.model_uri 
    logger.info("Mlflow logging complete")
    
    # save to json file
    json_file_save_path = root_path / "run_information.json"
    save_run_information(run_id=run_id,
                         artifact_path=artifact_path,
                         model_uri=model_uri,
                         path=json_file_save_path)
    logger.info("Run information saved successfully")
    
    