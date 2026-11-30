import pandas as pd
import joblib
import logging
from pathlib import Path
from xgboost import XGBRegressor
from yaml import safe_load
from sklearn import set_config
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


set_config(transform_output="pandas")

# create a logger
logger = logging.getLogger("train_model")
logger.setLevel(logging.INFO)

# attach a console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
logger.addHandler(handler)

# make a formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

def save_model(model, save_path):
    joblib.dump(model, save_path)
    
    
if __name__ == "__main__":
    # current path
    current_path = Path(__file__)
    # set the root path
    root_path = current_path.parent.parent.parent
    # data_path
    data_path = root_path / "data/processed/train.csv"
    
    # read the data
    df = pd.read_csv(data_path, parse_dates=["tpep_pickup_datetime"])
    logger.info("Data read successfully")
    
    # set the datetime column as index
    df.set_index("tpep_pickup_datetime", inplace=True)
    
    # make X_train and y_train
    X_train = df.drop(columns=["total_pickups"])
    y_train = df["total_pickups"]
    
    # make the transformer
    encoder = ColumnTransformer([
        ("ohe", OneHotEncoder(drop="first",sparse_output=False), ["region","day_of_week"])
        ], remainder="passthrough")
        
    # fit the transformer
    X_train_encoded = encoder.fit_transform(X_train)
    (root_path / "models").mkdir(parents=True, exist_ok=True)
    
    # save the transformer
    encoder_save_path = root_path / "models/encoder.joblib"
    joblib.dump(encoder, encoder_save_path)
    logger.info("Encoder saved successfully")
    
    # encode the training data
    logger.info("Data encoded successfully")
    
    # train the model
    with open(root_path / "params.yaml") as file:
        params = safe_load(file)
    model = XGBRegressor(**params["train"])

    # Parameters come from the winning notebook trial; no new tuning here.
    model.fit(X_train_encoded, y_train)
    logger.info("Model trained successfully")
    
    # save the model
    model_save_path = root_path / "models/model.joblib"
    save_model(model, model_save_path)
    logger.info("Model saved successfully")