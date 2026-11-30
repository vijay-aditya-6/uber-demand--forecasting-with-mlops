import json
import mlflow
import dagshub
import logging
from pathlib import Path
from yaml import safe_load
from mlflow.client import MlflowClient

# create a logger
logger = logging.getLogger("register_model")
logger.setLevel(logging.INFO)

# attach a console handler
handler = logging.StreamHandler()
handler.setLevel(logging.INFO)
logger.addHandler(handler)

# make a formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)


if __name__ == "__main__":
    # current path
    current_path = Path(__file__)
    # set the root path
    root_path = current_path.parent.parent.parent
    with open(root_path / "params.yaml") as file:
        params = safe_load(file)
    tracking = params["tracking"]
    dagshub.init(repo_owner=tracking["repo_owner"], repo_name=tracking["repo_name"], mlflow=True)
    tracking_uri = f"https://dagshub.com/{tracking['repo_owner']}/{tracking['repo_name']}.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    # run info file name
    file_name = "run_information.json"
    # Stop with a clear error if evaluation has not produced valid run information.
    with open(root_path / file_name) as file:
        run_info = json.load(file)

    # register the model
    model_name = tracking["model_name"]
    model_uri = run_info["model_uri"]
    model_version = mlflow.register_model(model_uri, model_name)
    
    model_name = model_version.name
    model_version = model_version.version
    
    logger.info(f"Model registered successfully with version: {model_version} and name: {model_name}")
    
    # move the registered model to staging stage
    model_stage = "Staging"
    
    client = MlflowClient()
    
    stage_version = client.transition_model_version_stage(name=model_name,
                                          version=model_version,
                                          stage=model_stage,
                                          archive_existing_versions=False)
    
    staged_model_name = stage_version.name
    staged_model_version = stage_version.version
    staged_model_stage = stage_version.current_stage
    
    logger.info(f"Model moved to stage: {staged_model_stage} with version: {staged_model_version} and name: {staged_model_name}")
    # Record the registration so DVC can tell when this stage is complete.
    with open(root_path / "model_registration.json", "w") as file:
        json.dump({"name": staged_model_name, "version": staged_model_version,
                   "stage": staged_model_stage, "run_id": run_info["run_id"]}, file, indent=2)
