import json
from pathlib import Path

import dagshub
import mlflow
from yaml import safe_load


if __name__ == "__main__":
    root_path = Path(__file__).resolve().parent
    with open(root_path / "params.yaml") as file:
        tracking = safe_load(file)["tracking"]
    with open(root_path / "run_information.json") as file:
        evaluation = json.load(file)

    dagshub.init(repo_owner=tracking["repo_owner"], repo_name=tracking["repo_name"], mlflow=True)
    tracking_uri = f"https://dagshub.com/{tracking['repo_owner']}/{tracking['repo_name']}.mlflow"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = mlflow.MlflowClient()
    # CI pulls run_information.json with DVC. Find that exact run's version.
    versions = client.search_model_versions(f"name = '{tracking['model_name']}'")
    candidates = [version for version in versions
                  if version.run_id == evaluation["run_id"]
                  and version.current_stage in ["Staging", "Production"]]
    if not candidates:
        raise ValueError("No Staging/Production version matches the evaluated run. "
                         "Complete the register_model stage first.")
    candidate = max(candidates, key=lambda version: int(version.version))

    promoted = client.transition_model_version_stage(
        name=candidate.name, version=candidate.version,
        stage="Production", archive_existing_versions=True,
    )
    print(f"Promoted {promoted.name} version {promoted.version} to Production.")
