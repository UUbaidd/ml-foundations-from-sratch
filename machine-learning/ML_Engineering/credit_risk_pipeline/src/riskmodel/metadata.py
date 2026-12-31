import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def get_git_commit():

    try:
        command = ["git", "rev-parse", "HEAD"]

        result = subprocess.run(
        command,
        cwd=Path(__file__).resolve().parent,    
        capture_output=True,
        text=True,
        check=True
    )

        result_str = result.stdout.strip()

        return result_str
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "Unkown"

  


def build_metadata(train_x, config):
    metadata = dict()

    metadata["feature_names"] = list(train_x.columns)
    metadata["feature_dtypes"] = train_x.dtypes.astype(str).to_dict()
    metadata["model_parameters"] = config["model"]
    metadata["preprocessing"] = config["preprocessing"]
    metadata["training_date"] = datetime.now(timezone.utc).isoformat()
    metadata["model_version"] = config["metadata"]["model_version"]
    metadata["threshold"] = config["metadata"]["threshold"]
    metadata["git_commit"] = get_git_commit()

    return metadata


def save_metadata(metadata, metadata_path):
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)